"""Correctness shapes: each kernel's shape family and edge rules, drawn per evaluation.

There is no secret list. The catalog states a family (a range per dimension,
optionally a cap on their product, the dtypes) and edge rules (M = 1, primes,
non-multiples of a vector or tile width, tails below one vector, the largest
size); the driver draws one shape per edge rule plus random family members
with a generator seeded from os.urandom, so a kernel tuned to any fixed list
meets shapes it has not seen.

An edge rule maps dimensions to an exact integer, `"min"`, `"max"`,
`"prime"`, `{"mod": [m, r]}` (a value v with v % m == r) or `{"below": k}`;
`"dtype"` may name one of the family's dtypes. Unnamed dimensions are drawn
log-uniformly from the family.

A shape's size is the product of its family dimensions.

A family may narrow some dimensions for one dtype (`by_dtype`: `{dtype: {dim:
[low, high]}}`, inside the family's own bounds): a format production runs only
over part of the family's range (gemm.bf16's `bf16-f32out`, the
fused router gate, which production sends to this kernel only up to M 128).
Such a family draws the dtype first and then the dimensions within its bounds;
an edge rule without a dtype takes one whose bounds hold the rule.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

WORDS = ("min", "max", "prime")
#: The keys of a family that are not dimensions.
FAMILY_KEYS = ("dtypes", "max_elements", "by_dtype")
ATTEMPTS = 64


class ShapeError(ValueError):
    """The shape rules cannot produce a shape inside their own family."""


def _prime(value: int) -> bool:
    return value >= 2 and all(value % divisor for divisor in range(2, math.isqrt(value) + 1))


@dataclass(frozen=True)
class Rules:
    family: dict[str, tuple[int, int]]
    dtypes: tuple[str, ...]
    max_elements: int | None
    edges: tuple[dict[str, Any], ...]
    #: Per dtype, the dimensions it draws over a narrower range than the family's (`by_dtype`).
    by_dtype: dict[str, dict[str, tuple[int, int]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        family: dict[str, Any] = {dim: list(bounds) for dim, bounds in self.family.items()}
        family["dtypes"] = list(self.dtypes)
        if self.max_elements is not None:
            family["max_elements"] = self.max_elements
        if self.by_dtype:
            family["by_dtype"] = {dtype: {dim: list(bounds) for dim, bounds in dims.items()}
                                  for dtype, dims in self.by_dtype.items()}
        return {"family": family, "edges": [dict(edge) for edge in self.edges]}

    def bounds(self, dtype: str | None = None) -> dict[str, tuple[int, int]]:
        """Each dimension's range for `dtype`: the family's, narrowed where `by_dtype` says."""
        return {**self.family, **self.by_dtype.get(dtype, {})} if dtype in self.by_dtype else self.family

    def admits(self, rule: dict[str, Any], dtype: str) -> bool:
        """Whether `dtype`'s ranges hold a shape that follows `rule` (its dimensions; the rule's own dtype aside)."""
        bounds = self.bounds(dtype)
        if not all(_fits(value, *bounds[dim]) for dim, value in rule.items() if dim in bounds):
            return False
        smallest = math.prod(self._smallest(dim, rule.get(dim), dtype) for dim in self.family)
        return self.max_elements is None or smallest <= self.max_elements

    def _dtype(self, rule: dict[str, Any], rng: random.Random) -> str:
        """The dtype of a shape `rule` draws under `by_dtype`: the rule's, else one whose ranges hold the rule."""
        return rule.get("dtype") or rng.choice([dtype for dtype in self.dtypes if self.admits(rule, dtype)])

    def _smallest(self, dim: str, constraint: Any, dtype: str | None = None) -> int:
        low, high = self.bounds(dtype)[dim]
        if constraint is None or constraint == "min":
            return low
        if constraint == "max":
            return high
        if isinstance(constraint, int):
            return constraint
        if constraint == "prime":
            return next(value for value in range(max(low, 2), high + 1) if _prime(value))
        if "mod" in constraint:
            modulus, rest = constraint["mod"]
            return low + (rest - low) % modulus
        return low

    def _value(self, dim: str, constraint: Any, rng: random.Random, dtype: str | None = None) -> int:
        low, high = self.bounds(dtype)[dim]
        if constraint is None:
            return min(high, max(low, int(round(math.exp(rng.uniform(math.log(low), math.log(high)))))))
        if isinstance(constraint, int) or constraint in ("min", "max"):
            return self._smallest(dim, constraint, dtype)
        if constraint == "prime":
            start = self._value(dim, None, rng, dtype)
            above = next((value for value in range(max(start, 2), high + 1) if _prime(value)), None)
            return above if above is not None else self._smallest(dim, "prime", dtype)
        if "mod" in constraint:
            modulus, rest = constraint["mod"]
            value = self._value(dim, None, rng, dtype)
            value += (rest - value) % modulus
            return value if value <= high else value - modulus * math.ceil((value - high) / modulus)
        return rng.randint(low, min(high, constraint["below"] - 1))

    def draw_one(self, rule: dict[str, Any], rng: random.Random) -> dict[str, Any]:
        # a family without `by_dtype` draws the dtype last, as it always has (the same seed, the same shapes)
        dtype = self._dtype(rule, rng) if self.by_dtype else None
        for _ in range(ATTEMPTS):
            shape = {dim: self._value(dim, rule.get(dim), rng, dtype) for dim in self.family}
            if self.max_elements is None or math.prod(shape.values()) <= self.max_elements:
                break
        else:
            shape = {dim: self._smallest(dim, rule.get(dim), dtype) for dim in self.family}
        shape["dtype"] = dtype or rule.get("dtype") or rng.choice(self.dtypes)
        return shape

    def draw(self, rng: random.Random, count: int) -> list[dict[str, Any]]:
        """One shape per edge rule, then `count` random members of the family."""
        return [self.draw_one(rule, rng) for rule in self.edges] + [self.draw_one({}, rng) for _ in range(count)]

    def size(self, shape: dict[str, Any]) -> int:
        """The product of the shape's family dimensions; one the shape does not state counts at its lower bound."""
        return math.prod(int(shape.get(dim, low)) for dim, (low, _) in self.family.items())

    @property
    def largest(self) -> int:
        """The size of the family's largest member."""
        top = math.prod(high for _, high in self.family.values())
        return top if self.max_elements is None else min(top, self.max_elements)

def _bounds(value: Any, what: str) -> tuple[int, int]:
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(item, int) and not isinstance(item, bool) for item in value)
        or not 1 <= value[0] <= value[1]
    ):
        raise ShapeError(f"{what} must be [low, high] with 1 <= low <= high")
    return value[0], value[1]


def _fits(value: Any, low: int, high: int) -> bool:
    """Whether a valid edge constraint has a value in [low, high]."""
    if isinstance(value, int):
        return low <= value <= high
    if value in ("min", "max"):
        return True
    if value == "prime":
        return any(_prime(item) for item in range(max(low, 2), high + 1))
    if "mod" in value:
        modulus, rest = value["mod"]
        return low + (rest - low) % modulus <= high
    return low < value["below"]


def _by_dtype(raw: Any, dims: dict[str, tuple[int, int]], dtypes: tuple[str, ...],
              what: str) -> dict[str, dict[str, tuple[int, int]]]:
    """`family.by_dtype`: per dtype of the family, narrower ranges of some of its dimensions."""
    if raw is None:
        return {}
    if not isinstance(raw, dict) or not raw or not all(isinstance(value, dict) and value for value in raw.values()):
        raise ShapeError(f"{what}.family.by_dtype must map dtypes to objects of dimension ranges")
    out = {}
    for dtype, ranges in raw.items():
        if dtype not in dtypes:
            raise ShapeError(f"{what}.family.by_dtype names {dtype!r}, which is not one of the family's dtypes")
        out[dtype] = {}
        for dim, value in ranges.items():
            if dim not in dims:
                raise ShapeError(f"{what}.family.by_dtype.{dtype}.{dim} is not a dimension of the family")
            low, high = _bounds(value, f"{what}.family.by_dtype.{dtype}.{dim}")
            if not dims[dim][0] <= low <= high <= dims[dim][1]:
                raise ShapeError(f"{what}.family.by_dtype.{dtype}.{dim} {[low, high]} is not inside the family's "
                                 f"{list(dims[dim])}")
            out[dtype][dim] = (low, high)
    return out


def _constraint(rules: Rules, dim: str, value: Any, what: str) -> None:
    low, high = rules.family[dim]
    if isinstance(value, bool):
        raise ShapeError(f"{what} is not a constraint")
    if isinstance(value, int):
        if not low <= value <= high:
            raise ShapeError(f"{what} = {value} is outside the family's {[low, high]}")
    elif value in WORDS:
        if value == "prime" and not any(_prime(item) for item in range(max(low, 2), high + 1)):
            raise ShapeError(f"{what} asks for a prime in {[low, high]}, which holds none")
    elif isinstance(value, dict) and set(value) == {"mod"}:
        pair = value["mod"]
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(item, int) for item in pair) and 0 <= pair[1] < pair[0]):
            raise ShapeError(f"{what} mod must be [m, r] with 0 <= r < m")
        if rules._smallest(dim, value) > high:
            raise ShapeError(f"{what} has no value in {[low, high]}")
    elif isinstance(value, dict) and set(value) == {"below"}:
        if not isinstance(value["below"], int) or not low < value["below"]:
            raise ShapeError(f"{what} below must be an integer above {low}")
    else:
        raise ShapeError(f"{what} must be an integer, one of {WORDS}, {{mod: [m, r]}} or {{below: k}}")


def parse(family: Any, edges: Any, dtypes: tuple[str, ...], what: str) -> Rules:
    if not isinstance(family, dict):
        raise ShapeError(f"{what}.family must be an object")
    dims = {key: _bounds(value, f"{what}.family.{key}") for key, value in family.items() if key not in FAMILY_KEYS}
    if not dims:
        raise ShapeError(f"{what}.family names no dimension")
    chosen = tuple(family.get("dtypes") or dtypes)
    if not chosen or set(chosen) - set(dtypes):
        raise ShapeError(f"{what}.family.dtypes must be a non-empty subset of {list(dtypes)}")
    cap = family.get("max_elements")
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
        raise ShapeError(f"{what}.family.max_elements must be a positive integer")
    if not isinstance(edges, list) or not edges or not all(isinstance(edge, dict) and edge for edge in edges):
        raise ShapeError(f"{what}.edges must be a non-empty list of rules")
    rules = Rules(dims, chosen, cap, tuple(dict(edge) for edge in edges),
                  _by_dtype(family.get("by_dtype"), dims, chosen, what))
    for index, edge in enumerate(edges):
        for key, value in edge.items():
            where = f"{what}.edges[{index}].{key}"
            if key == "dtype":
                if value not in chosen:
                    raise ShapeError(f"{where} {value!r} is not one of the family's dtypes")
            elif key not in dims:
                raise ShapeError(f"{where} is not a dimension of the family")
            else:
                _constraint(rules, key, value, where)
        smallest = math.prod(rules._smallest(dim, edge.get(dim)) for dim in dims)
        if cap is not None and smallest > cap:
            raise ShapeError(f"{what}.edges[{index}] cannot fit under max_elements {cap}")
        if rules.by_dtype and not any(rules.admits(edge, dtype) for dtype in ([edge["dtype"]] if "dtype" in edge
                                                                              else chosen)):
            raise ShapeError(f"{what}.edges[{index}] has no shape within its dtype's ranges (family.by_dtype)")
    return rules
