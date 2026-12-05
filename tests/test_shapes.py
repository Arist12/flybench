import random

import pytest

from flybench import shapes

DTYPES = ("f32", "f16", "bf16")
FAMILY = {"M": [1, 4096], "N": [1, 65536], "max_elements": 1 << 26}
EDGES = [
    {"M": 1, "N": 1},
    {"N": {"below": 8}},
    {"N": {"mod": [256, 255]}},
    {"M": "prime", "N": "prime"},
    {"N": "max", "dtype": "bf16"},
    {"M": "max"},
]


def _rules(family=FAMILY, edges=EDGES):
    return shapes.parse(family, edges, DTYPES, "k.shapes")


def test_every_edge_rule_holds_in_every_draw_and_the_family_bounds_everything():
    rules = _rules()
    for seed in range(50):
        drawn = rules.draw(random.Random(seed), 4)
        assert len(drawn) == len(EDGES) + 4
        one, tail, odd, prime, widest, tallest = drawn[: len(EDGES)]
        assert (one["M"], one["N"]) == (1, 1) and 1 <= tail["N"] < 8 and odd["N"] % 256 == 255
        assert shapes._prime(prime["M"]) and shapes._prime(prime["N"])
        assert widest["N"] == 65536 and widest["dtype"] == "bf16" and tallest["M"] == 4096
        for shape in drawn:
            assert 1 <= shape["M"] <= 4096 and 1 <= shape["N"] <= 65536 and shape["dtype"] in DTYPES
            assert shape["M"] * shape["N"] <= 1 << 26


def test_draws_follow_the_seed_alone():
    rules = _rules()
    assert rules.draw(random.Random(7), 3) == rules.draw(random.Random(7), 3)
    assert rules.draw(random.Random(7), 3) != rules.draw(random.Random(8), 3)
    assert _rules().to_dict()["family"]["dtypes"] == list(DTYPES)


@pytest.mark.parametrize(
    ("family", "edges", "match"),
    [
        ([1, 2], EDGES, "family must be an object"),
        ({"M": [0, 4]}, [{"M": 1}], r"\[low, high\]"),
        ({"M": [1, 4], "dtypes": ["fp8"]}, [{"M": 1}], "subset"),
        ({"M": [1, 4]}, [], "non-empty list"),
        ({"M": [1, 4]}, [{"M": 9}], "outside the family"),
        ({"M": [1, 1]}, [{"M": "prime"}], "holds none"),
        ({"M": [1, 4]}, [{"M": {"mod": [8, 9]}}], "0 <= r < m"),
        ({"M": [1, 4]}, [{"M": {"mod": [8, 7]}}], "has no value"),
        ({"M": [1, 4]}, [{"M": {"below": 1}}], "above 1"),
        ({"M": [1, 4]}, [{"M": "huge"}], "must be an integer"),
        ({"M": [1, 4]}, [{"K": 1}], "not a dimension"),
        ({"M": [1, 4]}, [{"dtype": "fp8"}], "not one of the family's dtypes"),
        (FAMILY, [{"M": "max", "N": "max"}], "cannot fit under max_elements"),
        ({**FAMILY, "by_dtype": {"fp8": {"M": [1, 8]}}}, EDGES, "not one of the family's dtypes"),
        ({**FAMILY, "by_dtype": {"f32": {"K": [1, 8]}}}, EDGES, "not a dimension of the family"),
        ({**FAMILY, "by_dtype": {"f32": {"M": [1, 8192]}}}, EDGES, "not inside the family's"),
        ({**FAMILY, "by_dtype": {"f32": {}}}, EDGES, "must map dtypes to objects"),
        ({**FAMILY, "by_dtype": {"f32": {"M": [1, 8]}}}, [{"M": "prime", "dtype": "f32"}, {"M": 9, "dtype": "f32"}],
         r"edges\[1\] has no shape within its dtype's ranges"),
    ],
)
def test_rules_that_cannot_produce_a_shape_are_refused(family, edges, match):
    with pytest.raises(shapes.ShapeError, match=match):
        _rules(family, edges)


def test_a_dtype_production_runs_over_part_of_the_range_is_drawn_only_there():
    """`family.by_dtype` narrows a dimension for one dtype (gemm.a16w16's bf16-f32out, M <= 128): every
    draw of that dtype, random, edge or sized for timing, keeps to it, an edge rule without a dtype takes one whose
    ranges hold it, and the other dtypes draw over the whole family."""
    family = {**FAMILY, "by_dtype": {"f32": {"M": [1, 128]}}}
    rules = _rules(family)
    assert rules.by_dtype == {"f32": {"M": (1, 128)}} and rules.to_dict()["family"]["by_dtype"] == {"f32": {"M": [1, 128]}}
    seen = {dtype: 0 for dtype in DTYPES}
    tall = 0
    for seed in range(200):
        drawn = rules.draw(random.Random(seed), 12)
        tallest = drawn[len(EDGES) - 1]
        assert tallest["M"] == (128 if tallest["dtype"] == "f32" else 4096)
        for shape in drawn:
            seen[shape["dtype"]] += 1
            assert 1 <= shape["N"] <= 65536 and shape["M"] * shape["N"] <= 1 << 26
            assert shape["M"] <= 128 or shape["dtype"] != "f32"
            tall += shape["M"] > 128
    assert all(seen.values()) and tall
    pinned = _rules(family, [{"M": {"mod": [256, 255]}}])
    assert all(shape["dtype"] != "f32" for seed in range(100) for shape in pinned.draw(random.Random(seed), 0))
    assert rules.draw(random.Random(3), 4) == rules.draw(random.Random(3), 4)
