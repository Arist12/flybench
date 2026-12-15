"""The deliverable: the agent's git diff of the FlyDSL tree, applied once the entries no evaluation takes are stripped.

The submission is the whole repository's diff, so it carries whatever the
agent left in the tree: profiles, built libraries, traces, its own tests. Such
a file entry is stripped from the patch and listed with its reason, never a
reason to refuse the rest: a file outside the task's kernel subtree; a binary,
symlink or submodule entry; any change under `tests/`, the directory of any
visible test, or the root files pytest reads its configuration from, which
would change how those tests run without touching them; and a single file
whose diff is over `MAX_FILE_BYTES`. Edits, new files, deletions and renames
inside the subtree apply. The patch is refused when nothing applicable
remains, when it is over the sanity bound, names a path outside the tree or
inside `.git`, has headers or hunks that disagree, or when what remains is not
a text diff git applies to the base tree.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Sequence

#: A sanity bound on the whole diff.
MAX_PATCH_BYTES = 16 << 20
#: FlyDSL's largest file under `kernels/` is under 300 KB, and a diff that rewrites it whole is about twice that.
MAX_FILE_BYTES = 1 << 20
LOCKED_DIRECTORIES = ("tests/",)
PYTEST_CONFIGURATION = ("conftest.py", "pytest.ini", ".pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")
_HEADER = re.compile(r"^diff --git (?P<rest>.*)$")
_HUNK = re.compile(r"^@@ -\d+(?:,(?P<old>\d+))? \+\d+(?:,(?P<new>\d+))? @@")
_UNSAFE = re.compile("[\x00-\x1f\x7f\\\\\"\x85\u2028\u2029\udc80-\udcff]")
_NOT_UTF8 = re.compile("[\udc80-\udcff]")
_BINARY = ("GIT binary patch", "Binary files")
_MODE_HEADERS = ("new file mode ", "deleted file mode ", "old mode ", "new mode ")
_RENAME_HEADERS = {"rename from ": 0, "rename old ": 0, "copy from ": 0, "rename to ": 1, "rename new ": 1, "copy to ": 1}
_SIMILARITY_HEADERS = ("similarity index ", "dissimilarity index ")
_MODES = frozenset({"100644", "100755"})
_SPECIAL_MODES = {"120000": "symlink", "160000": "submodule"}


@dataclass(frozen=True)
class Verdict:
    """`stripped` is each (path, reason) left out of the patch; `patch` is what remains, the bytes applied."""

    ok: bool
    code: str
    paths: tuple[str, ...] = ()
    reason: str = ""
    stripped: tuple[tuple[str, str], ...] = ()
    patch: bytes = b""

    def stripped_list(self) -> list[dict[str, str]]:
        return [{"path": path, "reason": why} for path, why in self.stripped]


def _refuse(code: str, reason: str, paths: Sequence[str] = (), stripped: Sequence[tuple[str, str]] = ()) -> Verdict:
    return Verdict(False, code, tuple(paths), reason, tuple(stripped))


def locked(visible_tests: Sequence[str] = (), tests_root: str | None = None,
           subtree: Sequence[str] = ()) -> tuple[str, ...]:
    """What no patch changes: `tests/`, the repository's test directory (`op_tests/` for aiter's), each
    visible test's directory (with a trailing `/`) and pytest's root files; and, where the task names its kernel
    subtree, anything outside it (rules `+<directory>/`)."""
    directories = {str(PurePosixPath(node.split("::", 1)[0]).parent) + "/" for node in visible_tests}
    roots = {tests_root} if tests_root else set()
    return (tuple(sorted(set(LOCKED_DIRECTORIES) | roots | directories - {"./"})) + PYTEST_CONFIGURATION
            + tuple(f"+{root}" for root in subtree))


def outside(path: str, rules: Sequence[str]) -> bool:
    """Whether `path` lies outside the task's kernel subtree (no `+` rule: there is no subtree limit)."""
    allowed = [rule[1:] for rule in rules if rule.startswith("+")]
    return bool(allowed) and not any(path.startswith(root) for root in allowed)


def is_locked(path: str, rules: Sequence[str]) -> bool:
    return outside(path, rules) or any(path.startswith(rule) if rule.endswith("/") else path == rule
                                       for rule in rules if not rule.startswith("+"))


def _safe(path: str) -> bool:
    if not path or _UNSAFE.search(path):
        return False
    pure = PurePosixPath(path)
    return (not pure.is_absolute() and ".." not in pure.parts and str(pure) == path
            and not any(part.lower() == ".git" for part in pure.parts))


@dataclass
class Entry:
    """One `diff --git` file entry: its (old, new) paths, its lines, and what it carries that no evaluation takes."""

    sides: tuple[str, str]
    lines: list[str] = field(default_factory=list)
    binary: bool = False
    mode: str | None = None

    @property
    def paths(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.sides))

    def size(self) -> int:
        return sum(len(line.encode("utf-8", "surrogateescape")) + 1 for line in self.lines)

    def strip_reason(self, rules: Sequence[str]) -> str | None:
        if self.binary:
            return "binary"
        if self.mode is not None:
            return _SPECIAL_MODES.get(self.mode, "file_mode")
        if any(outside(path, rules) for path in self.paths):
            return "outside_subtree"
        if any(is_locked(path, rules) for path in self.paths):
            return "locked"
        if self.size() > MAX_FILE_BYTES:
            return "too_large"
        if any(_NOT_UTF8.search(line) for line in self.lines):
            return "not_utf8"
        return None


def entries(text: str) -> tuple[list[Entry], Verdict | None]:
    """Each `diff --git` file entry of `text`, or the refusal its headers earn.

    Lines split on "\\n" only and a hunk ends when its counted lines are used
    up, as git reads a patch, so nothing after a hunk can pass as hunk content.
    A binary entry's payload is not read: the entry is stripped whole.
    """
    found: list[Entry] = []
    entry: Entry | None = None
    seen: set[str] = set()
    old = new = 0
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    for line in lines:
        if old or new:
            tag = line[:1]
            old -= tag in (" ", "-")
            new -= tag in (" ", "+")
            if tag not in (" ", "-", "+", "\\") or old < 0 or new < 0:
                return found, _refuse("headers_disagree", f"{line!r} does not fit its hunk's line counts", entry.paths[-1:])
            entry.lines.append(line)
            continue
        match = _HEADER.match(line)
        if match:
            rest = match.group("rest")
            if '"' in rest or rest.count(" b/") != 1 or not rest.startswith("a/"):
                return found, _refuse("unsafe_path", f"unparseable or quoted diff header: {line!r}")
            sides = tuple(rest[2:].split(" b/", 1))
            for side in sides:
                if not _safe(side):
                    return found, _refuse("unsafe_path", f"{side!r} is not a normalised relative path in the tree", [side])
            entry = Entry(sides, [line])
            found.append(entry)
            seen = set()
            continue
        if entry is None:
            return found, _refuse("not_a_diff", f"{line!r} comes before any diff --git header")
        entry.lines.append(line)
        if entry.binary:
            continue
        if line.startswith(_BINARY):
            entry.binary = True
            continue
        mode = next((line[len(prefix):] for prefix in _MODE_HEADERS if line.startswith(prefix)), None)
        rename = next((prefix for prefix in _RENAME_HEADERS if line.startswith(prefix)), None)
        if mode is not None:
            if mode not in _MODES:
                entry.mode = entry.mode or mode
        elif rename is not None:
            if line[len(rename):] != entry.sides[_RENAME_HEADERS[rename]]:
                return found, _refuse("headers_disagree", f"{line!r} does not match its diff header", entry.paths[-1:])
        elif line.startswith(_SIMILARITY_HEADERS):
            continue
        elif line.startswith("@@"):
            hunk = _HUNK.match(line)
            if not hunk or seen != {"---", "+++"}:
                return found, _refuse("headers_disagree", f"{line!r} is not a hunk of {entry.paths[-1]}", entry.paths[-1:])
            old, new = int(hunk.group("old") or 1), int(hunk.group("new") or 1)
        elif line.startswith("index "):
            parts = line.split()
            if len(parts) == 3 and parts[2] not in _MODES:
                entry.mode = entry.mode or parts[2]
        elif line.startswith(("--- ", "+++ ")):
            target, marker = line[4:].split("\t", 1)[0], line[:3]
            expected = "a/" + entry.sides[0] if marker == "---" else "b/" + entry.sides[1]
            if marker in seen or target not in (expected, "/dev/null"):
                return found, _refuse("headers_disagree", f"{line!r} does not match its diff header", entry.paths[-1:])
            seen.add(marker)
        elif not line.startswith("\\"):
            return found, _refuse("headers_disagree", f"{line!r} is neither a header nor inside a hunk", entry.paths[-1:])
    if old or new:
        return found, _refuse("headers_disagree", "the patch ends inside a hunk", entry.paths[-1:])
    return found, None


def strip(found: Sequence[Entry], rules: Sequence[str]) -> tuple[list[Entry], tuple[tuple[str, str], ...]]:
    """The entries that apply, and each stripped path with its reason, in patch order.

    A path stripped in one entry is stripped in every entry that names it: a
    file replaced by a symlink is two entries, and applying only the deletion
    would not be what the agent's tree holds either.
    """
    reasons: dict[str, str] = {}
    for item in found:
        why = item.strip_reason(rules)
        if why:
            for path in item.paths:
                reasons.setdefault(path, why)
    grown = True
    while grown:
        grown = False
        for item in found:
            named = [reasons[path] for path in item.paths if path in reasons]
            for path in item.paths if named else ():
                if path not in reasons:
                    reasons[path], grown = named[0], True
    kept = [item for item in found if not any(path in reasons for path in item.paths)]
    order = [path for item in found for path in item.paths if path in reasons]
    return kept, tuple((path, reasons[path]) for path in dict.fromkeys(order))


def _said(stripped: Sequence[tuple[str, str]], shown: int = 5) -> str:
    named = ", ".join(f"{path} ({why})" for path, why in stripped[:shown])
    return named + (f" and {len(stripped) - shown} more" if len(stripped) > shown else "")


def _git(args: list[str], cwd: Path, patch: bytes | None = None,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "core.quotepath=on", *args],
        cwd=cwd,
        input=patch,
        capture_output=True,
        timeout=60,
        env={**os.environ, "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
             **(env or {})},
    )


def git_paths(patch: bytes, cwd: Path) -> list[str]:
    """The path git's own parser reads for each file of the patch, in order (a rename's new name)."""
    numstat = _git(["apply", "--numstat", "-z", "-"], cwd, patch)
    if numstat.returncode:
        raise ValueError(numstat.stderr.decode(errors="replace").strip() or "git apply --numstat failed")
    fields = numstat.stdout.decode(errors="surrogateescape").split("\0")
    return [field.split("\t", 2)[2] for field in fields if field.count("\t") >= 2]


def check(patch: bytes, rules: Sequence[str] = locked(), *, base: Path | None = None) -> Verdict:
    """Strip what no evaluation takes; accept the rest only if it is a text diff of the base tree."""
    if not patch.strip():
        return _refuse("empty", "the deliverable is empty")
    if len(patch) > MAX_PATCH_BYTES:
        return _refuse("too_large", f"{len(patch)} bytes is over the {MAX_PATCH_BYTES}-byte bound")
    found, refusal = entries(patch.decode("utf-8", "surrogateescape"))
    if refusal:
        return refusal
    if not found:
        return _refuse("not_a_diff", "the deliverable has no diff --git header")
    kept, stripped = strip(found, rules)
    if not kept:
        return _refuse("all_stripped", f"nothing applicable remains once stripped: {_said(stripped)}",
                       [path for path, _ in stripped], stripped)
    paths = [path for item in kept for path in item.paths]
    if len(set(paths)) != len(paths):
        return _refuse("headers_disagree", "a file appears twice in the patch", sorted(set(paths)), stripped)
    body = "".join(line + "\n" for item in kept for line in item.lines).encode("utf-8")
    if base is not None:
        try:
            parsed = git_paths(body, base)
        except ValueError as exc:
            return _refuse("not_a_diff", f"git cannot parse the patch: {exc}", paths, stripped)
        sides = [item.sides for item in kept]
        if len(parsed) != len(sides) or any(path not in pair for path, pair in zip(parsed, sides)):
            return _refuse("headers_disagree", f"git parses {parsed}, headers say {sides}", paths, stripped)
        applies = _git(["apply", "--check", "-"], base, body)
        if applies.returncode:
            reason = applies.stderr.decode(errors="replace").strip()
            return _refuse("does_not_apply", f"the patch does not apply to the base tree: {reason}", paths, stripped)
    reason = f"stripped {_said(stripped)}" if stripped else "nothing stripped"
    return Verdict(True, "accepted", tuple(paths), reason, stripped, body)


def apply(patch: bytes, tree: Path, rules: Sequence[str] = locked()) -> Verdict:
    """Check, apply what remains, then prove that only the files it names changed; `paths` are those files."""
    verdict = check(patch, rules, base=tree)
    if not verdict.ok:
        return verdict
    applied = _git(["apply", "-"], tree, verdict.patch)
    if applied.returncode:
        return _refuse("does_not_apply", applied.stderr.decode(errors="replace").strip(), verdict.paths, verdict.stripped)
    status = _git(["status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored", "--no-renames"], tree)
    if status.returncode:
        reason = status.stderr.decode(errors="replace").strip()
        return _refuse("unverified", f"cannot prove which files the patch changed: {reason}", verdict.paths,
                       verdict.stripped)
    changed = sorted(entry[3:] for entry in status.stdout.decode(errors="surrogateescape").split("\0") if entry)
    stray = [path for path in changed if path not in verdict.paths or is_locked(path, rules)]
    if stray:
        return _refuse("stray_change", f"applying changed {', '.join(stray)}, which the patch does not name", stray,
                       verdict.stripped)
    return Verdict(True, "accepted", tuple(changed), verdict.reason, verdict.stripped, verdict.patch)


def _write(out: Path, payload: bytes) -> None:
    """Write `payload` to `out` atomically, through a temporary file beside it."""
    out = Path(out)
    handle, temporary = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def capture(repo: Path, base_commit: str, out: Path, index: Path | None = None) -> bytes:
    """Write the whole-repo diff against the base commit to `out`, atomically.

    With `index`, git works on a copy of the repository's index there, so nothing is written into the repository:
    the capture of a reader that may not write it.
    """
    env = None
    if index is not None:
        shutil.copyfile(repo / ".git" / "index", index)
        env = {"GIT_INDEX_FILE": str(index)}
    _git(["add", "-A", "-N"], repo, env=env)
    diff = _git(
        [
            "-c",
            "diff.relative=false",
            "diff",
            "--binary",
            "--no-color",
            "--no-ext-diff",
            "--no-textconv",
            "--no-renames",
            "--src-prefix=a/",
            "--dst-prefix=b/",
            base_commit,
        ],
        repo,
        env=env,
    )
    if diff.returncode:
        raise RuntimeError(diff.stderr.decode(errors="replace").strip() or "git diff failed")
    _write(out, diff.stdout)
    return diff.stdout


def submission(repo: Path, base_commit: str, out: Path, rules: Sequence[str],
               index: Path | None = None) -> Verdict:
    """The patch an agent submits: `capture` with every entry no evaluation takes stripped.

    `out` receives exactly the bytes the returned verdict's `patch` carries. When no applicable entry remains
    (`empty`, or only entries the rules drop) it is an empty file, which the evaluator reads as `unchanged`: a tree
    that changed only outside the task's kernel subtree is no submission. A malformed or over-large capture is
    returned whole, so the evaluator refuses it with its own reason instead of hiding it.
    """
    captured = capture(repo, base_commit, out, index=index)
    verdict = check(captured, rules)
    if verdict.ok:
        kept = verdict.patch
    elif verdict.code in ("empty", "all_stripped"):
        kept = b""
    else:
        kept = captured
    if kept != captured:
        _write(out, kept)
    return replace(verdict, patch=kept)
