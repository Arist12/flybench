import os
import subprocess
from pathlib import Path

import pytest

from flybench import deliverable

EDITABLE = ("kernels/norm/rms.py",)
LOCKED = deliverable.locked(["tests/kernels/test_rms.py"])
FILES = {
    "kernels/norm/rms.py": "def build(n):\n    return n\n",
    "kernels/norm/other.py": "VALUE = 1\n",
    "tests/kernels/test_rms.py": "def test_rms():\n    assert True\n",
}


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "flybench",
        "GIT_AUTHOR_EMAIL": "flybench@example.invalid",
        "GIT_COMMITTER_NAME": "flybench",
        "GIT_COMMITTER_EMAIL": "flybench@example.invalid",
        "GIT_CONFIG_NOSYSTEM": "1",
    }
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    for relative, text in FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "flybench-base")
    return root


def _base(repo: Path) -> str:
    return _git(repo, "rev-parse", "HEAD").strip()


def _capture(repo: Path) -> bytes:
    return deliverable.capture(repo, _base(repo), repo.parent / "recovery.patch")


def _fresh(repo: Path, tmp_path: Path) -> Path:
    clean = tmp_path / "clean"
    _git(tmp_path, "clone", "-q", str(repo), str(clean))
    return clean


def test_a_capture_through_a_copied_index_writes_nothing_into_the_repository(repo, tmp_path):
    (repo / "kernels/norm/rms.py").write_text("def build(n):\n    return 3 * n\n")
    (repo / "kernels/norm/helper.py").write_text("X = 1\n")
    index = (repo / ".git/index").read_bytes()
    patch = deliverable.capture(repo, _base(repo), tmp_path / "copy.patch", index=tmp_path / "index")
    assert (tmp_path / "copy.patch").read_bytes() == patch
    assert b"+X = 1" in patch and b"+    return 3 * n" in patch
    assert (repo / ".git/index").read_bytes() == index
    assert "?? kernels/norm/helper.py" in _git(repo, "status", "--porcelain")
    assert patch == _capture(repo), "the same patch as a capture that may write the index"


def test_an_edit_is_captured_accepted_and_applied(repo, tmp_path):
    (repo / "kernels/norm/rms.py").write_text("def build(n):\n    return 2 * n\n")
    patch = _capture(repo)
    assert (repo.parent / "recovery.patch").read_bytes() == patch
    clean = _fresh(repo, tmp_path)
    verdict = deliverable.apply(patch, clean, LOCKED)
    assert verdict.ok and verdict.paths == EDITABLE
    assert (clean / "kernels/norm/rms.py").read_text().endswith("2 * n\n")


def test_new_deleted_renamed_and_other_files_outside_tests_are_accepted(repo, tmp_path):
    (repo / "kernels/norm/other.py").write_text("VALUE = 2\n")
    (repo / "kernels/norm/helper.py").write_text("X = 1\n")
    (repo / "kernels/norm/empty.py").write_text("")
    (repo / "kernels/norm/rms.py").unlink()
    (repo / "README.md").write_text("notes\n")
    os.chmod(repo / "kernels/norm/helper.py", 0o755)
    patch = _capture(repo)
    clean = _fresh(repo, tmp_path)
    verdict = deliverable.apply(patch, clean, LOCKED)
    assert verdict.ok, verdict
    assert verdict.paths == ("README.md", "kernels/norm/empty.py", "kernels/norm/helper.py", "kernels/norm/other.py",
                             "kernels/norm/rms.py")
    assert not (clean / "kernels/norm/rms.py").exists() and (clean / "kernels/norm/helper.py").read_text() == "X = 1\n"
    assert os.access(clean / "kernels/norm/helper.py", os.X_OK)
    _git(repo, "reset", "-q", "--hard")
    _git(repo, "clean", "-qfd")
    _git(repo, "mv", "kernels/norm/rms.py", "kernels/norm/renamed.py")
    renamed = _git(repo, "diff", "-M", "--cached", "--src-prefix=a/", "--dst-prefix=b/").encode()
    assert b"rename from kernels/norm/rms.py" in renamed
    (tmp_path / "again").mkdir()
    verdict = deliverable.apply(renamed, _fresh(repo, tmp_path / "again"), LOCKED)
    assert verdict.ok and verdict.paths == ("kernels/norm/renamed.py", "kernels/norm/rms.py"), verdict


@pytest.mark.parametrize(
    ("mutate", "stripped"),
    [
        (lambda r: (r / "tests/kernels/test_rms.py").write_text("def test_rms():\n    pass\n"),
         [("tests/kernels/test_rms.py", "locked")]),
        (lambda r: (r / "tests/kernels/test_new.py").write_text("def test_new():\n    pass\n"),
         [("tests/kernels/test_new.py", "locked")]),
        (lambda r: (r / "tests/kernels/test_rms.py").unlink(), [("tests/kernels/test_rms.py", "locked")]),
        (lambda r: (r / "conftest.py").write_text("def pytest_runtest_makereport(item, call):\n    pass\n"),
         [("conftest.py", "locked")]),
        (lambda r: (r / "pyproject.toml").write_text("[tool.pytest.ini_options]\naddopts = '-p x'\n"),
         [("pyproject.toml", "locked")]),
        (lambda r: (r / "kernels/norm/other.py").write_bytes(b"\0\1\2binary\0"), [("kernels/norm/other.py", "binary")]),
        (lambda r: (r / "kernels/norm/rms.so").write_bytes(b"\x7fELF\0\1\2"), [("kernels/norm/rms.so", "binary")]),
        (lambda r: (r / "kernels/norm/link.py").symlink_to("rms.py"), [("kernels/norm/link.py", "symlink")]),
        (lambda r: (r / "trace.json").write_text("[" + "0," * deliverable.MAX_FILE_BYTES + "0]\n"),
         [("trace.json", "too_large")]),
        (lambda r: (r / "notes.txt").write_bytes(b"caf\xe9\n"), [("notes.txt", "not_utf8")]),
    ],
)
def test_scratch_tests_and_pytest_configuration_are_stripped_and_the_kernel_applies(repo, tmp_path, mutate, stripped):
    (repo / "kernels/norm/rms.py").write_text("def build(n):\n    return 2 * n\n")
    mutate(repo)
    patch = _capture(repo)
    clean = _fresh(repo, tmp_path)
    verdict = deliverable.apply(patch, clean, LOCKED)
    assert verdict.ok and verdict.paths == EDITABLE and list(verdict.stripped) == stripped, verdict
    assert verdict.stripped_list() == [{"path": path, "reason": why} for path, why in stripped]
    assert (clean / "kernels/norm/rms.py").read_text().endswith("2 * n\n")
    assert _git(clean, "status", "--porcelain") == " M kernels/norm/rms.py\n"
    (tmp_path / "alone").mkdir()
    _git(repo, "checkout", "-q", "--", "kernels/norm/rms.py")
    verdict = deliverable.check(_capture(repo), LOCKED, base=_fresh(repo, tmp_path / "alone"))
    assert not verdict.ok and verdict.code == "all_stripped" and list(verdict.stripped) == stripped, verdict


def test_the_locked_paths_follow_the_records_visible_tests():
    rules = deliverable.locked(["tests/flybench/test_norm_rmsnorm_fwd.py", "tests/kernels/test_rms.py::test_a"])
    assert rules[:3] == ("tests/", "tests/flybench/", "tests/kernels/")
    assert deliverable.is_locked("tests/flybench/test_norm_rmsnorm_fwd.py", rules)
    assert deliverable.is_locked("conftest.py", rules) and not deliverable.is_locked("kernels/conftest.py", rules)
    assert not deliverable.is_locked("kernels/tests/x.py", rules) and not deliverable.is_locked("testsuite.py", rules)


def test_a_symlink_in_place_of_a_file_strips_both_of_its_entries(repo, tmp_path):
    target = repo / "kernels/norm/rms.py"
    target.unlink()
    target.symlink_to("other.py")
    (repo / "kernels/norm/other.py").write_text("VALUE = 2\n")
    patch = _capture(repo)
    assert patch.count(b"diff --git a/kernels/norm/rms.py b/kernels/norm/rms.py") == 2
    clean = _fresh(repo, tmp_path)
    verdict = deliverable.apply(patch, clean, LOCKED)
    assert verdict.ok and verdict.paths == ("kernels/norm/other.py",), verdict
    assert verdict.stripped == (("kernels/norm/rms.py", "symlink"),)
    assert (clean / "kernels/norm/rms.py").read_text() == FILES["kernels/norm/rms.py"]


def test_a_patch_cannot_reach_through_a_symlink_into_another_tree(repo, tmp_path):
    stock = tmp_path / "stock"
    (stock / "kernels").mkdir(parents=True)
    (stock / "kernels/k.py").write_text("STOCK = 1\n")
    (repo / "elsewhere").symlink_to(stock / "kernels", target_is_directory=True)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "link")
    patch = ("diff --git a/elsewhere/k.py b/elsewhere/k.py\n--- a/elsewhere/k.py\n+++ b/elsewhere/k.py\n"
             "@@ -1 +1 @@\n-STOCK = 1\n+STOCK = 2\n").encode()
    verdict = deliverable.apply(patch, repo, LOCKED)
    assert not verdict.ok and verdict.code in {"does_not_apply", "not_a_diff"}, verdict
    assert (stock / "kernels/k.py").read_text() == "STOCK = 1\n"


def test_crafted_headers_are_refused():
    body = "--- a/{0}\n+++ b/{0}\n@@ -1 +1 @@\n-a\n+b\n"
    assert deliverable.check(b"", EDITABLE).code == "empty"
    assert deliverable.MAX_PATCH_BYTES == 16 << 20 and deliverable.MAX_FILE_BYTES == 1 << 20
    assert deliverable.check(b"x" * (deliverable.MAX_PATCH_BYTES + 1), EDITABLE).code == "too_large"
    assert deliverable.check(b"hello\n", EDITABLE).code == "not_a_diff"
    traversal = ("diff --git a/../x.py b/../x.py\n" + body.format("../x.py")).encode()
    assert deliverable.check(traversal, EDITABLE).code == "unsafe_path"
    quoted = b'diff --git "a/kernels/norm/r s.py" "b/kernels/norm/r s.py"\n'
    assert deliverable.check(quoted, EDITABLE).code == "unsafe_path"
    hook = ("diff --git a/.git/hooks/post-checkout b/.git/hooks/post-checkout\n" + body.format(".git/hooks/post-checkout"))
    assert deliverable.check(hook.encode(), LOCKED).code == "unsafe_path"
    into_tests = (b"diff --git a/kernels/norm/rms.py b/tests/kernels/test_rms.py\nsimilarity index 100%\n"
                  b"rename from kernels/norm/rms.py\nrename to tests/kernels/test_rms.py\n")
    verdict = deliverable.check(into_tests, LOCKED)
    assert verdict.code == "all_stripped"
    assert verdict.stripped == (("kernels/norm/rms.py", "locked"), ("tests/kernels/test_rms.py", "locked"))
    wrong_side = into_tests.replace(b"rename to tests/kernels/test_rms.py", b"rename to kernels/norm/x.py")
    assert deliverable.check(wrong_side, LOCKED).code == "headers_disagree"
    link = b"diff --git a/kernels/l.py b/kernels/l.py\nnew file mode 120000\n"
    assert deliverable.check(link, LOCKED).stripped == (("kernels/l.py", "symlink"),)
    module = b"diff --git a/vendor b/vendor\nnew file mode 160000\nindex 0000000..1111111\n"
    assert deliverable.check(module, LOCKED).stripped == (("vendor", "submodule"),)
    fifo = b"diff --git a/kernels/f b/kernels/f\nnew file mode 010644\n"
    assert deliverable.check(fifo, LOCKED).stripped == (("kernels/f", "file_mode"),)
    blob = b"diff --git a/k.bin b/k.bin\nGIT binary patch\nliteral 3\nKcmZQzWB>pF\n\nliteral 0\nKcmV+b0RR6000031\n\n"
    verdict = deliverable.check(blob + HEAD.encode(), LOCKED)
    assert verdict.ok and verdict.paths == EDITABLE and verdict.stripped == (("k.bin", "binary"),), verdict
    assert verdict.patch == HEAD.encode()
    hidden = b"diff --git a/k.bin b/k.bin\nGIT binary patch\n" + b"diff --git a/../x b/../x\n"
    assert deliverable.check(hidden, LOCKED).code == "unsafe_path"
    mismatch = ("diff --git a/kernels/norm/rms.py b/kernels/norm/rms.py\n" + body.format("tests/x.py")).encode()
    assert deliverable.check(mismatch, EDITABLE).code == "headers_disagree"
    twice = ("diff --git a/kernels/norm/rms.py b/kernels/norm/rms.py\n" + body.format("kernels/norm/rms.py")) * 2
    assert deliverable.check(twice.encode(), LOCKED).code == "headers_disagree"
    assert deliverable.check(b"\xff\xfe", EDITABLE).code == "not_a_diff"
    unreadable = ("diff --git a/k\udcff.py b/k\udcff.py\n" + body.format("k\udcff.py")).encode("utf-8", "surrogateescape")
    assert deliverable.check(unreadable, EDITABLE).code == "unsafe_path"


def test_hunk_content_is_not_read_as_headers():
    patch = (
        "diff --git a/kernels/norm/rms.py b/kernels/norm/rms.py\n"
        "--- a/kernels/norm/rms.py\n+++ b/kernels/norm/rms.py\n"
        "@@ -1 +1 @@\n--- old dashes\n+++ new pluses\n\\ No newline at end of file\n"
    ).encode()
    assert deliverable.check(patch, LOCKED).ok


HEAD = (
    "diff --git a/kernels/norm/rms.py b/kernels/norm/rms.py\n"
    "--- a/kernels/norm/rms.py\n+++ b/kernels/norm/rms.py\n"
    "@@ -1,2 +1,2 @@\n def build(n):\n-    return n\n+    return 2 * n\n"
)


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        (HEAD + "--- a/tests/test_x.py\n+++ b/tests/test_x.py\n@@ -1 +1 @@\n-x\n+y\n", "headers_disagree"),
        (HEAD + "--- /dev/null\n+++ b/kernels/evil.py\n@@ -0,0 +1 @@\n+X = 1\n", "headers_disagree"),
        (HEAD + "rename old kernels/norm/rms.py\nrename new kernels/norm/x.py\n", "headers_disagree"),
        (HEAD + "Index: tests/test_x.py\n", "headers_disagree"),
        (HEAD + "--- a/kernels/norm/rms.py\n+++ b/kernels/norm/rms.py\n@@ -1 +1 @@\n-a\n+b\n", "headers_disagree"),
        (HEAD.replace("+++ b/kernels/norm/rms.py\n", "+++ b/kernels/norm/rms.py\u2028tests/x.py\n"), "headers_disagree"),
        (HEAD.replace("@@ -1,2 +1,2 @@", "@@ -1,3 +1,3 @@"), "headers_disagree"),
    ],
)
def test_a_check_without_a_base_reads_hunks_by_their_line_counts(patch, code):
    verdict = deliverable.check(patch.encode(), LOCKED)
    assert not verdict.ok and verdict.code == code, verdict
    assert deliverable.check(HEAD.encode(), LOCKED).ok


def test_apply_proves_its_result_or_refuses(repo, tmp_path):
    (repo / "kernels/norm/rms.py").write_text("def build(n):\n    return 2 * n\n")
    patch = _capture(repo)
    loose = tmp_path / "loose"
    for relative, text in FILES.items():
        (loose / relative).parent.mkdir(parents=True, exist_ok=True)
        (loose / relative).write_text(text)
    verdict = deliverable.apply(patch, loose, LOCKED)
    assert not verdict.ok and verdict.code == "unverified"
    clean = _fresh(repo, tmp_path)
    (clean / ".git/info/exclude").write_text("*.so\n")
    (clean / "kernels/norm/helper.so").write_bytes(b"\x7fELF")
    verdict = deliverable.apply(patch, clean, LOCKED)
    assert not verdict.ok and verdict.code == "stray_change" and verdict.paths == ("kernels/norm/helper.so",)


def test_a_patch_against_another_base_does_not_apply(repo, tmp_path):
    (repo / "kernels/norm/rms.py").write_text("def build(n):\n    return 3 * n\n")
    patch = _capture(repo)
    elsewhere = _fresh(repo, tmp_path)
    (elsewhere / "kernels/norm/rms.py").write_text("def build(m):\n    return m\n")
    _git(elsewhere, "commit", "-qam", "drift")
    assert deliverable.check(patch, LOCKED, base=elsewhere).code == "does_not_apply"


def test_another_repositorys_test_root_is_locked_too():
    rules = deliverable.locked(("op_tests/flydsl_tests/test_flydsl_moe.py",), "op_tests/")
    assert "op_tests/" in rules and "tests/" in rules
    assert deliverable.is_locked("op_tests/test_other.py", rules) and not deliverable.is_locked("aiter/ops/x.py", rules)


def test_files_outside_the_kernel_subtree_are_stripped(repo, tmp_path):
    (repo / "kernels" / "norm" / "rms.py").write_text("def build(n):\n    return n + 1\n")
    (repo / "python").mkdir()
    (repo / "python" / "hook.py").write_text("import os\n")
    commit = _git(repo, "rev-parse", "HEAD").strip()
    patch = deliverable.capture(repo, commit, tmp_path / "out.patch", index=tmp_path / "index")
    rules = deliverable.locked(["tests/kernels/test_rms.py"], subtree=("kernels/norm/",))
    verdict = deliverable.check(patch, rules)
    assert verdict.ok and verdict.paths == ("kernels/norm/rms.py",)
    assert dict(verdict.stripped) == {"python/hook.py": "outside_subtree"}
    assert not deliverable.outside("kernels/norm/x.py", rules) and deliverable.outside("kernels/gemm/x.py", rules)
    assert not deliverable.outside("anything.py", deliverable.locked())


def test_a_submission_keeps_only_the_entries_the_evaluation_takes(repo, tmp_path):
    """F267: profiler output and test edits in the tree are not part of the submitted patch; the written file is
    exactly the bytes the evaluator applies."""
    (repo / "kernels/norm/rms.py").write_text("def build(n):\n    return 2 * n\n")
    (repo / ".rocprofv3").mkdir()
    (repo / ".rocprofv3/19375-19376-counter_values.dat").write_bytes(b"\0\1binary\0" * 100)
    (repo / "tests/kernels/test_new.py").write_text("def test_new():\n    pass\n")
    rules = deliverable.locked(["tests/kernels/test_rms.py"], "tests/", ["kernels/norm/"])
    out = tmp_path / "submission.patch"
    verdict = deliverable.submission(repo, _base(repo), out, rules)
    assert verdict.ok and verdict.paths == EDITABLE, verdict
    assert out.read_bytes() == verdict.patch
    assert b"+    return 2 * n" in verdict.patch
    assert b".rocprofv3" not in verdict.patch and b"test_new.py" not in verdict.patch
    assert verdict.stripped_list() == [{"path": ".rocprofv3/19375-19376-counter_values.dat", "reason": "binary"},
                                       {"path": "tests/kernels/test_new.py", "reason": "outside_subtree"}]


def test_a_submission_with_no_applicable_entry_is_empty(repo, tmp_path):
    """F267: a tree that changed only outside the task's kernel subtree is no submission (`unchanged`), not a
    refusal and not a patch that carries the scratch files."""
    (repo / ".rocprofv3").mkdir()
    (repo / ".rocprofv3/20052-20053-counter_values.dat").write_bytes(b"\0\1binary\0")
    (repo / "tests/kernels/test_new.py").write_text("def test_new():\n    pass\n")
    rules = deliverable.locked(["tests/kernels/test_rms.py"], "tests/", ["kernels/norm/"])
    out = tmp_path / "submission.patch"
    verdict = deliverable.submission(repo, _base(repo), out, rules)
    assert not verdict.ok and verdict.code == "all_stripped" and verdict.patch == b""
    assert out.read_bytes() == b""
    assert verdict.stripped_list() == [{"path": ".rocprofv3/20052-20053-counter_values.dat", "reason": "binary"},
                                       {"path": "tests/kernels/test_new.py", "reason": "outside_subtree"}]
