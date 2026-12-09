from flybench import sandbox


def test_capabilities_parsed(tmp_path):
    status = tmp_path / "status"
    status.write_text("Name:\tpython\nCapInh:\t0000000000000000\nCapEff:\t00000000a80425fb\n")
    assert sandbox.effective_capabilities(status) == 0xA80425FB
    assert sandbox.missing_capabilities(0xA80425FB) == []          # docker's default set keeps chown/setgid/setuid
    assert sandbox.missing_capabilities(0) == ["CAP_CHOWN", "CAP_SETGID", "CAP_SETUID"]   # --cap-drop ALL
    assert sandbox.effective_capabilities(tmp_path / "missing") is None


def test_root_without_capabilities_is_not_sandboxed(monkeypatch):
    monkeypatch.delenv("FLYBENCH_SANDBOX", raising=False)
    monkeypatch.setattr(sandbox.os, "geteuid", lambda: 0)
    monkeypatch.setattr(sandbox, "effective_capabilities", lambda status=None: 0)
    assert not sandbox.available()
    assert "--cap-drop ALL" in sandbox.unavailable_why()
    assert sandbox.popen_kwargs() == {}
    assert "--cap-drop ALL" in sandbox.describe()["note"]
    monkeypatch.setattr(sandbox, "effective_capabilities", lambda status=None: 0xA80425FB)
    assert sandbox.available()


def test_non_root_is_not_sandboxed(monkeypatch):
    monkeypatch.setattr(sandbox.os, "geteuid", lambda: 1000)
    assert not sandbox.available()
    assert "does not run as root" in sandbox.describe()["note"]


def test_gpu_access_problem(tmp_path):
    kfd, render = tmp_path / "kfd", tmp_path / "renderD128"
    assert "not in this container" in sandbox.gpu_access_problem(str(kfd), str(tmp_path / "renderD*"))
    kfd.write_text("")
    assert "no GPU render node" in sandbox.gpu_access_problem(str(kfd), str(tmp_path / "renderD*"))
    render.write_text("")
    assert sandbox.gpu_access_problem(str(kfd), str(tmp_path / "renderD*")) is None
    if sandbox.os.geteuid() != 0:                      # root opens anything; the blocked case needs another uid
        kfd.chmod(0o000)
        assert "--group-add" in sandbox.gpu_access_problem(str(kfd), str(tmp_path / "renderD*"))


def test_a_full_disk_stops_the_evaluation_with_a_clear_message(tmp_path, monkeypatch):
    import os
    from collections import namedtuple

    from flybench import sandbox

    assert sandbox.space_problem([tmp_path / "out" / "scratch"], need_gib=0.0) is None
    stats = namedtuple("statvfs", "f_bavail f_frsize f_fsid")
    monkeypatch.setattr(os, "statvfs", lambda path: stats(f_bavail=1024, f_frsize=4096, f_fsid=1))
    found = sandbox.space_problem([tmp_path / "out"])
    assert found and "no space left" in found and str(tmp_path / "out") in found and "FLYBENCH_MIN_FREE_GIB" in found
