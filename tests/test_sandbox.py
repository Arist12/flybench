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
