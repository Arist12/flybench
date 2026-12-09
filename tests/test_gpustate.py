"""The GPU's clocks, power and temperatures, read-only from sysfs, logged in the receipt (D8, D9)."""

from flybench import gpustate


def _node(root, address="0000:75:00.0", sclk="2400", busy="97"):
    base = root / address
    hwmon = base / "hwmon" / "hwmon3"
    hwmon.mkdir(parents=True)
    (base / "pp_dpm_sclk").write_text(f"0: 500Mhz\n1: {sclk}Mhz *\n")
    (base / "pp_dpm_mclk").write_text("0: 900Mhz\n1: 1900Mhz *\n")
    (base / "gpu_busy_percent").write_text(busy + "\n")
    (base / "power_dpm_force_performance_level").write_text("auto\n")
    (hwmon / "power1_average").write_text("812000000\n")
    (hwmon / "temp2_input").write_text("71000\n")
    (hwmon / "temp2_label").write_text("junction\n")
    (hwmon / "temp3_input").write_text("64000\n")
    return address


def test_a_reading_is_the_starred_clock_levels_power_and_labelled_temperatures(tmp_path):
    address = _node(tmp_path)
    found = gpustate.read(address, devices=tmp_path)
    assert found["sclk_mhz"] == 2400 and found["mclk_mhz"] == 1900 and found["busy_percent"] == 97
    assert found["power_w"] == 812.0 and found["temp_junction_c"] == 71.0 and found["temp_temp3_c"] == 64.0
    assert found["perf_level"] == "auto" and "fclk_mhz" not in found
    assert gpustate.read("0000:00:00.0", devices=tmp_path) == {}


def test_the_summary_keeps_min_median_max_and_the_busy_median():
    samples = [{"sclk_mhz": 2400.0, "busy_percent": 99.0, "perf_level": "auto"},
               {"sclk_mhz": 1400.0, "busy_percent": 3.0, "perf_level": "auto"},
               {"sclk_mhz": 2300.0, "busy_percent": 90.0, "perf_level": "auto"}]
    found = gpustate.summary(samples)
    assert found["samples"] == 3 and found["busy_samples"] == 2
    assert found["sclk_mhz"] == {"min": 1400.0, "median": 2300.0, "max": 2400.0, "busy_median": 2350.0}
    assert found["perf_level"] == ["auto"]


def test_the_monitor_samples_until_stopped_and_says_why_when_it_cannot(tmp_path):
    address = _node(tmp_path)
    monitor = gpustate.Monitor(address, period_s=0.01, reader=lambda a: gpustate.read(a, devices=tmp_path))
    monitor.start()
    import time
    time.sleep(0.05)
    found = monitor.stop()
    assert found["gpu"] == address and found["read_only"] and found["samples"] >= 1
    assert gpustate.Monitor(None).stop()["why"].startswith("the GPU's PCI address is unknown")
    empty = gpustate.Monitor("0000:00:00.0", period_s=0.01, reader=lambda a: {})
    empty.start()
    time.sleep(0.03)
    assert "exposes no clocks" in empty.stop()["why"]


def test_the_worker_cap_comes_from_the_hardware_schedulers_process_limit(tmp_path, monkeypatch):
    from flybench.gpustate import KFD_VMIDS, worker_limit

    monkeypatch.delenv("FLYBENCH_MAX_WORKERS", raising=False)
    parameter = tmp_path / "hws_max_conc_proc"
    parameter.write_text("-1\n")
    assert worker_limit(parameter) == {"max_alive": KFD_VMIDS - 3, "hws_max_conc_proc": -1, "concurrent": KFD_VMIDS,
                                       "reserved": 1, "margin": 2}
    parameter.write_text("6\n")
    assert worker_limit(parameter)["max_alive"] == 3
    parameter.write_text("64\n")
    assert worker_limit(parameter)["concurrent"] == KFD_VMIDS, "the driver caps it at the compute VMIDs"
    parameter.write_text("0\n")
    assert worker_limit(parameter)["max_alive"] == 1, "0: one process at a time"
    assert worker_limit(tmp_path / "missing")["max_alive"] == KFD_VMIDS - 3, "no amdgpu module: its default"
    monkeypatch.setenv("FLYBENCH_MAX_WORKERS", "2")
    assert worker_limit(parameter) == {"max_alive": 2, "forced": "FLYBENCH_MAX_WORKERS"}
