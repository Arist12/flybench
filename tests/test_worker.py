from flybench import worker


def test_candidate_code_may_reach_only_the_loaded_hip_runtime():
    candidate, libraries = {"/tree/kernels/k.py"}, ("/venv/torch/",)
    frames = ["/tree/kernels/k.py"]
    worker.HIP_RANGES[:] = [(0x1000, 0x2000)]
    assert worker.decide("ctypes.dlopen", frames, candidate, libraries, ("libamdhip64.so.7",))
    assert not worker.decide("ctypes.dlopen", frames, candidate, libraries, ("/tmp/evil.so",))
    assert worker.decide("ctypes.dlsym", frames, candidate, libraries, (1, "hipStreamGetCaptureInfo"))
    assert not worker.decide("ctypes.dlsym", frames, candidate, libraries, (1, "system"))
    assert worker.decide("ctypes.call_function", frames, candidate, libraries, (0x1800, ()))
    assert not worker.decide("ctypes.call_function", frames, candidate, libraries, (0x3000, ()))
    assert not worker.decide("socket.connect", frames, candidate, libraries, ())
    assert worker.decide("ctypes.dlopen", ["/venv/torch/x.py"], candidate, libraries, ("/tmp/evil.so",))
