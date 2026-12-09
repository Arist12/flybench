

def test_a_candidate_timing_worker_starts_from_a_private_copy_of_the_sealed_correctness_cache(tmp_path):
    import types

    from flybench import runner

    env = tmp_path / "env"
    (env / "candidate-0" / "cache" / "flydsl").mkdir(parents=True)
    (env / "candidate-0" / "cache" / "flydsl" / "k.co").write_text("compiled")
    fake = types.SimpleNamespace(setup=types.SimpleNamespace(scratch=tmp_path))
    runner.Runner._seed_cache(fake, "candidate-0", env / "candidate-1" / "cache")
    (env / "candidate-0" / "cache" / "flydsl" / "late.co").write_text("written after the snapshot")
    runner.Runner._seed_cache(fake, "candidate-0", env / "candidate-2" / "cache")
    assert (env / "candidate-1" / "cache" / "flydsl" / "k.co").read_text() == "compiled"
    assert not (env / "candidate-2" / "cache" / "flydsl" / "late.co").exists(), "the snapshot is taken once"
    (env / "candidate-1" / "cache" / "flydsl" / "k.co").write_text("poisoned by worker 1")
    assert (env / "candidate-0-sealed" / "cache" / "flydsl" / "k.co").read_text() == "compiled"
    assert (env / "candidate-2" / "cache" / "flydsl" / "k.co").read_text() == "compiled"


def test_the_candidate_worker_forwards_the_harnesss_generation_windows():
    """The candidate's handle wraps its process; the windows the worker reported must reach the evaluator."""
    from flybench import runner

    class Inner:
        side = "candidate"
        harness_windows = [2, 4]

    worker = runner.CandidateWorker(lambda: Inner())
    assert worker.harness_windows == [2, 4]
