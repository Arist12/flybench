import json

from fixtures import TOY, write_task
from flybench import evaluate, hidden


def test_held_out_shapes_load_in_a_seeded_order_and_skip_public_ones(tmp_path):
    task = write_task(tmp_path)
    pool = tmp_path / "hidden"
    pool.mkdir()
    shapes = [{"params": {"M": 96, "N": 256, "dtype": "bf16"}, "bar": {"source": "starter"}},
              {"params": {"M": 64, "N": 256, "dtype": "bf16"}},   # a public shape: skipped
              *({"params": {"M": m, "N": 512, "dtype": "bf16"}} for m in range(200, 220))]
    (pool / f"{TOY}.json").write_text(json.dumps({"schema": hidden.SCHEMA, "task": TOY, "shapes": shapes}))
    params, bars, info = hidden.load(task, evaluate.Secrets(b"k" * 32), directory=pool)
    assert len(params) == 21 and info["evaluated"] and info["shapes"] == 21 and len(info["sha256"]) == 64
    assert {"M": 64, "N": 256, "dtype": "bf16"} not in params.values()
    again, _, _ = hidden.load(task, evaluate.Secrets(b"k" * 32), directory=pool)
    other, _, _ = hidden.load(task, evaluate.Secrets(b"j" * 32), directory=pool)
    assert list(again.values()) == list(params.values()) != list(other.values())
    first = next(key for key, value in params.items() if value["M"] == 96)
    assert first in bars and hidden.workload(params[first]) == {"M": 96, "N": 256, "dtype": "bf16"}


def test_without_a_file_nothing_is_held_out(tmp_path):
    task = write_task(tmp_path)
    params, bars, info = hidden.load(task, evaluate.Secrets(b"k" * 32), directory=tmp_path / "none")
    assert params == {} and info["evaluated"] is False


def _pool(tmp_path, shapes):
    pool = tmp_path / "hidden"
    pool.mkdir(exist_ok=True)
    (pool / f"{TOY}.json").write_text(json.dumps({"schema": hidden.SCHEMA, "task": TOY, "shapes": shapes}))
    return pool


def test_a_shard_keeps_the_rows_whose_index_is_i_modulo_n(tmp_path):
    task = write_task(tmp_path)
    shapes = [{"params": {"M": 64, "N": 256, "dtype": "bf16"}},   # index 0: a public shape
              *({"params": {"M": m, "N": 512, "dtype": "bf16"}, "bar": {"bar": {"side": "launch"}}}
                for m in range(200, 209))]
    pool = _pool(tmp_path, shapes)
    rows, info = hidden.pool(task, evaluate.Secrets(b"k" * 32), directory=pool, shard=(1, 3))
    assert sorted(row["index"] for row in rows) == [1, 4, 7] and info["rows"] == "1:3" and info["shapes"] == 3
    assert all(row["params"] == shapes[row["index"]]["params"] and row["bar"] for row in rows)
    public, _ = hidden.pool(task, evaluate.Secrets(b"k" * 32), directory=pool, shard=(0, 3))
    assert sorted(row["index"] for row in public) == [3, 6, 9], "the public row is skipped"
    assert hidden.count(task, directory=pool, shard=(0, 3)) == 4 and hidden.count(task, directory=pool) == 10
    assert hidden.count(task, directory=tmp_path / "none") == 0
    whole, _, info = hidden.load(task, evaluate.Secrets(b"k" * 32), directory=pool)
    assert len(whole) == 9 and "rows" not in info
    import pytest

    with pytest.raises(hidden.HiddenError):
        hidden.pool(task, evaluate.Secrets(b"k" * 32), directory=pool, shard=(3, 3))
