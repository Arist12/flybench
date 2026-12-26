"""Deterministic standalone replay export, with generated inputs and no run data."""
from __future__ import annotations

import gzip
import io
import json
import shutil
import tarfile
import tempfile
from hashlib import sha256
from pathlib import Path

from . import replay as rc

# A change to the runner or any exported file requires reviewing the new inventory.
REVIEWED = {
    "deepseek": "e6a576ca11c34560d41aa3004984a8257a80c9fc0aff49e0dbd3cfff9a09746a",
    "kimi": "5d1126391c0f8ab4f425a9424d5c13292c3dbffc1bd16802a6f7dbd1313fcf44",
    "minimax": "2845d43ce444df05eaad581271f99f6fb06d3fc88f91c4a4568918da84faac88",
    "qwen": "e0b5029e069394455b01a664e7021990481456fe3481d39662953855f73a181c"
}


def archive(files, prefix):
    dest = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=dest, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name, data in sorted(files.items()):
                item = tarfile.TarInfo(f"{prefix}/{name}")
                item.size, item.mode = len(data), 0o644
                tar.addfile(item, io.BytesIO(data))
    return dest.getvalue()


def export(root, key, row, kit, task, out):
    """Use a fresh directory and copy only the chosen adapter and its two licenses."""
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "export"
        data = tree / "replay"
        one = data / "tasks" / key
        shutil.copytree(kit, one, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        rc.require(rc.digest(one) == row["adapter_sha256"], "Source changed during export")
        for name in ("LICENSE", "LICENSE.aiter"):
            shutil.copyfile(root / name, data / name)
        spec = dict(schema=rc.SCHEMA, version=rc.VERSION, profile=rc.PROFILE, tasks={key: row})
        (data / "catalog.json").write_text(json.dumps(spec, sort_keys=True, indent=2) + "\n")
        runner = Path(rc.__file__).read_text()
        rc.require(runner.count(rc.CATALOG_SHA256) == runner.count("BUNDLE = None") == 1, "Unexpected runner")
        (tree / "replay.py").write_text(runner.replace(rc.CATALOG_SHA256, rc.digest(data))
                                       .replace("BUNDLE = None", f"BUNDLE = {key!r}"))
        (tree / "NOTICE").write_text("FlyBench, Copyright 2026 the flybench authors. Apache-2.0.\n"
                                     "ROCm/aiter files retain their original licenses. See replay/LICENSE and "
                                     "replay/LICENSE.aiter.\n" + task["starter"]["origin"] + "\n")
        (tree / "README.md").write_text(f"""# {task['model']} · {task['dtype']}

Use Python 3.10 or later inside the export. Keep edits and output files outside it.
Check the package offline and copy the editable kernel with the following commands.

```sh
python3 -I -S replay.py check --json
python3 -I -S replay.py show
python3 -I -S replay.py start --out ../candidate
```

To compare a trusted candidate with the image's AITER entry, use Docker on Linux
and one available MI355X. Replace renderD128 with your allocated render node.

```sh
docker pull {task['deployment']['image']}
python3 -I replay.py run --render renderD128 --candidate ../candidate --out ../run
python3 -I -S replay.py verify --out ../run --json
```

Each point uses generated operands. The harness measures device events around
the entry and checks the candidate in independent numerical and trace stages.
A score is the geometric mean of each point's average bar time divided by the
candidate time. Each pair of bars must agree within 3%. Results cover this
kernel only. No GPU result is bundled. File checks detect local changes and
cannot authenticate the device or protect against untrusted code.

Use the point id and shape to compare results. In verify --json, deployment_kernel
(also kernel) names the configured choice. candidate_trace.symbols lists the GPU
symbols in call order for the point's separate trace window, checked against the
candidate's trace and timing builds. Different shapes can share a symbol.
""")
        files = {p.relative_to(tree).as_posix(): p.read_bytes() for p in tree.rglob("*") if p.is_file()}
        files["SHA256SUMS"] = "".join(f"{sha256(files[n]).hexdigest()}  {n}\n" for n in sorted(files)).encode()
        (tree / "SHA256SUMS").write_bytes(files["SHA256SUMS"])
        rc.verify_export(tree)
        inventory = sha256(files["SHA256SUMS"]).hexdigest()
        rc.require(inventory == REVIEWED.get(key), "Unexpected export inventory")
        out.parent.mkdir(parents=True, exist_ok=True)
        compressed = out.name.endswith(".tar.gz")
        if compressed:
            payload = archive(files, f"flybench-{key}-{rc.VERSION}")
            with out.open("xb") as stream:
                stream.write(payload)
            checksum = sha256(payload).hexdigest()
        else:
            shutil.copytree(tree, out)
            rc.verify_export(out)
            checksum = inventory
        return {"files": len(files), "format": "tar.gz" if compressed else "directory",
                "sha256": checksum, "inventory_sha256": inventory}
