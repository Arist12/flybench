# Images

The images are `ghcr.io/arist12/flybench-release:<version>` (the evaluation image) and
`ghcr.io/arist12/flybench-base` (its base, pinned by digest in `suite.json`). 0.2.0 ships no new image: the 0.1.0
image by digest (`suite.json` `image.evaluation`) runs the repository at tag `v0.2.0`, mounted over
`/opt/flybench/src`. `docker/Dockerfile` builds the evaluation image from the base and this repository:

```bash
docker build -f docker/Dockerfile --build-arg BASE=ghcr.io/arist12/flybench-base@sha256:<digest> \
  -t flybench-release:<version> .
```

The same image serves the agent's container (its workspace and `/job/evaluate`) and the scoring container. Run the
scoring container's evaluator as root: the candidate's processes then run under a uid of their own
(`FLYBENCH_SANDBOX_UID`, default 59999) that cannot write the baselines' files; as another user they share the
evaluator's uid and every receipt says so.

## Running

One MI355X GPU per container: `/dev/kfd`, that GPU's render node, and the groups that own the two device files (pass
numeric ids: the image defines no `render` group). Render nodes are not numbered in GPU order (`renderD128` is often
not the GPU `rocm-smi` calls 0), so pick the node by the GPU's PCI address:

```bash
rocm-smi --showbus                                          # GPU[3] : PCI Bus: 0000:76:00.0
GPU=$(readlink -f /dev/dri/by-path/pci-0000:76:00.0-render)   # (hex digits in lower case) -> /dev/dri/renderD128
git clone --branch v0.2.0 https://github.com/Arist12/flybench.git flybench
docker run --rm -it --device /dev/kfd --device $GPU \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g $GPU) \
  -v $PWD/flybench:/opt/flybench/src:ro \
  ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90 bash
```

Inside, that GPU is the only one (HIP device 0). The agent's container and the scoring container use the same image;
recommended flags for each are in [docs/AGENT_CONTRACT.md](../docs/AGENT_CONTRACT.md).

The image sets everything the evaluator reads (`FLYBENCH_ROOT`, `FLYBENCH_FLYDSL`, `FLYBENCH_REPOSITORIES`,
`FLYBENCH_EXTERNALS`, `FLYBENCH_PYTHON`: `flybench/paths.py`) and a `HOME` every uid can write. `FLYBENCH_ROOT` is
`/opt/flybench/src`, the mount point of the release checkout; the image's editable install imports `flybench` from
there.
`FLYBENCH_SANDBOX_UID` changes the candidate's uid and `FLYBENCH_SANDBOX=0` turns that isolation off (receipts record
it).

## Scoring

Score in a fresh container as root, offline:

```bash
docker run --rm --network none --device /dev/kfd --device $GPU \
  --group-add $(stat -c %g /dev/kfd) --group-add $(stat -c %g $GPU) \
  -v $PWD/flybench:/opt/flybench/src:ro -v $PWD/results:/results \
  ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90 \
  flybench evaluate TASK --patch /results/my.patch --out /results/run1
```

## The base

The base carries everything that does not change with this repository:

| path | content |
|---|---|
| `/opt/venv` | Python 3.12 with PyTorch 2.10 for ROCm 7.2.4, pytest, numpy |
| `/opt/rocm` | ROCm 7.2.4 with rocprofv3 and the LLVM tools |
| `/opt/flybench/repositories/<name>` | production checkouts for agents to read (aiter, vLLM, sgl-amd-mono at the commits production runs and the ports come from); a task may also require one (`requires` in `task.json`), and the evaluator then proves its commit |
| `/opt/flybench/externals/<name>` | the external environments in `environments.json` |

An external environment is production's code at one serving image's pin (aiter, its Triton, the engine's own
modules where a kernel lives there) with its compiled modules, and a JSON manifest in its root that lists every
file's sha256. `environments.json` names each environment, the sha256 of its manifest, the tasks that use it and the
production image it was taken from.

`base-environments.json` records the environment list read back from the base image `suite.json` pins: each name and
the sha256 of its `fbt-xenv.json`. After a base is built and pushed, regenerate it with
`python3 docker/base-environments.py ghcr.io/arist12/flybench-base@sha256:<digest> > docker/base-environments.json`.
`flybench check` fails when that list and `docker/environments.json` differ, and when a shipped task names an
environment the base does not carry. `construction/environments/` holds the builder: an environment is built once per
pin, in a container of the flybench image, from that production image's sources, compiler and packages, and copied
into the base. The evaluator refuses an environment whose manifest hash or files differ; an evaluation that needs it
is then unscorable, never scored over fewer shapes.
