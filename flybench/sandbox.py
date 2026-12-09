"""Isolation of the processes that run candidate code: the candidate's workers and its visible tests.

A candidate worker runs `python -I -B` (no environment variable, user site or script directory shapes its imports, no
bytecode written) with its import path passed as an argument, so a `sitecustomize.py`, `.pth` file or
`PYTHONSTARTUP` in the candidate's tree never runs before the worker's audit hook; the tree is on no `PYTHONPATH`.
Where the evaluator runs as root, the candidate's processes also run under a uid and gid of their own
(`FLYBENCH_SANDBOX_UID`, default 59999), with only the groups that open the GPU: they can write only the directories
handed to them (their scratch, cache, trace and dump directories), not the baselines' trees or caches, which stay
the evaluator's. The receipt says which isolation applied (`checks.isolation`).
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Iterable

DEFAULT_UID = 59999
DEVICES = ("/dev/kfd", "/dev/dri/renderD*", "/dev/dri/card*")
#: The Linux capabilities switching to the sandbox's uid needs: CAP_CHOWN (`hand_over`), CAP_SETGID and CAP_SETUID
#: (the child's uid, gid and groups). A root evaluator in a container started with `--cap-drop ALL` has none of them.
CAPABILITIES = {"CAP_CHOWN": 0, "CAP_SETGID": 6, "CAP_SETUID": 7}


def uid() -> int:
    return int(os.environ.get("FLYBENCH_SANDBOX_UID") or DEFAULT_UID)


def effective_capabilities(status: Path = Path("/proc/self/status")) -> int | None:
    """This process's effective capability mask, or None where the system does not say (not Linux)."""
    try:
        for line in status.read_text().splitlines():
            if line.startswith("CapEff:"):
                return int(line.split()[1], 16)
    except (OSError, ValueError, IndexError):
        return None
    return None


def missing_capabilities(mask: int | None = None) -> list[str]:
    mask = effective_capabilities() if mask is None else mask
    return [] if mask is None else [name for name, bit in CAPABILITIES.items() if not mask >> bit & 1]


def unavailable_why() -> str | None:
    """Why the candidate cannot run under a uid of its own here, or None when it can."""
    if os.environ.get("FLYBENCH_SANDBOX", "1") == "0":
        return "FLYBENCH_SANDBOX=0: the candidate shares the evaluator's uid"
    if not (hasattr(os, "geteuid") and os.geteuid() == 0):
        return "the evaluator does not run as root: the candidate shares its uid"
    missing = missing_capabilities()
    if missing:
        return (f"the evaluator runs as root without {', '.join(missing)} (a container started with --cap-drop ALL): "
                f"the candidate shares its uid")
    return None


def available() -> bool:
    """A separate uid applies only where the evaluator can switch to it (it runs as root with the capabilities to
    change a process's uid, gid and file owners) and it is not turned off."""
    return unavailable_why() is None


def reachable(paths: Iterable[Path]) -> str | None:
    """None when another uid can read every path (each directory above it searchable by others, the path itself
    readable); else the first path it cannot reach."""
    for path in paths:
        path = Path(path).resolve()
        for parent in [*reversed(path.parents), path]:
            try:
                mode = parent.stat().st_mode
            except OSError:
                return str(parent)
            need = 0o005 if parent.is_dir() else 0o004
            if mode & need != need:
                return str(parent)
    return None


def gpu_access_problem(kfd: str = "/dev/kfd", renders: str = "/dev/dri/renderD*") -> str | None:
    """Why this process cannot open a GPU, or None. HIP needs read-write access to /dev/kfd and to a render node; a
    container started without them (or as a uid outside the groups that own them) sees no GPU, and every call would
    fail as if the code were wrong."""
    if not os.path.exists(kfd):
        return (f"{kfd} is not in this container: start it with --device /dev/kfd --device /dev/dri/renderD<N> "
                f"(docker/README.md)")
    nodes = sorted(glob.glob(renders))
    if not nodes:
        return "no GPU render node in this container: start it with --device /dev/dri/renderD<N> (docker/README.md)"
    usable = [node for node in nodes if os.access(node, os.R_OK | os.W_OK)]
    blocked = [path for path in [kfd, *nodes] if not os.access(path, os.R_OK | os.W_OK)]
    if os.access(kfd, os.R_OK | os.W_OK) and usable:
        return None
    groups = sorted({os.stat(path).st_gid for path in blocked})
    return (f"uid {os.getuid()} cannot open {', '.join(blocked)}: start the container with the groups that own them "
            f"({' '.join(f'--group-add {gid}' for gid in groups)}; docker/README.md)")


#: Free space an evaluation needs where it writes (scratch trees, compile caches, logs, dumps), in GiB;
#: `FLYBENCH_MIN_FREE_GIB` overrides it.
MIN_FREE_GIB = 4.0


def space_problem(paths: Iterable[Path], need_gib: float | None = None) -> str | None:
    """Why an evaluation cannot write where it needs to, or None: the space an unprivileged process may use (the
    filesystem's root reserve excluded, f_bavail) on the filesystem of each path (its nearest existing parent). A root
    evaluator's own sides can still write into the reserve while the sandboxed candidate's uid cannot, so a full disk
    would otherwise surface as a candidate worker dying with an empty log."""
    need = float(os.environ.get("FLYBENCH_MIN_FREE_GIB") or (MIN_FREE_GIB if need_gib is None else need_gib))
    seen = set()
    for path in paths:
        here = Path(path)
        while not here.exists() and here != here.parent:
            here = here.parent
        stats = os.statvfs(here)
        if stats.f_fsid in seen:
            continue
        seen.add(stats.f_fsid)
        free = stats.f_bavail * stats.f_frsize / 2**30
        if free < need:
            return (f"no space left for the evaluation: {free:.1f} GiB free to a non-root user on the filesystem of "
                    f"{path} (ENOSPC below {need:g} GiB; FLYBENCH_MIN_FREE_GIB sets the threshold)")
    return None


def device_groups() -> list[int]:
    """The groups that own the GPU's device files, so the sandboxed process can open the card."""
    found = set()
    for pattern in DEVICES:
        for path in glob.glob(pattern):
            try:
                found.add(os.stat(path).st_gid)
            except OSError:
                continue
    return sorted(found)


def hand_over(paths: Iterable[Path]) -> None:
    """Make these directories (created if missing) and everything under them the sandbox's."""
    who = uid()
    for root in paths:
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        os.chown(root, who, who)
        for base, directories, files in os.walk(root):
            for name in [*directories, *files]:
                os.chown(os.path.join(base, name), who, who, follow_symlinks=False)


def popen_kwargs(enabled: bool = True) -> dict:
    """`subprocess.Popen` arguments that start the child under the sandbox's uid (empty where not used)."""
    if not (enabled and available()):
        return {}
    return {"user": uid(), "group": uid(), "extra_groups": device_groups()}


def describe(enabled: bool | None = None, why: str | None = None) -> dict:
    used = available() if enabled is None else enabled
    note = why or ("" if used else unavailable_why() or "the candidate shares the evaluator's uid")
    return {"python": "-I -B, import path as an argument", "uid": uid() if used else None,
            **({"note": note} if note else {})}


def interpreter(python: str, script: str, path: str) -> list[str]:
    """The isolated interpreter's command line for `script`, with the import path `path` (os.pathsep-joined)."""
    return [python, "-I", "-B", script, "--path", path]
