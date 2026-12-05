"""Install shapecap when SHAPECAP_DIR is set, then run the image's own sitecustomize."""

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))

if os.environ.get("SHAPECAP_DIR"):
    try:
        import shapecap_core

        shapecap_core.install()
    except Exception as exc:  # never stop the interpreter
        sys.stderr.write(f"[shapecap] install failed: {type(exc).__name__}: {exc}\n")

# This file shadows any sitecustomize later on sys.path; load that one too.
try:
    import importlib.util

    for _p in sys.path:
        if not _p or os.path.abspath(_p) == _here:
            continue
        _cand = os.path.join(_p, "sitecustomize.py")
        if os.path.isfile(_cand):
            _spec = importlib.util.spec_from_file_location("_image_sitecustomize", _cand)
            _mod = importlib.util.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            break
except Exception as exc:
    sys.stderr.write(f"[shapecap] image sitecustomize failed: {type(exc).__name__}: {exc}\n")
