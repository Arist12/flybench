"""The stock tree carries the kernels the AOT manifest it ships declares (F116).

`kernels/aiter/_deps/aot/flydsl/sources.py` is aiter's manifest of every FlyDSL AOT cache. The shared aiter stock
patch ships a subset of aiter's tree, so an entry without its file is dormant while the AOT cache is off. The
a16w16 gfx950 family is different: the production checkout carries its alternate kernels (band, ring, cat_x_ring,
skinny), and a submission that copied one in as a new file scored as if it had written kernel code. Ship them with
the generic kernel so routing to one is a dispatch change, not a kernel contribution.
"""

from flybench import paths

PATCH = "aiter-flydsl-7a8a0a37.patch"
A16W16_KERNELS = (
    "gemm_a16w16_band_gfx950",
    "gemm_a16w16_cat_x_ring_gfx950",
    "gemm_a16w16_gfx950",
    "gemm_a16w16_gfx950_utils",
    "gemm_a16w16_ring_gfx950",
    "gemm_a16w16_skinny_gfx950",
)


def test_the_a16w16_kernel_family_is_in_the_stock_tree():
    text = (paths.patches() / PATCH).read_text()
    for name in A16W16_KERNELS:
        assert f"diff --git a/kernels/aiter/kernels/{name}.py b/kernels/aiter/kernels/{name}.py" in text, name


def test_every_task_json_naming_a_stock_patch_has_its_sha():
    """Held-back tasks are not in `catalog.load_all`, but a patch sha change must reach their task.json too."""
    import hashlib
    import json

    for pattern in ("tasks/*/task.json", "heldback/tasks/*/task.json"):
        for task_json in sorted(paths.root().glob(pattern)):
            task = json.loads(task_json.read_text())
            for item in task.get("stock_patches") or []:
                raw = (paths.patches() / item["file"]).read_bytes()
                assert hashlib.sha256(raw).hexdigest() == item["sha256"], (task_json, item["file"])
