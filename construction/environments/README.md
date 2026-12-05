# External environment builder

`xenv_build.py` builds an external environment: production's source at a pin, the aiter JIT
modules and template ops the spec asks to compile, Python packages and single files copied from a
production image (for example Triton), small C++ shims built against the stand-in image's torch,
and a manifest with a sha256 for every file. It can also prove an environment against a manifest
and print its description.

## Run

Run it inside a stand-in container that has the flybench image, a GPU for aiter's architecture
probe, and the spec's archives and copied packages unpacked under `--src`:

    python3 xenv_build.py build SPEC --src /path/to/src --out /path/to/new-env --jobs 48
    python3 xenv_build.py check /path/to/new-env --manifest SHA256
    python3 xenv_build.py describe /path/to/new-env

`SPEC` is a JSON file; a bare name resolves to `environments/<name>.json` next to the script (the specs are
maintained with the construction tools and are not shipped here).
`build` refuses an existing `--out` directory and writes the environment tree (`aiter/`, `jit/`,
`tops/`, `site-<name>/`, `vendor/` and checkout directories as the spec requests). It records
`XENV_IMAGE` as the build image and writes the manifest last. `check` recomputes every file's
sha256 and exits 1 on a mismatch; `describe` prints the name, manifest sha256 and components.

The script imports the benchmark package's `xenv` manifest module, so that package must be on `PYTHONPATH`.
