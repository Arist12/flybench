#!/usr/bin/env python3
"""Print the environment list of a flybench base image as docker/base-environments.json.

The list is the base's `/opt/flybench/externals/<name>/fbt-xenv.json` sha256 for every directory it carries.
`flybench check` compares it with `docker/environments.json` and with every environment a shipped task names, so a
base rebuilt without a release environment (or carrying a stale one) fails the release check.

usage: python3 docker/base-environments.py <base-image> > docker/base-environments.json
The image must be in the local docker store (docker pull <base-image> first if needed).
"""
import json
import subprocess
import sys

SCHEMA = "flybench.base-environments/1"
READ = r'''
import hashlib, json, os
root = "/opt/flybench/externals"
envs = {name: hashlib.sha256(open(os.path.join(root, name, "fbt-xenv.json"), "rb").read()).hexdigest()
        for name in sorted(os.listdir(root))}
print(json.dumps(envs))
'''


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    image = sys.argv[1]
    out = subprocess.check_output(
        ["docker", "run", "--rm", "--network", "none", "--entrypoint", "/opt/venv/bin/python", image, "-c", READ],
        text=True)
    print(json.dumps({"schema": SCHEMA, "image": image, "environments": json.loads(out)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
