# flybench evaluation image: the evaluator, the agent workspace tools and everything a task runs, for one MI355X.
#
# BASE provides ROCm 7.2.4, PyTorch 2.10 (/opt/venv, Python 3.12), rocprofv3, git, and the production side:
#   /opt/flybench/repositories/<name>   production checkouts at the pins tasks import (aiter, vLLM, sgl-amd-mono)
#   /opt/flybench/externals/<name>      the external environments listed in docker/environments.json
# docker/README.md says how the base is assembled; the release's base digest is recorded in suite.json.
ARG BASE
FROM ${BASE}
LABEL org.opencontainers.image.source="https://github.com/Arist12/flybench" \
      org.opencontainers.image.description="flybench evaluation image" \
      org.opencontainers.image.licenses="Apache-2.0"

ARG FLYDSL_VERSION=0.5.5
ARG FLYDSL_COMMIT=f9b9d2e9b5815496081c40c26cf87709c05f1018
ARG FLYDSL_WHEEL_SHA256=fc476eeac3674a259dc7ad19ee23787ca66a03599b43805d51cf84be7b1100d1

# FlyDSL at the pinned release: the compiler and runtime from the published wheel (checked by sha256), and its
# source tree, from which every task's starting tree is copied.
RUN /opt/venv/bin/python -m pip download --no-deps --no-cache-dir -q -d /tmp/wheel "flydsl==${FLYDSL_VERSION}" \
 && echo "${FLYDSL_WHEEL_SHA256}  /tmp/wheel/flydsl-${FLYDSL_VERSION}-cp312-cp312-manylinux_2_27_x86_64.whl" | sha256sum -c - \
 && /opt/venv/bin/python -m pip install --no-deps --no-cache-dir --force-reinstall -q /tmp/wheel/*.whl \
 && rm -rf /tmp/wheel \
 && git clone -q --depth 1 --branch "v${FLYDSL_VERSION}" https://github.com/ROCm/FlyDSL /opt/flybench/flydsl \
 && test "$(git -C /opt/flybench/flydsl rev-parse HEAD)" = "${FLYDSL_COMMIT}" \
 && /opt/venv/bin/python -c "import flydsl; assert flydsl.__version__.startswith('${FLYDSL_VERSION}')"

# rocprof-compute needs Python packages the image does not carry; rocprofv3 (and /job/evaluate --profile) is the
# supported profiler, so the broken entry point is removed rather than left to fail.
RUN rm -f /opt/rocm/bin/rocprof-compute /opt/rocm/bin/omniperf

# Every uid reads (and runs what is executable) under /opt/flybench, and none but root writes there: the agent may run
# under any uid, and the candidate's processes run under a uid of their own. Only entries that need it are changed: a
# `chmod -R` over the base's trees would copy every file of /opt/flybench/externals into this layer (16 GB).
COPY . /opt/flybench/src
RUN /opt/venv/bin/python -m pip install --no-deps --no-cache-dir -q -e /opt/flybench/src \
 && /opt/venv/bin/flybench check \
 && find /opt/flybench ! -type l \( ! -perm -o=r -o \( -type d ! -perm -o=x \) -o \( -type f -perm -u=x ! -perm -o=x \) \
      -o -perm -o=w \) -exec chmod a+rX,go-w {} + \
 && rm -rf /root/.cache \
 && install -d -m 1777 /tmp/home

ENV FLYBENCH_ROOT=/opt/flybench/src \
    FLYBENCH_FLYDSL=/opt/flybench/flydsl \
    FLYBENCH_REPOSITORIES=/opt/flybench/repositories \
    FLYBENCH_EXTERNALS=/opt/flybench/externals \
    FLYBENCH_PYTHON=/opt/venv/bin/python \
    PATH=/opt/venv/bin:/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH \
    HOME=/tmp/home \
    USER=flybench
# A uid without an entry in /etc/passwd (`docker run --user 1000:1000`, how the agent's container runs) would get
# HOME=/, which it cannot write (FlyDSL's compile cache ~/.flydsl, Triton's, the agent's own files), and no user name:
# `import torch._dynamo` (and so `import aiter`) raises KeyError in getpass.getuser() unless USER is set.
WORKDIR /job
