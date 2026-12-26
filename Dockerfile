# Safe Imitation Learning of NMPC for Flexible Robots (IROS 2024): headless demo.
#
# It evaluates the released policies (no training) against the acados NMPC, with
# and without the predictive safety filter, on the authors' near-wall tasks.
#
# Build:  docker build -t flexible_arm:demo .
# Run:    docker run --rm flexible_arm:demo
# More:   docker run --rm -e EPISODES=100 -e SETTINGS=near_wall,near_wall_flex,random \
#                -e POLICIES=all -v "$PWD/out:/out" -e OUT_DIR=/out flexible_arm:demo
# CPU only; no GPU, no display.
FROM python:3.10-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake curl git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# acados of 29 August 2023, and the template renderer that it downloads on first use.
ARG ACADOS_VERSION=v0.2.3
ARG BLASFEO_TARGET=X64_INTEL_HASWELL
ENV ACADOS_SOURCE_DIR=/opt/acados
ENV LD_LIBRARY_PATH=/opt/acados/lib
RUN git clone --depth 1 --branch ${ACADOS_VERSION} https://github.com/acados/acados.git /opt/acados \
    && cd /opt/acados \
    && git submodule update --init --depth 1 external/blasfeo external/hpipm external/qpoases \
    && cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DACADOS_WITH_QPOASES=ON \
        -DBLASFEO_TARGET=${BLASFEO_TARGET} -DHPIPM_TARGET=AVX -DACADOS_INSTALL_DIR=/opt/acados \
    && cmake --build build --target install -j3 \
    && rm -rf build \
    && mkdir -p bin \
    && curl -fsSL --retry 5 -C - -o bin/t_renderer \
        https://github.com/acados/tera_renderer/releases/download/v0.0.34/t_renderer-v0.0.34-linux \
    && chmod 755 bin/t_renderer

RUN pip install --no-cache-dir --retries 10 --timeout 120 "setuptools==68.2.2" "wheel==0.41.2" \
        "numpy==1.24.4" "sympy==1.12" "networkx==3.1" "jinja2==3.1.2" "markupsafe==2.1.3" \
        "filelock==3.12.4" "typing-extensions==4.8.0" \
    && pip install --no-cache-dir --no-deps --retries 10 --timeout 120 \
        --index-url https://download.pytorch.org/whl/cpu "torch==2.0.1+cpu"
COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --retries 10 --timeout 120 -r /tmp/requirements.txt \
    && pip install --no-cache-dir --no-deps /opt/acados/interfaces/acados_template

# The authors' submodule (a Gymnasium fork of imitation) and its seals commit. The
# fork asks for stable-baselines3 2.0, the policies were saved with 2.1: --no-deps.
ARG IMITATION_COMMIT=a88444c95768058119343a25b1507219a42c0411
ARG SEALS_COMMIT=440d5a79a3ba4c8a7afc0a1bc7cd7d853d4ddea6
RUN SETUPTOOLS_SCM_PRETEND_VERSION=0.4.0 pip install --no-cache-dir --no-deps \
        "git+https://github.com/Erfi/imitation.git@${IMITATION_COMMIT}" \
    && SETUPTOOLS_SCM_PRETEND_VERSION=0.2.0 pip install --no-cache-dir --no-deps \
        "git+https://github.com/HumanCompatibleAI/seals.git@${SEALS_COMMIT}"

RUN useradd --create-home --uid 1000 demo
WORKDIR /home/demo/flexible_arm
COPY --chown=demo:demo . .
RUN chown demo:demo /home/demo/flexible_arm
USER demo
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/home/demo/flexible_arm MPLBACKEND=Agg OMP_NUM_THREADS=1
CMD ["python", "docker/run_demo.py"]
