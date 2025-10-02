FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive

ENV TZ=America/Chicago \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    REQUIRES_PYTHON=">=3.11" \
    HDF5_USE_FILE_LOCKING=FALSE \
    NUMBA_CACHE_DIR=/tmp

# base deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git ca-certificates tzdata python3 python3-venv python3-dev build-essential \
 && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ >/etc/timezone \
 && rm -rf /var/lib/apt/lists/*

# uv installer
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/bin/uv
RUN chmod 755 /usr/bin/uv

# match your HPC uid/gid
ARG USER_ID=271030
ARG USER_GID=600651
ARG USER_NAME=msalehjahromi
ARG USER_GROUP=imag_phy-rsrch

# create primary group with the right name, then user
RUN groupadd -g ${USER_GID} ${USER_GROUP} \
 && useradd -m -s /bin/bash -u ${USER_ID} -g ${USER_GID} -G sudo ${USER_NAME} \
 && echo "${USER_NAME} ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

# **Create and chown workspace BEFORE switching user**
RUN mkdir -p /workspace && chown -R ${USER_ID}:${USER_GID} /workspace

# now switch to non-root
USER ${USER_NAME}

WORKDIR /workspace
ENV VIRTUAL_ENV=/workspace/venv
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

# Python 3.11 venv
RUN uv venv "$VIRTUAL_ENV" --python 3.11 \
 && uv pip install -U pip wheel setuptools

# PyTorch + torchvision for CUDA 12.4
# PyTorch + torchvision (CUDA 12.8 wheels for torch 2.7)
RUN uv pip install --index-url https://download.pytorch.org/whl/cu126 \
    "torch==2.6.*" "torchvision"


# DINOv3 runtime deps (no dev linters)
RUN uv pip install \
    ftfy omegaconf regex scikit-learn submitit termcolor torchmetrics

CMD ["bash"]
