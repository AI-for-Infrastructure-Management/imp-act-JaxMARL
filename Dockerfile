# This file was adapted from the original in the process of creating the imp-act adaption of JaxMARL under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

# Use a CUDA runtime image
FROM nvidia/cuda:12.6.2-base-ubuntu22.04

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    wget curl ca-certificates git build-essential bzip2 && \
    rm -rf /var/lib/apt/lists/*

# Install uv (standalone binary) 
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:$PATH"
ENV PATH="/root/.local/bin:/root/.cargo/bin:$PATH"

# Git commands on a local repository mounted into the container (owned by another user)
RUN git config --global --add safe.directory '*'

# The venv /opt/venv lies outside the project directory, so that a local repository mounted over
# /workspace/imp-act-JaxMARL does not hide it; the venv is needed to avoid conflicts with system
# cuda/python packages
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
# make sure Python in this venv is used by default
ENV PATH="/opt/venv/bin:$PATH"

# Install Python 3.10 and the pinned dependencies of the GPU version (uv.lock, versions of the final
# runs), first without JaxMARL and IMP-act, so that this layer is reused when only the code changes
WORKDIR /workspace/imp-act-JaxMARL
COPY pyproject.toml uv.lock .python-version ./
COPY imp-act/pyproject.toml imp-act/
RUN uv sync --frozen --no-cache --all-extras --group cuda --no-install-project --no-install-package imp-act

# Copy the local repositories (IMP-act in ./imp-act) and install JaxMARL and IMP-act in editable mode
COPY . .
RUN uv sync --frozen --no-cache --all-extras --group cuda

# Clean up
RUN rm -rf \
    ~/.cache \
    /root/.cache \
    /var/lib/apt/lists/* \
    /tmp/* \
    /var/tmp/* \
    /usr/share/doc/* \
    /usr/share/man/* \
    /usr/share/info/* \
    /var/cache/apt/* && \
    apt-get autoremove -y && apt-get clean

# Set final working directory
WORKDIR /workspace/imp-act-JaxMARL