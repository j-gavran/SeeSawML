# Use NVIDIA CUDA base image with Python for PyTorch GPU support
FROM registry.cern.ch/docker.io/nvidia/cuda:13.3.0-runtime-ubuntu24.04

# Set working directory
WORKDIR /app

# Python version
ENV PYTHON_VERSION=3.14.3

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    default-jre-headless \
    git \
    nvtop \
    rsync \
    xrootd-client \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install Python via uv to a fixed location
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install $PYTHON_VERSION && \
    PYTHON_BIN=$(dirname $(uv python find $PYTHON_VERSION)) && \
    ln -s $PYTHON_BIN/python /usr/local/bin/python && \
    ln -s $PYTHON_BIN/python3 /usr/local/bin/python3 && \
    ln -sf $PYTHON_BIN /opt/python/bin
ENV PATH="/opt/python/bin:$PATH"

# Copy project files for dependency installation
COPY pyproject.toml .
COPY uv.lock .

# Install setuptools first (needed to build hydra-core from source)
# This will get removed once hydra-core is stable for Python 3.14 and available on PyPI
RUN uv pip install --system --break-system-packages --no-cache-dir "setuptools<81"

# Install dependencies system-wide with CUDA 13.0 PyTorch
RUN uv pip install --system --break-system-packages --no-cache-dir --no-build-isolation-package hydra-core -r pyproject.toml --extra torch-cu130 --extra f9columnar --group dev --group docs

# Set Python to run in unbuffered mode
ENV PYTHONUNBUFFERED=1

# NVIDIA runtime environment variables
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Flag for setup.sh to detect Docker environment
ENV SEESAWML_DOCKER=1

# Default command
CMD ["python"]
