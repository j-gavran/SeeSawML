# Use NVIDIA CUDA base image with Python for PyTorch GPU support
FROM registry.cern.ch/docker.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

# Set working directory
WORKDIR /app

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install Python and system dependencies
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-dev \
    build-essential \
    git \
    rsync \
    xrootd-client \
    && rm -rf /var/lib/apt/lists/*

# Make python3.12 the default python
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.12 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy project files for dependency installation
COPY pyproject.toml .
COPY uv.lock .

# Install dependencies system-wide with CUDA 12.8 PyTorch
RUN uv pip install --system --break-system-packages --no-cache-dir -r pyproject.toml --extra torch-cu128 --extra f9columnar --group dev

# Set Python to run in unbuffered mode
ENV PYTHONUNBUFFERED=1

# NVIDIA runtime environment variables
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Flag for setup.sh to detect Docker environment
ENV SEESAWML_DOCKER=1

# Default command
CMD ["python"]
