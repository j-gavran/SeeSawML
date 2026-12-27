# CI also builds the legacy image, with the values of an older PyTorch for older GPUs
ARG CUDA_VERSION=13.3.0

# Use NVIDIA CUDA base image with Python for PyTorch GPU support
FROM registry.cern.ch/docker.io/nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04

# The PyTorch extra of pyproject.toml
ARG TORCH_EXTRA=torch-cu132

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
COPY --from=ghcr.io/astral-sh/uv:0.12.6 /uv /usr/local/bin/uv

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

# Install the exact versions of uv.lock into the system Python instead of a venv
RUN UV_PROJECT_ENVIRONMENT=$(python -c "import sys; print(sys.prefix)") \
    uv sync --frozen --no-install-project --no-cache \
    --extra ${TORCH_EXTRA} --extra f9columnar --extra jupyter --group dev --group docs

# Set Python to run in unbuffered mode
ENV PYTHONUNBUFFERED=1

# NVIDIA runtime environment variables
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# Flag for setup.sh to detect Docker environment
ENV SEESAWML_DOCKER=1

# Let setup.sh install SeeSawML in editable mode as a non-root user (ml.cern.ch)
RUN chmod a+w $(python -c "import sysconfig; print(sysconfig.get_path('purelib'), sysconfig.get_path('scripts'))")

# Start script: Jupyter on Kubeflow (ml.cern.ch), python otherwise
COPY docker/kubeflow_cern.sh /usr/local/bin/kubeflow_cern.sh
RUN chmod +x /usr/local/bin/kubeflow_cern.sh && mkdir -p /home/jovyan && chmod 777 /home/jovyan

# Welcome banner for interactive shells
COPY docker/motd.txt /etc/motd
RUN echo 'if [[ $- == *i* ]]; then cat /etc/motd; fi' >> /etc/bash.bashrc

# Default command, the NVIDIA base image ENTRYPOINT is kept
EXPOSE 8888
CMD ["/usr/local/bin/kubeflow_cern.sh"]
