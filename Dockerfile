# addie-models — ADMET prediction service
FROM python:3.11-slim

# CPU service — builds multi-arch in CI. Every dependency is pure-Python or
# publishes an aarch64 wheel on PyPI, DGL included, so nothing here branches on
# the target architecture.

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python packages
RUN pip3 install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn==0.24.0 \
    boto3==1.34.14 \
    httpx==0.25.2 \
    numpy==1.24.3 \
    scipy==1.10.1 \
    rdkit==2023.9.1 \
    pydantic==2.5.0 \
    scikit-learn==1.5.2 \
    onnxruntime==1.18.1 \
    azure-storage-blob==12.19.0 \
    huggingface_hub>=0.20.0 \
    catboost>=1.2.0

# Install PyTorch CPU version separately
# torch 2.1.x + torchdata 0.7.1: required by dgl 2.1.0's graphbolt (see below).
RUN pip3 install --no-cache-dir torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
RUN pip3 install --no-cache-dir torchdata==0.7.1

# Install Chemprop v2 + Lightning for SOTA endpoints (dili, ld50, lipophilicity, pgp_substrate)
# PINNED intentionally. The DILI double-sigmoid handling depends on chemprop v2's
# predict_step already applying the classification sigmoid; an unpinned upgrade could
# silently change that output transform or break .ckpt loading. Bump deliberately and
# re-verify hepatotoxicity parity when changing these. (numpy resolves to 1.26.4.)
RUN pip3 install --no-cache-dir "chemprop==2.2.3" "lightning==2.6.5"

# Install DGL + DGL-Life for GIN supervised masking embeddings (300 dims)
# Required by CatBoost SOTA models trained with 2873-dim features (2573 base + 300 GIN)
# Must match the benchmark: dgllife.model.load_pretrained('gin_supervised_masking')
#
# ARCH NOTE: one version from PyPI on both architectures. The earlier arm64
# branch installed dgl 2.2.0 from `-f https://data.dgl.ai/wheels/torch-2.1/`,
# on the premise that 2.1.0 had "NO linux-aarch64 build anywhere". PyPI does
# publish one: dgl-2.1.0-cp311-cp311-manylinux2014_aarch64.whl (7,443,820
# bytes, not yanked), and it carries libgraphbolt_pytorch_2.1.2.so, matching
# the torch 2.1.2 pinned above — the same graphbolt constraint the x86 build
# satisfies. That makes the DGL index unnecessary, which matters because
# data.dgl.ai no longer resolves (see #6), so the old arm64 branch cannot
# complete a build today.
#
# The two architectures now install identical versions, so the 2.2.0-vs-2.1.0
# skew the old note called out is gone, and with it the caveat that the
# 2026-10-09 GIN-embedding parity run (arm64 2.2.0 vs x86 2.4.0, CCO + aspirin
# agreeing to ~1e-6) was never checked head-to-head against the pinned 2.1.0.
# The import below executes that on both architectures, so the wheel is now
# loaded rather than listed. load_pretrained('gin_supervised_masking') still
# isn't covered: its checkpoint lives on the same dead host, which is what #6
# fixes. Once a cached checkpoint lands, this is the place to load it too.
RUN pip3 install --no-cache-dir dgl==2.1.0 && \
    pip3 install --no-cache-dir "dgllife>=0.3.2"

# Load the wheels rather than trust them. graphbolt picks its native library by
# the literal torch version string, so a torch/dgl skew is a load-time link
# error: this import either resolves or the build stops here, on the real
# architecture, instead of failing at a user's first ADMET request. arm64-check
# runs this on every pull request; docker-publish runs it again per manifest.
RUN python3 -c "import dgl, dgl.graphbolt; print('dgl', dgl.__version__, 'graphbolt loaded')"

# Create working directory
WORKDIR /app

# Copy application code
COPY main.py .
COPY addie_standardized.py .
COPY tdc_sota_integration.py .

# Environment variables
ENV PORT=8025
# Default to the open Hugging Face weights backend (no cloud creds needed).
ENV STORAGE_BACKEND=HF
ENV HF_MODEL_REPO=NovoMCP/addie-models
ENV MODEL_PREFIX=production/
ENV TDC_MODEL_PREFIX=tdc-sota/
ENV TDC_USE_GIN=true

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:8025/health || exit 1

# Run the service
CMD ["python3", "main.py"]
