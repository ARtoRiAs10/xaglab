# syntax=docker/dockerfile:1
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv g++ cmake make ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/xaglab

# Install Python deps first (layer caching)
COPY pyproject.toml setup.py ./
RUN python3 -m pip install --break-system-packages -e ".[dev]" \
    && python3 -m pip install --break-system-packages kickmix --find-links /tmp/kickmix_pkg 2>/dev/null || true

# Copy source and build C++ core
COPY . .
RUN make build

# Verify install
RUN make test

FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/xaglab

COPY --from=builder /workspace/xaglab /workspace/xaglab

ENV PATH="/workspace/xaglab:$PATH"

ENTRYPOINT ["python3", "-m", "xaglab"]
CMD ["--help"]
