# finrag — retrieval-augmented question answering over SEC 10-K filings.
#
# Two stages so the runtime image carries no compiler and no build metadata,
# and one deliberate choice in each.
#
# Build:  docker build -t finrag .
# Run:    docker compose up

# ----------------------------------------------------------------- builder
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /src
# Exactly the versions requirements.lock pins, each checked against its hash,
# so a rebuild months from now installs what was tested rather than whatever
# the resolver finds that day. The lock comes in alone: editing a source file
# does not reinstall torch. It pins the CPU-only torch build from PyTorch's
# index; the default wheel bundles CUDA -- roughly two gigabytes of it --
# which a container with no GPU can do exactly nothing with.
#
# Regenerate after changing dependencies (the command is in the lock's header):
#   uv pip compile pyproject.toml --extra local --extra api --extra app --extra groq
#     --extra vertex --python-version 3.12 --python-platform x86_64-unknown-linux-gnu
#     --extra-index-url https://download.pytorch.org/whl/cpu
#     --index-strategy unsafe-best-match --emit-index-url --generate-hashes
#     -o requirements.lock
COPY requirements.lock ./
RUN pip install --require-hashes -r requirements.lock

COPY pyproject.toml README.md ./
COPY src ./src
# The package alone: its dependencies are the lock's, not a fresh resolve.
RUN pip install --no-deps .

# The shipped index, unpacked here so the runtime image carries the directory
# rather than the archive, and no container unpacks at startup -- where every
# cold start paid for it and concurrent first requests raced on it.
COPY data/chroma_local.tar.xz /src/data/
RUN FINRAG_DATA_ROOT=/src/data python -c \
    "from finrag.bootstrap import ensure_index; assert ensure_index(), 'nothing unpacked'"

# ----------------------------------------------------------------- runtime
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/models \
    # gRPC logs one line per file descriptor after a fork, and the embedding
    # model forks on load.
    GRPC_VERBOSITY=ERROR \
    FINRAG_DATA_ROOT=/app/data

# curl is for the healthcheck below; nothing else needs it.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/venv /opt/venv

# The user is created *before* the models are fetched, and the fetch runs as
# that user. Doing it the other way -- warmup as root, then chown -R -- rewrites
# every file's ownership, and a layer that touches 184MB of model weights
# stores all 184MB again. The image carried the cache twice.
RUN useradd --create-home --uid 10001 finrag \
    && mkdir -p /opt/models /app/data \
    && chown -R finrag:finrag /opt/models /app
USER finrag
WORKDIR /app

# Bake both models. Without this the first request downloads ~175MB from
# HuggingFace, making a cold container slow and making answers depend on
# HuggingFace being reachable at that moment.
RUN finrag warmup
# Both models are in the image now. A request must never wait on HuggingFace,
# and with this set a missing file fails loudly instead of downloading.
ENV HF_HUB_OFFLINE=1

# ENV PATH above covers `docker exec ... bash`, which is an interactive
# non-login shell. It does NOT cover a *login* shell -- `bash -lc`, `sh -lc`,
# and most CI runners -- because those source /etc/profile, which overwrites
# PATH and drops /opt/venv/bin. The result is `finrag: command not found`
# inside an image whose whole job is running finrag.
RUN echo 'export PATH="/opt/venv/bin:$PATH"' >> /home/finrag/.profile

# compose mounts ./data over this for local work; a deployed container serves
# the index it was built with. Chroma opens its database read-write, so the
# files belong to the user that runs the server.
COPY --from=builder --chown=finrag:finrag /src/data/chroma_local /app/data/chroma_local
COPY --chown=finrag:finrag app.py ./

EXPOSE 8000 8501

# /ready rather than /health: a container with no index is alive and useless,
# and an orchestrator should know the difference.
HEALTHCHECK --interval=30s --timeout=10s --start-period=90s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT:-8000}/ready" || exit 1

# Cloud Run names the port in $PORT; elsewhere it is unset and 8000 stands.
# exec, so the server is PID 1 and receives the platform's SIGTERM.
CMD ["sh", "-c", "exec finrag serve --host 0.0.0.0 --port ${PORT:-8000}"]
