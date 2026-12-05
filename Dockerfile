# syntax=docker/dockerfile:1
# NVDA market-intelligence service (FastAPI + autonomous agent).
# Build: docker build -t nvda-app .   Run via: docker compose up --build -d

ARG PYTHON_IMAGE=python:3.12-slim

# ---------- builder: resolve the locked environment with uv ----------
FROM ${PYTHON_IMAGE} AS builder
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
RUN pip install "uv>=0.5,<1"
WORKDIR /app
# Dependencies first (cached layer), project afterwards.
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src/ ./src/
RUN uv sync --frozen --no-dev --no-editable \
 # Test runner only (versions pinned to uv.lock); dvc is intentionally NOT in the image.
 && uv pip install --python /app/.venv/bin/python "pytest==9.2.0" "pytest-asyncio==1.5.0"

# ---------- runtime ----------
FROM ${PYTHON_IMAGE} AS runtime
ARG APP_UID=10001
ARG VERSION=dev
LABEL org.opencontainers.image.title="nvda-market-intelligence" \
      org.opencontainers.image.version="${VERSION}"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:${PATH}" \
    PYTHONPATH="/app/src:/app" \
    PYTEST_ADDOPTS="-p no:cacheprovider" \
    DATA_MODE=offline \
    DATASET_PATH=/data/nvda.csv \
    EVIDENCE_PATH=/evidence \
    MODELS_DIR=/models \
    APP_VERSION=${VERSION}
RUN apt-get update \
 && apt-get install -y --no-install-recommends make \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid ${APP_UID} --create-home --home-dir /home/app app \
 && mkdir -p /evidence /models /data \
 && chown app:app /evidence /models
WORKDIR /app
COPY --from=builder /app/.venv /app/.venv
COPY pyproject.toml uv.lock Makefile ./
COPY src/ ./src/
COPY mock/ ./mock/
COPY tests/ ./tests/
# The development CSV is NOT baked in: it is mounted read-only at /data/nvda.csv.
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]
