# Minimal MLflow tracking server (SQLite backend + proxied artifact store).
FROM python:3.12-slim
ARG MLFLOW_VERSION=3.18.0
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
RUN pip install "mlflow==${MLFLOW_VERSION}" \
 && useradd --system --uid 10002 --create-home mlflow \
 && mkdir -p /mlflow/artifacts && chown -R mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow
EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4).status == 200 else 1)"
# Host-header allow-list (MLflow >= 3.5 security middleware) comes from MLFLOW_SERVER_ALLOWED_HOSTS.
CMD ["sh", "-c", "exec mlflow server --host 0.0.0.0 --port 5000 --backend-store-uri sqlite:////mlflow/mlflow.db --artifacts-destination /mlflow/artifacts --serve-artifacts --workers 1 ${MLFLOW_SERVER_ALLOWED_HOSTS:+--allowed-hosts \"$MLFLOW_SERVER_ALLOWED_HOSTS\"} ${MLFLOW_SERVER_CORS_ALLOWED_ORIGINS:+--cors-allowed-origins \"$MLFLOW_SERVER_CORS_ALLOWED_ORIGINS\"}"]
