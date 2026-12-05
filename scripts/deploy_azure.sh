#!/usr/bin/env bash
# Deploy the CI-built GHCR image to Azure Container Apps (public HTTPS demo).
# Prereqs: `az login`, GHCR package visibility = public. Idempotent: re-running updates the app.
#
# Design choices (see README "Hosted demo"):
#  * exactly ONE replica (min=max=1): the agent must be the only writer for a session;
#    two replicas would race to submit the same event.
#  * boots in offline mode; the reviewer connects the market API from the pop-up at "/".
#  * the dataset is not baked into the image: it is fetched at start from the DVC Azure
#    remote and verified against the DVC md5 (same bytes as `dvc pull`).
#  * storage is the container's local disk: a revision restart loses SQLite/evidence.
set -euo pipefail

RG=${RG:-nvda-lab}
LOC=${LOC:-centralindia}
ENV_NAME=${ENV_NAME:-nvda-env}
APP=${APP:-nvda-22i-1097}
IMAGE=${IMAGE:-ghcr.io/m-ayan-asif/nvda-22i-1097:latest}
MD5=$(awk '/md5:/{print $NF; exit}' data/nvda.csv.dvc)
DATASET_URL="https://nvda22i1097dvc.blob.core.windows.net/nvda-dvc/store/files/md5/${MD5:0:2}/${MD5:2}"

az provider register -n Microsoft.App --wait >/dev/null
az provider register -n Microsoft.OperationalInsights --wait >/dev/null
az group create -n "$RG" -l "$LOC" -o none

if ! az containerapp env show -g "$RG" -n "$ENV_NAME" -o none 2>/dev/null; then
  az containerapp env create -g "$RG" -n "$ENV_NAME" -l "$LOC" -o none
fi

# /evidence and /models are owned by the non-root app user in the image; the CSV goes
# under the app user's home (the image's /data is a read-only mount point in compose).
ENVVARS=(ROLL_NO=22I-1097 DATA_MODE=offline DATASET_PATH=/home/app/data/nvda.csv
         DATASET_URL="$DATASET_URL" DATASET_MD5="$MD5"
         EVIDENCE_PATH=/evidence MODELS_DIR=/models MLFLOW_TRACKING_URI=)

if az containerapp show -g "$RG" -n "$APP" -o none 2>/dev/null; then
  az containerapp update -g "$RG" -n "$APP" --image "$IMAGE" --set-env-vars "${ENVVARS[@]}" -o none
else
  az containerapp create -g "$RG" -n "$APP" --environment "$ENV_NAME" --image "$IMAGE" \
    --ingress external --target-port 8000 --min-replicas 1 --max-replicas 1 \
    --cpu 1.0 --memory 2.0Gi --env-vars "${ENVVARS[@]}" -o none
fi
# Optional: the per-student market API token, stored as a Container Apps secret (never in Git
# or plain env). With it set, the reviewer only enters the market API URL in the pop-up.
#   MARKET_API_TOKEN=... scripts/deploy_azure.sh
if [ -n "${MARKET_API_TOKEN:-}" ]; then
  az containerapp secret set -g "$RG" -n "$APP" --secrets "market-api-token=$MARKET_API_TOKEN" -o none
  az containerapp update -g "$RG" -n "$APP" --set-env-vars "MARKET_API_TOKEN=secretref:market-api-token" -o none
fi
FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)
echo "https://$FQDN"
