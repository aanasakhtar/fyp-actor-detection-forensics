#!/usr/bin/env bash
# Build the CPU image with Cloud Build and deploy it to Google Cloud Run.
#
# Needs: the gcloud CLI signed in (gcloud auth login), a project with billing enabled, and
# weights/p3_temporal_pe.pt in the repository (optional; without it P3 shows as unavailable).
#
#   GCP_PROJECT=my-project ./deploy/cloud-cpu/deploy_cloud_run.sh
#
# Optional: GCP_REGION (default us-central1, inside the Cloud Run and Cloud Storage free tiers),
# SERVICE (default likeness-prototype), BUCKET (default <project>-likeness-data),
# FYP_CORS_ORIGINS (e.g. https://aanasakhtar.github.io so the GitHub Pages copy can connect).
#
# Secrets, kept in Secret Manager and never written to the repository or the image:
#   * the visitors' access password: FYP_ACCESS_PASSWORD, or asked for on the first run;
#   * the GPU worker token: generated on the first run; print it with
#       gcloud secrets versions access latest --secret <SERVICE>-worker-token
#
# Data: uploads, reference photos and evidence go to the Cloud Storage bucket (mounted at /mnt/store),
# and the SQLite database is copied there every few seconds, so they survive the service scaling to zero.
set -euo pipefail
cd "$(dirname "$0")/../.."

: "${GCP_PROJECT:?Set GCP_PROJECT to your Google Cloud project id}"
REGION="${GCP_REGION:-us-central1}"
SERVICE="${SERVICE:-likeness-prototype}"
REPO="likeness"
IMAGE="${REGION}-docker.pkg.dev/${GCP_PROJECT}/${REPO}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"
SECRET="${SERVICE}-access-password"
WORKER_SECRET="${SERVICE}-worker-token"
BUCKET="${BUCKET:-${GCP_PROJECT}-likeness-data}"

gcloud config set project "$GCP_PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com storage.googleapis.com

gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION" \
    --description "Likeness monitoring prototype images"

# Password secret: created once, new version only when FYP_ACCESS_PASSWORD is given.
if [[ -z "${FYP_ACCESS_PASSWORD:-}" ]] && ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
  read -rsp "Access password for the public site (12+ characters): " FYP_ACCESS_PASSWORD; echo
fi
if [[ -n "${FYP_ACCESS_PASSWORD:-}" ]]; then
  [[ ${#FYP_ACCESS_PASSWORD} -ge 12 ]] || { echo "The password needs at least 12 characters." >&2; exit 1; }
  gcloud secrets describe "$SECRET" >/dev/null 2>&1 || gcloud secrets create "$SECRET" --replication-policy automatic
  printf '%s' "$FYP_ACCESS_PASSWORD" | gcloud secrets versions add "$SECRET" --data-file=-
fi
if ! gcloud secrets describe "$WORKER_SECRET" >/dev/null 2>&1; then
  gcloud secrets create "$WORKER_SECRET" --replication-policy automatic
  python3 -c "import secrets; print(secrets.token_urlsafe(32), end='')" | gcloud secrets versions add "$WORKER_SECRET" --data-file=-
fi
PROJECT_NUMBER="$(gcloud projects describe "$GCP_PROJECT" --format='value(projectNumber)')"
RUN_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
for s in "$SECRET" "$WORKER_SECRET"; do
  gcloud secrets add-iam-policy-binding "$s" --member "serviceAccount:${RUN_SA}" \
    --role roles/secretmanager.secretAccessor >/dev/null
done

# Private bucket for uploads, reference photos, evidence and the database copy.
gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://${BUCKET}" --location "$REGION" --uniform-bucket-level-access \
    --public-access-prevention
gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member "serviceAccount:${RUN_SA}" \
  --role roles/storage.objectUser >/dev/null

gcloud builds submit --config deploy/cloud-cpu/cloudbuild.yaml --substitutions "_IMAGE=${IMAGE}" .

# One instance at most: jobs, the SQLite database and uploads live inside that instance.
# No CPU throttling, so analysis keeps running between the page's status polls.
# "^@^" makes "@" the separator, so values may contain commas (FYP_CORS_ORIGINS).
ENV_VARS="^@^FYP_MAX_UPLOAD_MB=${FYP_MAX_UPLOAD_MB:-150}@FYP_RUNNER_LABEL=Cloud Run (CPU)"
ENV_VARS="${ENV_VARS}@FYP_MEDIA_DIR=/mnt/store/media@FYP_DB_BACKUP_PATH=/mnt/store/db/prototype.sqlite3"
if [[ -n "${FYP_CORS_ORIGINS:-}" ]]; then ENV_VARS="${ENV_VARS}@FYP_CORS_ORIGINS=${FYP_CORS_ORIGINS}"; fi
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
  --cpu 4 --memory 8Gi --no-cpu-throttling --cpu-boost --execution-environment gen2 \
  --min-instances 0 --max-instances 1 --concurrency 40 --timeout 3600 \
  --set-env-vars "$ENV_VARS" \
  --set-secrets "FYP_ACCESS_PASSWORD=${SECRET}:latest,FYP_WORKER_TOKEN=${WORKER_SECRET}:latest" \
  --add-volume "name=store,type=cloud-storage,bucket=${BUCKET},mount-options=uid=1000;gid=1000" \
  --add-volume-mount "volume=store,mount-path=/mnt/store" \
  --allow-unauthenticated

gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)'
