#!/usr/bin/env bash
#
# Deploy the writing pipeline to Google Cloud Run with the ADK dev UI.
# See DEPLOY.md for the full runbook (API key, cost controls, teardown).
#
# Idempotent: one-time setup (APIs, secrets, Cloud SQL) is guarded and no-ops on
# reruns; the deploy itself is repeatable. Nothing secret is printed or committed.
set -euo pipefail

# Read a variable from the gitignored .env, falling back to a default.
#   read_env VAR_NAME [default]
# (Matches uncommented `NAME=value` lines and strips surrounding quotes.)
read_env() {
  local v
  v="$(grep -E "^$1=" .env 2>/dev/null | head -1 | cut -d= -f2- | tr -d '"'\''' )"
  printf '%s' "${v:-${2-}}"
}

[ -f .env ] || { echo ".env not found — copy .env.example to .env and fill it in (see DEPLOY.md)." >&2; exit 1; }

# ---- Config from .env (see .env.example) ----
# Deployment / infra settings:
PROJECT_ID="$(read_env PROJECT_ID multi-agent-writing-adk)"
REGION="$(read_env REGION us-central1)"
SERVICE_NAME="$(read_env SERVICE_NAME writing-pipeline)"
MAX_INSTANCES="$(read_env MAX_INSTANCES 2)"
PERSIST_SESSIONS="$(read_env PERSIST_SESSIONS true)"   # "true" = persistent Postgres sessions; "false" = in-memory
# Model settings (also read by the app at runtime):
MODEL_PROVIDER="$(read_env MODEL_PROVIDER gemini)"     # "gemini" (Google AI Studio key) | "claude" (Anthropic key)
GEMINI_MODEL="$(read_env GEMINI_MODEL gemini-2.5-flash)"
CLAUDE_MODEL="$(read_env CLAUDE_MODEL anthropic/claude-sonnet-4-6)"
LOOP_MAX_ITERATIONS="$(read_env LOOP_MAX_ITERATIONS 3)"

# ---- Internal constants (implementation detail; not user-facing config) ----
AGENT_PATH="./writing_pipeline"
GOOGLE_KEY_SECRET="google-api-key"       # Secret Manager name (not the key itself)
ANTHROPIC_KEY_SECRET="anthropic-api-key" # Secret Manager name (not the key itself)
DB_URL_SECRET="session-db-url"
SQL_INSTANCE="adk-sessions"
SQL_DB="adksessions"
SQL_USER="adk"

gcloud config set project "$PROJECT_ID"

# ---- 1. Enable required APIs ----
APIS="run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com"
[ "$PERSIST_SESSIONS" = "true" ] && APIS="$APIS sqladmin.googleapis.com"
gcloud services enable $APIS

PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"

# Create a Secret Manager secret from a var in the gitignored .env (never pasted /
# committed) if it doesn't exist yet, and let the runtime service account read it.
ensure_secret_from_env() {
  local secret_name="$1" env_var="$2" val
  if ! gcloud secrets describe "$secret_name" >/dev/null 2>&1; then
    val="$(grep -E "^${env_var}=" .env | head -1 | cut -d= -f2- | tr -d '"'\''' )"
    [ -n "$val" ] || { echo "$env_var not found in .env — see DEPLOY.md §1" >&2; exit 1; }
    printf "%s" "$val" | gcloud secrets create "$secret_name" --data-file=-
  fi
  gcloud secrets add-iam-policy-binding "$secret_name" \
    --member="serviceAccount:${RUNTIME_SA}" --role="roles/secretmanager.secretAccessor" >/dev/null
}

# ---- 2. Model provider: key secret + env vars ----
if [ "$MODEL_PROVIDER" = "claude" ]; then
  ensure_secret_from_env "$ANTHROPIC_KEY_SECRET" "ANTHROPIC_API_KEY"
  MODEL_ENV="MODEL_PROVIDER=claude,CLAUDE_MODEL=${CLAUDE_MODEL},LOOP_MAX_ITERATIONS=${LOOP_MAX_ITERATIONS}"
  SECRETS="ANTHROPIC_API_KEY=${ANTHROPIC_KEY_SECRET}:latest"
else
  ensure_secret_from_env "$GOOGLE_KEY_SECRET" "GOOGLE_API_KEY"
  # GOOGLE_GENAI_USE_ENTERPRISE=0 is required: adk deploy bakes ENTERPRISE=1 into the
  # image, and google-genai lets ENTERPRISE override GOOGLE_GENAI_USE_VERTEXAI — so
  # without this the container would route to Vertex (aiplatform) instead of AI Studio.
  MODEL_ENV="MODEL_PROVIDER=gemini,GOOGLE_GENAI_USE_VERTEXAI=FALSE,GOOGLE_GENAI_USE_ENTERPRISE=0,GEMINI_MODEL=${GEMINI_MODEL},LOOP_MAX_ITERATIONS=${LOOP_MAX_ITERATIONS}"
  SECRETS="GOOGLE_API_KEY=${GOOGLE_KEY_SECRET}:latest"
fi

# gcloud run flags (passed to gcloud run deploy after the `--` separator) and ADK flags.
RUN_FLAGS=(
  --allow-unauthenticated
  --min-instances=0 --max-instances="$MAX_INSTANCES"
  --set-env-vars="$MODEL_ENV"
)
ADK_FLAGS=( --with_ui )

# ---- 3. Persistence: Cloud SQL Postgres + session URI (only when enabled) ----
if [ "$PERSIST_SESSIONS" = "true" ]; then
  gcloud sql instances describe "$SQL_INSTANCE" >/dev/null 2>&1 \
    || gcloud sql instances create "$SQL_INSTANCE" \
         --database-version=POSTGRES_15 --tier=db-f1-micro --region="$REGION"
  gcloud sql databases describe "$SQL_DB" --instance="$SQL_INSTANCE" >/dev/null 2>&1 \
    || gcloud sql databases create "$SQL_DB" --instance="$SQL_INSTANCE"

  # DB user + full connection URL, created once and stored in Secret Manager.
  # Hex password is URL-safe (no chars needing escaping in the URI).
  if ! gcloud secrets describe "$DB_URL_SECRET" >/dev/null 2>&1; then
    DB_PASS="$(openssl rand -hex 24)"   # 24 random bytes as hex (URL-safe)
    gcloud sql users create "$SQL_USER" --instance="$SQL_INSTANCE" --password="$DB_PASS"
    CONN="$(gcloud sql instances describe "$SQL_INSTANCE" --format='value(connectionName)')"
    DB_URL="postgresql+asyncpg://${SQL_USER}:${DB_PASS}@/${SQL_DB}?host=/cloudsql/${CONN}"
    printf "%s" "$DB_URL" | gcloud secrets create "$DB_URL_SECRET" --data-file=-
  fi
  CONN="$(gcloud sql instances describe "$SQL_INSTANCE" --format='value(connectionName)')"
  gcloud secrets add-iam-policy-binding "$DB_URL_SECRET" \
    --member="serviceAccount:${RUNTIME_SA}" --role="roles/secretmanager.secretAccessor" >/dev/null
  gcloud projects add-iam-policy-binding "$PROJECT_ID" \
    --member="serviceAccount:${RUNTIME_SA}" --role="roles/cloudsql.client" >/dev/null

  RUN_FLAGS+=( --add-cloudsql-instances="$CONN" )
  SECRETS="${SECRETS},SESSION_DB_URL=${DB_URL_SECRET}:latest"
  # ADK bakes --session_service_uri into the container's (shell-form) CMD. We bake a
  # reference to $SESSION_DB_URL rather than the literal URL, so the password stays in
  # Secret Manager (mounted as an env var above) and out of the image. The double quotes
  # are intentional: they survive into the CMD so the URL expands safely at runtime.
  ADK_FLAGS+=( --session_service_uri='"$SESSION_DB_URL"' )
else
  # In-memory sessions: detach any Cloud SQL that a previous (persistent) revision
  # attached, so switching PERSIST_SESSIONS true->false leaves a clean revision.
  # (Does NOT delete the Cloud SQL instance itself — pause/delete it per DEPLOY.md §4.)
  RUN_FLAGS+=( --clear-cloudsql-instances )
fi

RUN_FLAGS+=( --set-secrets="$SECRETS" )

# ---- 4. Build + deploy in one shot (gcloud flags after `--`) ----
uv run adk deploy cloud_run \
  --project="$PROJECT_ID" --region="$REGION" \
  --service_name="$SERVICE_NAME" \
  "${ADK_FLAGS[@]}" \
  "$AGENT_PATH" \
  -- "${RUN_FLAGS[@]}"

echo
echo "Deployed ($MODEL_PROVIDER). Service URL:"
gcloud run services describe "$SERVICE_NAME" --region="$REGION" --format='value(status.url)'
