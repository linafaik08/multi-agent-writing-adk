# Deploying to Cloud Run

## Objective

This guide deploys the multi-agent writing pipeline as a hosted service on **Google Cloud
Run**, served with the **ADK dev web UI**.

The result is a public HTTPS URL where
you, or anyone you share it with, can run the writer ↔ critic pipeline interactively.

The work is done by a single, idempotent script, `deploy.sh`: it reads your configuration
from `.env`, provisions the required Google Cloud resources, builds a container image, and
deploys it — and it is safe to re-run. 

All you need is a Google Cloud project with billing
enabled and a Bash shell (macOS, Linux, or Windows via WSL / Git Bash). 

Cost stays low because Cloud Run scales to zero and is ≈ $0 when idle; the only standing charge is the *optional* Postgres session store (~$8–10/month), which you enable only for testing (see
[Cost management](#cost-management)).

## 1. Configure model credentials

First create your local configuration file (gitignored — every command below reads from
it):

```bash
cp .env.example .env
```

The pipeline is model-agnostic. Choose a provider with `MODEL_PROVIDER` in `.env`
(`"gemini"` — the default — or `"claude"`) and add that provider's key to `.env`.
`deploy.sh` reads the key for the selected provider and stores it in Secret Manager.

- **Gemini (default)** — a free Google AI Studio key; needs no GCP project, gcloud, or
  billing of its own:
  1. Open <https://aistudio.google.com/apikey> and sign in with your Google account.
  2. Click **Create API key** (pick any project, or let it create one).
  3. Copy the key and set it in `.env`: `GOOGLE_API_KEY=...your-key...`
- **Claude (swap)** — an Anthropic key; only when `MODEL_PROVIDER="claude"`:
  1. Create a key at <https://console.anthropic.com/>.
  2. Set it in `.env`: `ANTHROPIC_API_KEY=...your-key...`

Set only the key for the provider you will deploy. If a key ever leaks, revoke it on the
same page and repeat.

## 2. Deployment

> **Shell requirement** — `deploy.sh` is a Bash script, so run it (and the commands
> below) in a Bash shell: a terminal on **macOS** or **Linux**, or on **Windows** via
> **WSL** or **Git Bash**. All of those already include `openssl`, which the script uses
> to generate the database password.

**Services this will activate.** Before deploying, `deploy.sh` enables the APIs it needs
(idempotent — any already active are left untouched). The first deploy will turn on, in
your project:

- **Cloud Run** (`run.googleapis.com`) — hosts the container as a web service.
- **Cloud Build** (`cloudbuild.googleapis.com`) — builds the container image from source.
- **Artifact Registry** (`artifactregistry.googleapis.com`) — stores the built image.
- **Secret Manager** (`secretmanager.googleapis.com`) — holds the API key (and, with
  persistence, the database connection URL).
- **Cloud SQL Admin** (`sqladmin.googleapis.com`) — **only when `PERSIST_SESSIONS=true`**;
  manages the Postgres instance that stores sessions.

The Cloud Billing API (`cloudbilling.googleapis.com`) is used by the billing check in
Step 3 and is on by default.

### Step 1 — Install the Google Cloud SDK

```bash
# macOS (Homebrew)
brew install --cask google-cloud-sdk

# Linux / WSL / macOS without Homebrew — official interactive installer
curl https://sdk.cloud.google.com | bash
exec -l $SHELL          # reload your shell so `gcloud` is on PATH
```

On **Debian/Ubuntu** you can use the apt package (<https://cloud.google.com/sdk/docs/install#deb>);
on **Windows**, use the installer (<https://cloud.google.com/sdk/docs/install#windows>).
Verify with `gcloud --version`.

### Step 2 — Authenticate and select the project

The commands read your project from `PROJECT_ID` in `.env` (default
`multi-agent-writing-adk`), so they stay correct if you change it:

```bash
PROJECT_ID=$(grep -E '^PROJECT_ID=' .env | cut -d= -f2- | tr -d '"'\''')
gcloud auth login                       # opens a browser
gcloud config set project "$PROJECT_ID"
```

### Step 3 — Verify billing is enabled

Deployment fails on a project without billing:

```bash
gcloud beta billing projects describe "$PROJECT_ID" --format='value(billingEnabled)'
# expect: True — if False, link a billing account here:
echo "https://console.cloud.google.com/billing/linkedaccount?project=$PROJECT_ID"
```

### Step 4 — Validate local configuration

- **`openssl` is available** (used to generate the DB password):

  ```bash
  openssl version
  ```

- **Your API key is set** — check the variable for your chosen provider:

  ```bash
  # Gemini (default):
  grep -q '^GOOGLE_API_KEY=.' .env && echo "key present" || echo "add GOOGLE_API_KEY to .env"
  # Claude (MODEL_PROVIDER=claude):
  grep -q '^ANTHROPIC_API_KEY=.' .env && echo "key present" || echo "add ANTHROPIC_API_KEY to .env"
  ```

- **The deployment settings are what you want** — `deploy.sh` reads these from the
  `DEPLOYMENT` section of `.env`. The defaults work as-is; each means:
  - **`PROJECT_ID`** — the Google Cloud project to deploy into.
  - **`REGION`** — the Cloud Run region (e.g. `us-central1`, `europe-west1`). Also
    determines where the Cloud SQL instance lives when persistence is on.
  - **`SERVICE_NAME`** — the Cloud Run service name (and the last segment of its URL).
  - **`MAX_INSTANCES`** — the ceiling on concurrent container instances. A cost cap: a
    traffic burst cannot scale past this. Lower to `1` for the tightest cap.
  - **`PERSIST_SESSIONS`** — `true` stores conversations in Cloud SQL (Postgres) so they
    survive restarts; `false` keeps them in memory. See §4.
  - **`MODEL_PROVIDER`** (in the PROJECT section) — selects which key and model the
    service uses.

### Step 5 — Run the deployment

```bash
chmod +x deploy.sh
./deploy.sh
```

The first run provisions secrets (and, if persistence is on, Cloud SQL), builds the
image, and deploys; re-runs just rebuild and redeploy. On success the script prints the
public **service URL** — open it and the ADK UI lists the `writing_pipeline` agent.

## 3. Verify the deployment

The quickest confirmation is the URL the script printed. Beyond that, each resource has a
console page. Generate the exact links for your project:

```bash
PROJECT_ID=$(grep -E '^PROJECT_ID=' .env | cut -d= -f2- | tr -d '"'\''')
REGION=$(grep -E '^REGION=' .env | cut -d= -f2- | tr -d '"'\''')
SERVICE_NAME=$(grep -E '^SERVICE_NAME=' .env | cut -d= -f2- | tr -d '"'\''')

cat <<EOF
Cloud Run service : https://console.cloud.google.com/run/detail/$REGION/$SERVICE_NAME/metrics?project=$PROJECT_ID
Cloud Build       : https://console.cloud.google.com/cloud-build/builds?project=$PROJECT_ID
Artifact Registry : https://console.cloud.google.com/artifacts?project=$PROJECT_ID
Secret Manager    : https://console.cloud.google.com/security/secret-manager?project=$PROJECT_ID
Cloud SQL         : https://console.cloud.google.com/sql/instances?project=$PROJECT_ID
All enabled APIs  : https://console.cloud.google.com/apis/dashboard?project=$PROJECT_ID
EOF
```

What to look for on each page:

- **Cloud Run service** — the running service, its public URL, revisions, and traffic. The
  `writing_pipeline` service should show a green "receiving traffic" status.
- **Cloud Run logs** — request and container logs; the place to debug a failed request.
- **Cloud Build** — the image build history; a green build corresponds to your deploy.
- **Artifact Registry** — the built container image that Cloud Run runs.
- **Secret Manager** — the `google-api-key` (or `anthropic-api-key`) secret, plus
  `session-db-url` when persistence is on. Values are hidden; only names/versions show.
- **Cloud SQL** — the `adk-sessions` Postgres instance — **present only when
  `PERSIST_SESSIONS=true`**.
- **Enabled APIs** — the full list of services active in the project.

Prefer the terminal? These mirror the same state:

```bash
gcloud run services describe "$SERVICE_NAME" --region="$REGION" --format='value(status.url)'
gcloud run services logs read "$SERVICE_NAME" --region="$REGION" --limit=50
gcloud secrets list
gcloud sql instances list          # only if persistence was enabled
```

## 4. Session persistence

A *session* is a running conversation's state (draft, critique, which iteration you're
on). It is controlled by `PERSIST_SESSIONS` in `.env`:

- **`true`** — sessions are stored in **Cloud SQL (Postgres)** and survive container
  restarts and scaling. Use this to try persistence.
- **`false`** — **in-memory** sessions; reset whenever the container restarts or scales.
  This is where you leave the real deployment.

**To switch from persistent back to in-memory** once you're done testing:

1. Set `PERSIST_SESSIONS="false"` in `.env` and re-run `./deploy.sh`. This redeploys a
   **new revision of the same service** (same name, same URL) that replaces the live one
   — it drops the `SESSION_DB_URL` secret and detaches Cloud SQL, so sessions become
   in-memory. It is not a second service; earlier revisions stay in history for rollback.
2. **Stop the Cloud SQL cost.** The redeploy detaches the database from the service but
   does **not** delete the instance — it keeps running and billing (~$8–10/month) until
   you pause or remove it:

   ```bash
   gcloud sql instances patch adk-sessions --activation-policy=NEVER   # pause, keeps data
   # or remove it entirely:
   gcloud sql instances delete adk-sessions
   ```

- **How the DB password is handled** — it is generated once, stored in Secret Manager
  (`session-db-url`), mounted into the container as an env var, and referenced by the
  session URI at runtime. It never lands in the container image or in git.
- **Fallback** — if the runtime-expanded session URI ever fails to connect, edit
  `deploy.sh` to pass the literal value (`--session_service_uri="$DB_URL"`). Simpler, but
  the password then lives in the (private) image layer — fine for a throwaway test DB you
  delete afterward.

## Cost management

- **Scales to zero** — Cloud Run bills only while handling a request. `--min-instances=0`
  means the service costs ≈ $0 when idle.
- **Bounded scale-up** — `--max-instances` (default `2`) caps concurrent containers so a
  traffic burst cannot fan out into unbounded cost. Lower to `1` for the tightest cap.
- **The one standing cost** — Cloud SQL (only when `PERSIST_SESSIONS=true`) is always-on,
  roughly **$8–10/month** for `db-f1-micro` even when idle. Pause or delete it (§4) once
  you're done testing.
- **The real variable cost is model tokens** — and a public URL means anyone with the
  link can trigger runs. Set a billing budget alert as a backstop (below).

### Configure a billing budget alert

A budget **alerts** you by email as spend crosses thresholds. Note it does **not** cap or
stop spending — it is an early warning, not a hard limit. To actually halt spend, tear the
service down ([Teardown](#teardown-and-cleanup)) or make it private
([Access control](#access-control)).

**Console (recommended):**

1. Open <https://console.cloud.google.com/billing> and select your billing account.
2. In the left menu, click **Budgets & alerts**.
3. Click **Create budget**.
4. **Scope** — name it (e.g. `writing-pipeline cap`), set **Projects** to your project,
   leave **Services** as *All* (or narrow to Cloud Run / Cloud SQL). Click **Next**.
5. **Amount** — choose **Specified amount** and enter a monthly cap, e.g. **5** USD.
   Click **Next**.
6. **Actions** — keep the default alert thresholds at **50%, 90%, 100%** of actual spend.
7. Leave **Email alerts to billing admins and users** checked, then click **Finish**.

**CLI (optional)** — needs the Billing Budgets API and the *Billing Account
Administrator* role:

```bash
gcloud services enable billingbudgets.googleapis.com
gcloud billing accounts list          # copy your ACCOUNT_ID (format XXXXXX-XXXXXX-XXXXXX)

gcloud billing budgets create \
  --billing-account=ACCOUNT_ID \
  --display-name="writing-pipeline cap" \
  --filter-projects="projects/$PROJECT_ID" \
  --budget-amount=5USD \
  --threshold-rule=percent=0.5 \
  --threshold-rule=percent=0.9 \
  --threshold-rule=percent=1.0
```

## Access control

The service is deployed **public** (`--allow-unauthenticated`) — anyone with the URL can
use it. To make it private:

```bash
gcloud run services remove-iam-policy-binding writing-pipeline --region=us-central1 \
  --member=allUsers --role=roles/run.invoker
gcloud run services add-iam-policy-binding writing-pipeline --region=us-central1 \
  --member=user:YOU@example.com --role=roles/run.invoker
```

## Teardown and cleanup

```bash
gcloud run services delete writing-pipeline --region=us-central1
gcloud sql instances delete adk-sessions      # only if it was created
```

## Operational notes

- **Metrics plugin** — the deployed entry point is `root_agent` (the coordinator). The
  `MetricsPlugin` (token/cost metrics) is attached to the `App` object in `agent.py`,
  which is not the discovered entry point, so the pipeline runs fully but per-run metrics
  are not collected in the hosted UI.
- **Config flow** — configuration reaches the container purely through the env vars set at
  deploy time; the local `.env` is gitignored and never shipped in the image.
