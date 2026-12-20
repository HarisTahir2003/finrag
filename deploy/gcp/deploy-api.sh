#!/usr/bin/env bash
# Deploy an API image to Cloud Run with the service's whole configuration.
#
#   deploy/gcp/deploy-api.sh IMAGE [extra gcloud run deploy flags]
#
# The one place the service is configured: .github/workflows/deploy.yml runs
# it, and so does a deploy by hand. --set-env-vars replaces every variable, so
# what is written here is exactly what runs. deploy/gcp.md explains each value
# and lists the resources this assumes.
set -euo pipefail

IMAGE=${1:?usage: deploy-api.sh IMAGE [gcloud flags]}
shift
PROJECT=gen-lang-client-0537639193
REGION=us-central1
# The web UI's origin: the only browser origin the API answers.
WEB_ORIGIN=${WEB_ORIGIN:-https://finrag-74n.pages.dev}

env_vars=(
  FINRAG_LLM_BACKEND=vertex
  GOOGLE_CLOUD_PROJECT=$PROJECT
  # Gemini answers only at the global endpoint on this project.
  GOOGLE_CLOUD_LOCATION=global
  # Measured: 15 of 15 right with thinking off, and thinking tokens bill as output.
  FINRAG_THINKING_BUDGET=0
  FINRAG_LLM_FALLBACKS=groq
  FINRAG_DEMO_CAP_USD=10
  # The last day unexpired promotional credit still covers the caps.
  FINRAG_VERTEX_UNTIL=2027-10-27
  FINRAG_CORS_ORIGINS=$WEB_ORIGIN
  # Cloud Run's front end appends the caller's address to X-Forwarded-For.
  FINRAG_TRUSTED_PROXY_HOPS=1
  # A visitor waits on every retry; two is enough to ride out a blip.
  FINRAG_MAX_RETRIES=2
  # One instance reranks about 22 searches a minute, so the default of 30 never
  # bit: one visitor could hold the whole service. Ten leaves room for others.
  FINRAG_SEARCHES_PER_MINUTE=10
)

# Request-based billing (CPU only while a request runs) and at most one
# instance, scaling to zero: the shape the always-free allowance covers.
gcloud run deploy finrag-api \
  --project "$PROJECT" --region "$REGION" --image "$IMAGE" \
  --service-account "finrag-run@$PROJECT.iam.gserviceaccount.com" \
  --cpu 1 --memory 2Gi --cpu-throttling --cpu-boost \
  --min-instances 0 --max-instances 1 --concurrency 8 --timeout 300 \
  --set-env-vars "^|^$(IFS='|'; echo "${env_vars[*]}")" \
  --set-secrets "GROQ_API_KEY=finrag-groq-api-key:latest,TURNSTILE_SECRET_KEY=finrag-turnstile-secret:latest" \
  --quiet "$@"

# A rollback (update-traffic --to-revisions) or a --no-traffic deploy pins
# traffic to one revision, and every later deploy then serves nothing while the
# smoke test passes against the old one. A deploy here means "serve this image".
case " $* " in
  *" --no-traffic "*) ;;
  *) gcloud run services update-traffic finrag-api \
       --project "$PROJECT" --region "$REGION" --to-latest --quiet ;;
esac
