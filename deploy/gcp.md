# The public demo: Cloud Run and Cloudflare Pages

The demo is two pieces. The API (`finrag serve`) runs on Google Cloud Run; the
web UI (`web/`) is a static site on Cloudflare Pages that calls it from the
browser. Both stay inside free allowances. The only thing that spends money is
Vertex Gemini, on promotional credit, under the caps below.

```
browser ── Cloudflare Pages (web/, static) ──HTTPS──► Cloud Run: finrag-api
           Turnstile widget                           ├─ index baked into the image
                                                      ├─ Vertex gemini-2.5-flash ──cap──► Groq
                                                      └─ spend ledger: Firestore
budget ($15, cost before credits) ──Pub/Sub──► finrag-killswitch ──► disables Vertex
```

## Deploying

Deploys never happen on a push to main. Either push a tag:

```bash
git tag v0.5.0 && git push origin v0.5.0
```

or run **Deploy** by hand from the repository's Actions tab. The workflow
(`.github/workflows/deploy.yml`) runs the tests, builds the image, pushes it to
Artifact Registry, deploys it with `deploy/gcp/deploy-api.sh`, smoke-tests
`/ready` and `/search`, then builds `web/` against the API's URL and uploads it
to Pages.

`deploy/gcp/deploy-api.sh` holds the whole service configuration; change it
there, not in the console, or the next deploy will undo the console change.

Roll back by sending traffic to an earlier revision (the registry keeps the two
newest images):

```bash
gcloud run services update-traffic finrag-api --region us-central1 \
  --project gen-lang-client-0537639193 --to-revisions REVISION=100
```

The rollback holds until the next deploy, which sends all traffic back to the
newest revision (`deploy-api.sh` ends with `update-traffic --to-latest`).

## What exists, and why

All in project `gen-lang-client-0537639193`, region `us-central1` unless noted.

| Resource | What it is for |
|---|---|
| Cloud Run `finrag-api` | The API. 1 vCPU, 2 GiB, at most one instance, scales to zero, CPU billed only during requests: the always-free shape. Public. |
| Service account `finrag-run` | What the API runs as: `aiplatform.user` (Gemini), `datastore.user` (the ledger), and read access to its two secrets only. |
| Secrets `finrag-groq-api-key`, `finrag-turnstile-secret` | The fallback model's key and the Turnstile secret, read at instance start. |
| Artifact Registry `finrag` | API images. A cleanup policy keeps the two newest, so a deploy that pushes and then fails never leaves the serving image deletable. One image is about 1 GB compressed (torch alone is 860 MB unpacked) against 0.5 GB free: roughly $0.05–0.15 a month, paid from credit. |
| Firestore `(default)` | The spend ledger, `finrag_spend`: one document per scope (`demo`, `evals`). |
| Workload identity pool `github`, provider `finrag` (global) | Lets GitHub Actions act as `finrag-deployer` without a key, but only for this repository's `v*` tags and `main`. |
| Service account `finrag-deployer` | Pushes images (`artifactregistry.writer` on `finrag`) and deploys revisions (`run.developer`, and `serviceAccountUser` on `finrag-run`). It cannot change who may call the service. |
| Budget (billing account) | $15 counted *before* credits, so credit use is visible; emails at 25/50/75/100%, and every update published to Pub/Sub `finrag-budget`. |
| Cloud Run `finrag-killswitch` + subscription `finrag-budget-killswitch` | When the budget's cost reaches its amount, disables `aiplatform.googleapis.com`. Private; deployed `--no-build` from `deploy/gcp/killswitch/`, so no image is stored. Runs as `finrag-killswitch` (`serviceUsageAdmin`). |

Cloudflare (free plan): the Pages project `finrag`, served at
https://finrag-74n.pages.dev (Cloudflare adds the suffix when `finrag.pages.dev`
is taken; the API's CORS allowlist in `deploy-api.sh` must name this exact
origin), and a Turnstile widget for that hostname. GitHub holds `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`
as repository secrets for the upload.

## What stops spending

1. **The ledger.** Every Vertex call is priced from its token counts and added
   to Firestore. The demo stops using Vertex $0.05 short of `FINRAG_DEMO_CAP_USD`
   ($10) and answers on Groq's free tier; evaluations abort at $5.
2. **The expiry date.** After `FINRAG_VERTEX_UNTIL` (2027-10-27), when the
   promotional credit could no longer cover the caps, Vertex is not used.
3. **Visitor limits.** Turnstile on every question, 20 questions per visitor
   per hour, and 300 a day across everyone. The counters live in the instance, so they restart
   when it scales to zero; the ledger is the limit that cannot be reset.
4. **The budget and the kill switch.** Billing data arrives hours late, so this
   is the backstop for a ledger that is wrong, not the first line.
5. **The shape of the service.** One instance at most, scaled to zero, CPU
   billed only while a request runs.

Re-enable Vertex after the kill switch has fired, once the reason is understood:

```bash
gcloud services enable aiplatform.googleapis.com --project gen-lang-client-0537639193
```

## How it was set up

For the record, and to rebuild it. Run as a project owner.

```bash
P=gen-lang-client-0537639193; N=919993758498; R=us-central1
RUN=finrag-run@$P.iam.gserviceaccount.com
DEP=finrag-deployer@$P.iam.gserviceaccount.com
KS=finrag-killswitch@$P.iam.gserviceaccount.com

gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com iamcredentials.googleapis.com \
  sts.googleapis.com pubsub.googleapis.com serviceusage.googleapis.com \
  cloudresourcemanager.googleapis.com --project $P

# The API's identity
gcloud iam service-accounts create finrag-run --project $P
for role in roles/aiplatform.user roles/datastore.user; do
  gcloud projects add-iam-policy-binding $P --member serviceAccount:$RUN --role $role --condition None
done

# Images: keep the two newest
gcloud artifacts repositories create finrag --project $P --location $R --repository-format docker
gcloud artifacts repositories set-cleanup-policies finrag --project $P --location $R \
  --policy deploy/gcp/cleanup-policy.json --no-dry-run

# Secrets, piped so they are never printed or stored in shell history
gcloud secrets create finrag-groq-api-key --project $P --replication-policy automatic
python -c "from dotenv import dotenv_values; print(dotenv_values('.env')['GROQ_API_KEY'], end='')" \
  | gcloud secrets versions add finrag-groq-api-key --project $P --data-file=-
gcloud secrets create finrag-turnstile-secret --project $P --replication-policy automatic
# (version added from the Turnstile widget's secret)
for s in finrag-groq-api-key finrag-turnstile-secret; do
  gcloud secrets add-iam-policy-binding $s --project $P --member serviceAccount:$RUN \
    --role roles/secretmanager.secretAccessor
done

# GitHub Actions, keyless
gcloud iam workload-identity-pools create github --project $P --location global
gcloud iam workload-identity-pools providers create-oidc finrag --project $P --location global \
  --workload-identity-pool github --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition "assertion.repository == 'HarisTahir2003/finrag' && (assertion.ref.startsWith('refs/tags/v') || assertion.ref == 'refs/heads/main')"
gcloud iam service-accounts create finrag-deployer --project $P
gcloud projects add-iam-policy-binding $P --member serviceAccount:$DEP --role roles/run.developer --condition None
gcloud artifacts repositories add-iam-policy-binding finrag --project $P --location $R \
  --member serviceAccount:$DEP --role roles/artifactregistry.writer
gcloud iam service-accounts add-iam-policy-binding $RUN --project $P \
  --member serviceAccount:$DEP --role roles/iam.serviceAccountUser
gcloud iam service-accounts add-iam-policy-binding $DEP --project $P --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$N/locations/global/workloadIdentityPools/github/attribute.repository/HarisTahir2003/finrag"

# The service, created public once from a placeholder; deploys only swap the image
gcloud run deploy finrag-api --project $P --region $R --service-account $RUN \
  --image us-docker.pkg.dev/cloudrun/container/hello --allow-unauthenticated

# The kill switch
gcloud iam service-accounts create finrag-killswitch --project $P
gcloud projects add-iam-policy-binding $P --member serviceAccount:$KS \
  --role roles/serviceusage.serviceUsageAdmin --condition None
gcloud beta run deploy finrag-killswitch --project $P --region $R \
  --source deploy/gcp/killswitch --no-build --base-image python313 --command python --args main.py \
  --service-account $KS --no-allow-unauthenticated --max-instances 1 --memory 256Mi --concurrency 1
gcloud run services add-iam-policy-binding finrag-killswitch --project $P --region $R \
  --member serviceAccount:$KS --role roles/run.invoker
gcloud pubsub topics create finrag-budget --project $P
gcloud pubsub topics add-iam-policy-binding finrag-budget --project $P \
  --member serviceAccount:billing-budget-alert@system.gserviceaccount.com --role roles/pubsub.publisher
gcloud pubsub subscriptions create finrag-budget-killswitch --project $P --topic finrag-budget \
  --push-endpoint https://finrag-killswitch-$N.$R.run.app/ --push-auth-service-account $KS \
  --ack-deadline 60 --message-retention-duration 1d --min-retry-delay 30s --max-retry-delay 600s
gcloud billing budgets update BUDGET_ID --billing-account BILLING_ACCOUNT --billing-project $P \
  --notifications-rule-pubsub-topic projects/$P/topics/finrag-budget
```

Cloudflare, with an API token holding *Cloudflare Pages: Edit* and
*Turnstile: Edit*:

```bash
npx wrangler@4 pages project create finrag --production-branch main
# note the subdomain it prints: the widget and WEB_ORIGIN need it
curl -X POST "https://api.cloudflare.com/client/v4/accounts/$CLOUDFLARE_ACCOUNT_ID/challenges/widgets" \
  -H "Authorization: Bearer $CLOUDFLARE_API_TOKEN" -H "Content-Type: application/json" \
  -d '{"name": "finrag", "domains": ["finrag-74n.pages.dev"], "mode": "managed"}'
# the response's secret goes into finrag-turnstile-secret, its sitekey into deploy.yml
```
