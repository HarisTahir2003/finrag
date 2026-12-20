# finrag

**Ask questions about companies' annual reports and see where every figure came from.**

finrag is an agentic retrieval-augmented generation (RAG) system over SEC 10-K filings. It downloads
annual reports straight from EDGAR, converts the filing HTML (tables included) into searchable text,
indexes it with per-company and per-year metadata, and puts a tool-calling agent in front of it that
can both look facts up and compute with them.

Ask *"What was Apple's current ratio in fiscal 2023?"* and it searches Apple's 2023 balance sheet,
pulls out current assets and current liabilities, and runs the division in a calculator. It doesn't
guess a plausible-looking number, which is what an LLM usually does when asked for arithmetic on a document.
Every figure in the answer is linked back to the passage or calculation it came from.

**Try it: [finrag-74n.pages.dev](https://finrag-74n.pages.dev)**. It covers ten companies' 10-Ks
for fiscal 2021 to 2026, and you can check each answer against its source passages.

> **Status: v0.6. Public demo live, evaluated, and gated in CI.**
> This began as a coursework notebook. The logic now lives in an installable, tested Python package
> with an HTTP API and a web interface. The fiscal-year bug that mislabelled six of the ten companies
> is fixed, evaluation runs **through the retriever** rather than around it, and a retrieval quality
> gate runs on every push with no API key and no cost.

## Results at a glance

Measured with the configuration the public demo serves: Vertex `gemini-2.5-flash` with thinking
off, hybrid BM25 + vector search, cross-encoder reranking, 20 passages per search.

| What was measured | Result | Sample |
|---|---|---|
| Agent gives the right figure | **15 of 15** (answer_accuracy 1.00) | 15 questions with a checkable figure |
| Agent searched and calculated as expected | 19 of 20 (0.95) | 20 questions end to end |
| Right passage retrieved | **30 of 30** (hit rate 1.00) | 30 real-corpus probes, 3 per company |
| Rank of the right passage | MRR **0.84**: usually first, otherwise second | same 30 probes |
| Passages from the right company and year | 100% (filter accuracy 1.00) | same 30 probes |
| Test suite | 413 tests, no network, no API key | `pytest` |

The samples are small, so read the counts rather than the decimals: one question changing its answer
moves `answer_accuracy` by 0.07. The full measurements, including what did *not* work, are in
[Evaluation](#evaluation).

## Contents

- [How a question is answered](#how-a-question-is-answered)
- [Architecture](#architecture)
- [What is in here](#what-is-in-here)
- [Quick start](#quick-start)
- [Providers and cost](#providers-and-cost)
- [Running it](#running-it): CLI, HTTP API, web interface, Docker
- [The public demo](#the-public-demo): hosting and spend controls
- [Evaluation](#evaluation)
- [Tests and CI](#tests-and-ci)
- [Known limitations](#known-limitations)
- [Project history](#project-history)

## How a question is answered

1. **Ingest (offline, once).** `finrag download` fetches each company's 10-K submissions from EDGAR.
   The fiscal year is read from the filing's own `CONFORMED PERIOD OF REPORT` header, never from the
   filing date. Getting this wrong was the original project's biggest bug.
2. **Parse and chunk.** `finrag index` extracts the 10-K document from the submission and partitions
   its HTML into titles, paragraphs and tables with `unstructured`. It then groups them under their
   headings into 12,376 chunks for the 50 filings in the shipped index.
3. **Embed and store.** Each chunk is embedded locally with `all-MiniLM-L6-v2` and stored in Chroma
   with its ticker and fiscal year. Chunk IDs come from ticker, year, position and content, so
   re-indexing is idempotent.
4. **The agent plans.** The model gets the question, earlier turns, and the list of indexed
   companies and years. It decides what to look up, with two tools: `search_10k_reports` and
   `calculator`.
5. **Hybrid search.** Each search names a company, a year and a query. BM25 keyword search and
   vector search each rank that filing's chunks. Reciprocal rank fusion merges the two rankings, and a
   cross-encoder rereads the top 20 to put the most relevant first.
6. **Calculate.** Any arithmetic (ratios, growth, margins) goes to an AST-whitelisted calculator,
   not the model's head.
7. **Answer with sources.** The final answer comes back with the passages and calculations it used.
   The web interface ticks every figure that matches one, so a reader can check it in one hover.

## Architecture

```mermaid
flowchart LR
    U[Browser] --> P["Cloudflare Pages<br/>static Next.js site<br/>+ Turnstile"]
    P -- "HTTPS / server-sent events" --> A["Cloud Run: FastAPI<br/>finrag.api"]
    A --> R["Hybrid retrieval<br/>BM25 + Chroma vectors<br/>+ cross-encoder rerank"]
    A --> G["Agent<br/>search + calculator tools"]
    G --> V["Vertex AI<br/>gemini-2.5-flash"]
    G -. "cap reached or Vertex down" .-> Q["Groq free tier<br/>gpt-oss-120b"]
    A --> F[("Firestore<br/>spend ledger")]
    B["GCP budget alert"] --> K["Kill switch<br/>disables Vertex API"]
```

The index is baked into the API's container image, so a cold start never downloads anything. The
interface is a static export with no server of its own.

## What is in here

| Path | What it is |
|---|---|
| `src/finrag/config.py` | Environment-driven settings. Every value has a working default. |
| `src/finrag/ingest/` | EDGAR download, fiscal-year resolution, 10-K extraction and parsing, idempotent indexing into Chroma. |
| `src/finrag/chunking.py` | Structure-aware (`unstructured`) or fixed-width recursive chunking. |
| `src/finrag/embeddings.py` | Local (sentence-transformers) or Google embedding backends. |
| `src/finrag/retrieval.py` | Filtered search, hybrid BM25 + vector fusion, context budgeting. |
| `src/finrag/rerank.py` | Cross-encoder reranking over the fused candidates. |
| `src/finrag/calculator.py` | AST-whitelisted arithmetic: the agent's calculator tool. |
| `src/finrag/agent.py` | The tool-calling agent, and the step-by-step stream the API sends. |
| `src/finrag/llm.py` | Chat backends (commercial, hosted open-weight, local) with per-tier rate limiting and fallback chains. |
| `src/finrag/cache.py` | SQLite LLM response cache: unchanged re-runs cost zero tokens. |
| `src/finrag/spend.py` | Prices every Vertex call and adds it to a Firestore ledger with separate caps for evals and the demo. |
| `src/finrag/api.py` | FastAPI service: `/search`, `/ask`, `/ask/stream`, `/meta`, `/health`, `/ready`. |
| `src/finrag/ratelimit.py` | Per-visitor and global question limits, and the spend check before each question. |
| `src/finrag/presentation.py` | The words people see: step summaries, limit and failure messages. |
| `src/finrag/bootstrap.py` | Unpacks the shipped index archive and checks its manifest against the code's settings. |
| `src/finrag/eval/` | Dataset validation, retrieval, RAGAS and agent evaluations, backend comparison, the CI gate. |
| `src/finrag/eval/datasets/` | Evaluation sets as YAML. |
| `src/finrag/cli.py` | `finrag download / index / status / ask / serve / eval / compare`. |
| `data/chroma_local.tar.xz` | The shipped index: 50 filings, 12,376 chunks, 45 MB compressed. |
| `web/` | The demo's interface: a static Next.js + shadcn/ui site. See [`web/README.md`](web/README.md). |
| `deploy/` | How the demo runs on Cloud Run and Cloudflare Pages, and what caps its spending. See [`deploy/gcp.md`](deploy/gcp.md). |
| `Dockerfile`, `compose*.yaml` | The API image (built from a hashed lockfile, `requirements.lock`) and local compose files. |
| `scripts/export_eval.py` | Writes the Evaluation page's data from `results/`. |
| `Part3.ipynb` | A narrative walkthrough of the pipeline, importing from the package. |
| `docs/baseline-results.md` | The original coursework numbers, kept as a baseline (see [Known limitations](#known-limitations)). |
| `tests/` | 413 tests over parsing, fiscal years, chunk identity, calculator safety, dataset validity, eval integrity, spend caps, the API and the gate. |

The original coursework had two more modules: extractive QnA over FinanceBench, and earnings-call
summarization on ECTSum. Neither is part of this repository, which is the SEC filing agent only.
Both remain in the
[original repo](https://github.com/HarisTahir2003/NLP_Applications_for_Financial_Reports), and their
results are in `docs/baseline-results.md`, because the retrieval and prompting choices here grew out of them.

## Quick start

Requires Python 3.10+ (CI tests 3.10 and 3.12). Node 20+ only for the web interface.

```bash
git clone https://github.com/HarisTahir2003/finrag.git
cd finrag

python3 -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[local,semantic,api,groq,dev]"       # swap groq for anthropic, google, vertex or ollama

cp .env.example .env        # then fill in SEC_CONTACT_EMAIL and one provider key
pytest                      # 413 tests, no key, no network
finrag ask "What was Apple's current ratio in fiscal 2023?"
```

The shipped index is unpacked on first use, so you can ask questions straight away without
downloading or indexing anything. Embeddings default to **local** sentence-transformers, so
retrieval, indexing and the test suite need **no API key and cost nothing**. Two settings matter:

- **One provider key** for the chat model: `GROQ_API_KEY` (free tier), `ANTHROPIC_API_KEY`,
  `GOOGLE_API_KEY`, or Vertex credentials. See the next section. Choose with `FINRAG_LLM_BACKEND`.
- **`SEC_CONTACT_EMAIL`**, only if you download filings. EDGAR requires a real contact address in
  every request's User-Agent and rate-limits anonymous traffic. It is not a paid key.

`FINRAG_DATA_ROOT` controls where filings and the vector store are written. It defaults to the
gitignored `./data`, so nothing is stored outside the repository unless you point it elsewhere.

## Providers and cost

The chat backend and the embedding backend are chosen independently, which matters because some
providers (Anthropic, for one) have no embedding model. Embeddings default to local, so **indexing all
fifty filings is free** whichever chat provider you use. The only billable calls are answering
questions and the LLM-scored evaluations.

| `FINRAG_LLM_BACKEND` | Default model | Key | Notes |
|---|---|---|---|
| `groq` | `openai/gpt-oss-120b` | `GROQ_API_KEY` | Free tier: 1,000 requests/day, 8,000 tokens/minute. Carries batch evaluation and is the demo's fallback. |
| `vertex` | `gemini-2.5-flash` | Application Default Credentials | Billed to Google Cloud, so **promotional credits are spent first**. The demo's primary model. |
| `google` | `gemini-2.5-flash` | `GOOGLE_API_KEY` | The same Gemini models through AI Studio. |
| `anthropic` | `claude-haiku-4-5-20251001` | `ANTHROPIC_API_KEY` | Paid per token, reliable tool calling. |
| `ollama` | `qwen3:4b` | none | Local and offline. A 4B model at 4-bit wants about 3 GB of RAM. |
| `openrouter`, `together`, `fireworks`, `deepinfra` | Llama 3.3 70B | the provider's key | Hosted open-weight models. |
| `cerebras` | `gpt-oss-120b` | `CEREBRAS_API_KEY` | No longer free: its no-card tier ended 17 August 2026. |
| `github` | `openai/gpt-4o-mini` | `GITHUB_TOKEN` | GitHub Models was retired 30 July 2026. Kept for reference. |

The hosted open-weight providers all speak the OpenAI chat-completions protocol, so they share one
client and differ only by base URL, default model and key variable. Adding another, or pointing at
a self-hosted vLLM or LM Studio server via `FINRAG_OPENAI_BASE_URL`, takes one entry in
`PROVIDER_PRESETS` rather than a new backend.

**Vertex** exists separately from `google` because the two bill differently. Vertex charges the
Cloud billing account directly, so Google Cloud promotional credits are consumed first; the AI
Studio API cannot use them at all on a prepay account. It authenticates with
`gcloud auth application-default login`. `GOOGLE_CLOUD_LOCATION` defaults to `global`, because
`us-central1` answers 404 for current Gemini models. Vertex is postpaid: credits running out does
not stop the meter. That is why every Vertex call is **priced and capped in code**:

- `finrag.spend` prices each response from its usage metadata (thinking tokens bill as output) and
  adds it to a Firestore ledger, so a laptop running evals and the deployed API add to one total.
- Before each call it refuses once the scope has spent its cap: `FINRAG_EVAL_CAP_USD` (default $5)
  for evaluations, which **stop** rather than continue on a different model, and
  `FINRAG_DEMO_CAP_USD` (default $10) for the public API, which **switches to its fallback**.
- Cache hits are free and skipped. A response without usage metadata is charged a flat cent, so a
  gap overcounts rather than vanishes. A model without a price in `finrag.spend.PRICES` is refused.

### Running the whole thing at $0

The pipeline runs end to end on free tiers: ingest, agent, both LLM-scored evaluations, and CI. The
machinery that makes that reliable rather than lucky is part of the codebase:

| Free-tier failure mode | What handles it |
|---|---|
| Per-minute rate caps (429s) | A client-side token-bucket limiter paces every call under each tier's published rate (`DEFAULT_RPM`, override with `FINRAG_RPM`). |
| Request-size ceilings (Groq's 8K tokens per *minute*, which an agent's growing scratchpad reaches fast) | Retrieved context is trimmed to a token budget (`FINRAG_MAX_CONTEXT_TOKENS=auto`), dropping the lowest-ranked whole chunks instead of failing the call. |
| Daily quotas dying mid-run | Each finished evaluation case is checkpointed to `results/<suite>-cases.jsonl`. Rerun with `--resume` and only unfinished cases spend quota. |
| Re-running while iterating | Identical LLM calls are served from a SQLite cache (`data/llm_cache-<backend>-<model>.db`), agent steps included. |
| One provider's quota too small | `FINRAG_LLM_FALLBACKS=groq,openrouter` chains providers, so the usable budget is the union of the tiers. |
| RAGAS's own concurrency | The judge runs one worker at a time with bounded retries. Its default of 16 workers guarantees a 429 on any free tier. |

Three things to know when running open-weight models:

- **Free tiers cap tokens per minute**, and 20 retrieved chunks breach most of them. Set
  `FINRAG_RETRIEVAL_K=6` or lower; k=8 costs about 3,700 context tokens against 9,700 at k=20.
- **Test tool calling first.** This agent must call a search tool and a calculator. A model that
  silently drops a tool call answers from memory and invents a figure, which is worse than refusing.
  `finrag eval agent --fixtures --dataset smoke` is the three-question check built for this.
- **Ollama truncates long prompts** past `num_ctx` without saying so, which looks like the model
  ignoring its context. `FINRAG_OLLAMA_NUM_CTX` defaults to 16384.

## Running it

### Command line

```bash
finrag download --tickers AAPL,AMZN --years 2   # fetch 10-Ks from EDGAR
finrag index                                    # parse, chunk, embed (idempotent)
finrag status                                   # configuration and index size
finrag ask "What was Apple's current ratio in fiscal 2023?"
```

Indexing is safe to re-run: unchanged filings are rewritten in place rather than duplicated. Each
index records an `index_manifest.json` (embedding model, chunking, parser version, chunk count), and
opening one whose manifest disagrees with the current settings is a loud error, not a quiet loss of quality.

### HTTP API

```bash
pip install -e ".[local,api,groq]"
finrag serve                     # http://127.0.0.1:8000, schemas at /docs
```

| Endpoint | What it does |
|---|---|
| `POST /search` `{"query", "ticker", "fiscal_year", "k"}` | Retrieval only, no LLM, free. Ranked passages, best first. |
| `POST /ask` | Answers a question with its sources, calculations, model and fallback flag. |
| `POST /ask/stream` | The same run as server-sent events: each search and calculation as it happens, then the answer. |
| `GET /meta` | What is indexed, example questions, which model will answer, credit left. |
| `GET /health`, `GET /ready` | Liveness, and readiness once the index and models are loaded. |

It is built to be left open to the internet:

- **Two models, one answer.** Questions go to the configured backend (Vertex on promotional credit)
  and move to the first `FINRAG_LLM_FALLBACKS` backend (Groq's free tier) when Vertex is within a
  question of `FINRAG_DEMO_CAP_USD`, past `FINRAG_VERTEX_UNTIL` (the credit expiry date), or failing.
  A failure mid-answer restarts the question on the fallback. Every answer names its model. An
  unreadable spend ledger counts as spent.
- **A person, within limits.** With `TURNSTILE_SECRET_KEY` set, asking needs a Cloudflare Turnstile
  token. Each visitor gets `FINRAG_QUESTIONS_PER_SESSION` questions per window and the service
  `FINRAG_QUESTIONS_PER_DAY`; a refused question counts against neither. The visitor is identified
  by the address `FINRAG_TRUSTED_PROXY_HOPS` entries from the right of `X-Forwarded-For`, never the
  leftmost, which the client writes itself.
- **Bounded inputs.** Questions are capped at 1,000 characters, history at six turns, `/search` at
  k=20 and `FINRAG_SEARCHES_PER_MINUTE` per visitor.
- **Errors for people.** A client is told what happened in a sentence; the provider's own error
  goes to the log. Browsers may call in only from `FINRAG_CORS_ORIGINS`.

### Web interface

```bash
cd web
npm ci
NEXT_PUBLIC_API_URL=http://127.0.0.1:8000 npm run dev   # http://localhost:3000, with finrag serve running
```

Four pages:

- **Ask:** streams each search and calculation as it happens, then ticks every figure in the answer
  against the passage or calculation it came from. A coverage table shows which companies and years
  are on file.
- **Search:** pick a company and year and see exactly the passages the model would be given.
- **Evaluation:** the measurements above, question by question.
- **About:** how the pipeline works and what it cannot do.

The answer is rendered as markdown with raw HTML and remote images disabled.

### Docker

```bash
docker compose up --build                                          # the API on 127.0.0.1:8000
docker compose -f compose.yaml -f compose.vertex.yaml up -d        # the same, with Vertex via your gcloud login
```

The image installs from a hashed lockfile (`requirements.lock`) and bakes the index in at build
time. Compose mounts `./data` instead, so a re-index doesn't need an image rebuild.

## The public demo

The demo runs at **$0 out of pocket**:

| Piece | Where | Cost |
|---|---|---|
| Web interface | Cloudflare Pages (static export) | free |
| Bot check | Cloudflare Turnstile | free |
| API | Google Cloud Run, us-central1: 1 vCPU, 2 GiB, max 1 instance, scales to zero | inside the always-free tier |
| Answers | Vertex `gemini-2.5-flash`, thinking off | Google Cloud promotional credit, capped at $10 |
| Fallback answers | Groq `gpt-oss-120b` | free tier |
| Spend ledger | Firestore | free tier |

Spending is stopped by five independent layers:

1. **The ledger.** The demo switches to Groq at its $10 cap; evaluations stop at their $5 cap.
2. **Credit expiry.** After `FINRAG_VERTEX_UNTIL`, questions go to Groq.
3. **App limits.** Turnstile, per-visitor and per-day question limits.
4. **The kill switch.** A Google Cloud budget alert publishes to Pub/Sub, and a small Cloud Run
   service (`deploy/gcp/killswitch/`) disables the Vertex AI API at 100% of budget. The demo then
   answers from Groq. This was drill-tested: the API was disabled within about five seconds, and the
   interface fell back with a correct answer.
5. **Cloud Run limits.** One instance at most, billed only while serving requests.

A question costs about one cent on Vertex, so the $10 cap covers roughly a thousand questions.

Deploys run from GitHub Actions on a `v*` tag only, never on a push. The workflow runs the tests,
builds and pushes the image, deploys it to Cloud Run through Workload Identity Federation (no JSON
keys), smoke-tests `/ready` and `/search`, then builds the site and deploys it to Pages. Every
command used to set this up, and how to roll back, is in [`deploy/gcp.md`](deploy/gcp.md).

After about 15 minutes with no visitors, the API scales to zero. The next visitor waits for it to
start; the interface pings it on page load and says "Waking the server…" meanwhile.

## Evaluation

Four tiers, separated by what they cost to run:

```bash
finrag eval datasets --gate               # are the cases themselves sound? free, no LLM
finrag eval retrieval --fixtures --gate   # no LLM, no key, free: the CI gate on test fixtures
finrag eval retrieval --gate              # the same on the shipped index: the second CI gate
finrag eval ragas --limit 10              # needs the key FINRAG_LLM_BACKEND wants
finrag eval agent                         # likewise
```

Every command except `--fixtures` runs on the shipped index. A flag a suite does not read is
reported rather than silently ignored, and a run that fails (nothing indexed, a case that errored,
a gate breached) exits non-zero. Every run is logged to `results/` as JSON, and to MLflow when it is
installed, with the configuration that produced it, including the *resolved* model name.

### Datasets: checking the questions before scoring the answers

Hand-written expectations rot in one particular way: they assert something the filings do not
contain, and the result is a plausible wrong score rather than an error. `finrag eval datasets`
checks every case against the corpus first. It found four defects in twenty-nine cases:

- a probe expecting the word "regionalization", which appears in no Amazon 10-K of any year;
- a reference quoting Microsoft's total debt as $47,193M where the filing supports $47,237M;
- a case demanding the calculator for a figure the filing states outright, so the agent was scored
  as failing for behaving correctly;
- a question about Meta's "Year of Efficiency", which is earnings-call language absent from the 10-K.

Two more surfaced when `answer_accuracy` needed an exact figure per case: Visa's payout ratio
(the filing supports 3,203 / 14,957 = 21.4%, not "about 23%") and Nvidia's cash ($12.7B to $26.0B,
not $12.6B to $25.9B). Each one had silently pulled down a headline metric.

Structurally, every agent question must name its company and fiscal year, because the eval sends
the question exactly as a user would. It used to append "(Company: X. Fiscal year: Y.)", which
flattered the very scores it was measuring.

### Retrieval

Scored by exact substring matching against labelled probes, so it is deterministic and free. It
reports hit rate, MRR, and `filter_accuracy`, the fraction of retrieved chunks whose ticker and
year match the query. That last one guards the fiscal-year fix directly: under the old indexing it
would read 0 for six tickers.

There are two probe sets. `retrieval.yaml` probes three small committed fixtures, so the CI gate
runs on a fresh clone; those fixtures flatter the retriever. `retrieval-corpus.yaml` has 30 probes
over the 50 real filings, three per company. Every expectation is read out of the filing, never
chosen from what the retriever already returns.

| metric | fixtures (9 probes) | 50 real filings (30 probes) |
|---|---|---|
| hit_rate | 1.000 | **1.000** |
| mrr | 0.944 | **0.840** |
| filter_accuracy | 1.000 | **1.000** |

### Hybrid search and reranking

Retrieval fuses BM25 with vector search by reciprocal rank fusion, then reorders the result with a
cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`, about 80 MB). Both are on by default;
`FINRAG_RETRIEVAL_MODE=vector` and `FINRAG_RERANK=0` restore the older paths. On the 30 probes:

| mode | rerank | hit_rate | mrr |
|---|---|---|---|
| vector | off | 0.967 | 0.695 |
| vector | on | 1.000 | 0.808 |
| hybrid | off | 1.000 | 0.720 |
| **hybrid** | **on** | **1.000** | **0.824** |

The two fix different things. Hybrid fixes *recall*: the probe that motivated it hunts the phrase
"intense competition", which vector search alone ranked 26th. Reranking fixes *ordering*: a
bi-encoder compares vectors computed before anyone knew the question, while a cross-encoder reads
the question and passage together. That is too slow for 12,376 chunks and right for the top few.

Hybrid alone hid a real trade. BM25 recovers phrase probes but demotes numeric ones: "net income
for the year" matches lexically across many chunks, so JPMorgan's net income fell from rank 9 to
18. Reranking was the remedy, and the MRR jump from 0.720 to 0.824 is it.

Those runs reranked 50 candidates of up to 512 tokens, which took about 11 seconds a search on
Cloud Run's single vCPU. The default is now 20 candidates of 256 tokens (`FINRAG_RERANK_CANDIDATES`,
`FINRAG_RERANK_MAX_TOKENS`). A live search now takes about 3 seconds, and quality is no worse:

| candidates | tokens | hit_rate | mrr |
|---|---|---|---|
| 50 | 512 | 1.000 | 0.824 |
| 20 | 512 | 1.000 | 0.822 |
| 20 | 384 | 1.000 | 0.821 |
| **20** | **256** | **1.000** | **0.840** |

Two more retrieval changes were held to the same bar, and one failed it:

| change | mrr before | mrr after | adopted |
|---|---|---|---|
| BM25 tokeniser: lowercase, punctuation stripped, numbers kept whole | 0.7412 | 0.7428 | yes |
| tables rendered as markdown rows with their year headers | 0.7428 | 0.7131 | **no** |

The table rendering keeps each figure next to its column header, which should help an answer, but
the pipes spend the embedding model's 256-token window, so fewer rows reach the vector.

### Chunking: semantic or recursive

`FINRAG_CHUNK_STRATEGY` picks between structure-aware chunking and fixed-width recursive splitting.
The claim that structure-aware is better was inherited, never measured, so both were indexed over
the 50 filings and scored:

| chunking | chunks | mrr (no rerank) | mrr (with rerank) |
|---|---|---|---|
| **semantic** | 12,376 | **0.720** | **0.824** |
| recursive | 11,477 | 0.567 | 0.793 |

Semantic chunking wins and stays the default. The more useful finding: **the reranker absorbs most
of what chunking was buying.** A 27% MRR gap without reranking narrows to 4% with it. If ingest
simplicity matters, recursive chunking plus reranking gets 96% of the quality with no `unstructured`
dependency and a much faster index.

### Choosing k

`retrieval_k` was swept across thirteen values, measuring retrieval (30 probes), answer quality
(RAGAS, 10 cases) and context cost.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/k-sweep-dark.png">
  <img alt="Retrieval quality, answer quality and context cost against retrieval_k" src="docs/k-sweep-light.png">
</picture>

| k | hit_rate | mrr | context tokens | RAGAS faithfulness |
|---|---|---|---|---|
| 3 | 0.900 | 0.811 | 1,281 | 0.722 |
| 5 | 0.933 | 0.818 | 2,225 | 0.663 |
| 8 | 0.967 | 0.822 | 3,744 | 0.811 |
| 10 | 0.967 | 0.822 | 4,686 | 0.708 |
| 15 | 1.000 | 0.824 | 7,039 | 0.650 |
| **20** | **1.000** | **0.824** | 9,725 | **0.975** |
| 25 | 1.000 | 0.824 | 12,186 | 0.948 |
| 30 | 1.000 | 0.824 | 14,866 | — |

**Retrieval saturates at k=15 and answer quality does not.** k=15 reaches the retrieval plateau
with 28% fewer tokens, and was briefly the default on exactly that reasoning. End to end it scored
faithfulness 0.650 against k=20's 0.975. Optimising the metric that saturates first would have
shipped a regression every retrieval number called free.

The faithfulness column is noisy (one case moves it by 0.10), so it cannot rank k finely. Below
k=20 everything sits inside the judge's noise; k=20 and k=25 are the two points clearly above it,
and k=20 is the cheaper. `FINRAG_RETRIEVAL_K` stays a setting because on a tight free tier the trade
reverses.

### RAGAS

RAGAS scores faithfulness, answer relevancy and context precision. `--gold-context` swaps in the
indexed chunk known to contain the figure, so the gap between the two runs isolates retrieval's
contribution. Measured 2026-12-19 on the five quantitative cases, with Vertex `gemini-2.5-flash` as
generator and judge:

| metric | retrieved (k=20) | known passage |
|---|---|---|
| faithfulness | 0.500 | 0.300 |
| answer_relevancy | 0.562 | 0.743 |
| context_precision | 0.117 | 0.650 |

*Superseded:* before reranking, the same suite scored faithfulness 0.900 retrieved and 0.560 known;
answer_relevancy 0.567 and 0.510; context_precision 0.113 and 0.650.

Read these with care:

- **The fall in faithfulness is the judge, not the pipeline.** Two of the five retrieved answers
  are refusals ("the context does not contain the answer"), the same two as in the earlier run. This
  judge scores such a refusal 0 one day and 1 another, and with five samples that alone is the
  difference between 0.5 and 0.95. Context precision barely moved, so retrieval did not get worse.
  The agent, which searches for each figure separately, gets both cases right.
- **Retrieval beating the known passage on faithfulness is a fact about the metric.** Twenty chunks
  support almost any claim somewhere; one known chunk does not contain intermediate arithmetic, so
  correct reasoning (Amazon's −0.53% margin, say) scores as unfaithful.
- **Context precision near 0.12 means about two chunks in twenty are relevant.** Better ordering
  cannot raise it, because twenty are still returned.

This is why `answer_accuracy` (below) is the headline: it checks the figure, not a judge's reading.

### Agent

The full tool-calling loop over 20 questions. It scores whether the answer has the right figure
(`answer_accuracy`, on the fifteen questions with a checkable figure), whether the expected tools
were called, whether arithmetic went through the calculator, and how often the agent asked for
something the question already gave. Vertex `gemini-2.5-flash`, k=20, hybrid with reranking (20 × 256),
questions passed exactly as written:

| metric | thinking off (the demo), 2026-12-20 | thinking on, 2026-12-19 |
|---|---|---|
| answer_accuracy | **1.00** (15 of 15) | 0.93 (14 of 15) |
| tool_path_accuracy | 0.95 | 0.95 |
| calculator_compliance | 0.95 | 0.95 |
| answered_with_figures | 1.00 | 1.00 |
| clarification_requests | 0.00 | 0.00 |
| errors | 0 | 0 |

Thinking tokens are billed as output, so turning thinking off cuts cost with no measurable loss.
Each case costs about a cent either way, because every step resends the twenty retrieved passages.
The one tool-path miss in both runs is Tesla: the agent quotes the 25.6% gross margin the filing
states instead of computing it. That may be the case's defect rather than the agent's. The thinking-on
miss is Meta: the margins appear only in the message that called the calculator, and the final
answer says just "a 10 percentage point increase".

The first run on these questions scored **0.80**. Until then every eval question had the ticker and
year appended, a hint no real user gives. Without it, the agent searched Alphabet as `GOOG` (the
index has `GOOGL`) and asked for JPMorgan's ticker instead of trying `JPM`. The fix was in the
agent: its prompt now lists the indexed tickers and years.

Vertex support for `gemini-2.5-flash` officially ended 2026-10-20. The global endpoint still served it on the
days measured, but a re-run may need a newer model.

### Comparing backends

```bash
finrag compare --backends groq,vertex,anthropic --suite agent
```

Runs one suite across several providers and prints a ranking table plus a JSON record. Exactly one
variable changes: corpus, chunking, k, cases and context budget are held identical and printed under
the table. The ranking is by `answer_accuracy` first; ranked on tool path alone, a backend that called
both tools and returned the wrong number came out on top. For RAGAS, set `FINRAG_JUDGE_BACKEND` to
pin one judge, or each backend scores its own homework (the command warns). Each backend's checkpoint
is keyed on a hash of its full configuration, so `--resume` can never mix answers from different settings.

## Tests and CI

```bash
pytest                         # 413 tests, no API key and no network
ruff check src tests deploy scripts && ruff format --check src tests deploy scripts
cd web && npm run lint && npm test && npm run build
```

GitHub Actions runs on every push:

| Job | What it checks |
|---|---|
| test | The suite on Python 3.10 and 3.12, plus ruff. |
| web | Lint, tests and a static build of the interface. |
| quality-gate | Dataset validation, and retrieval on the fixtures and on the shipped index (hit rate ≥ 0.96, MRR ≥ 0.80). Fails if the shipped index was built with different settings from the code's. |
| llm-smoke | A real agent evaluation on Groq, when a `GROQ_API_KEY` secret is present; otherwise skipped. |
| images | The API's Docker image builds. |

A separate deploy workflow runs on `v*` tags (see [The public demo](#the-public-demo)).

## Known limitations

1. **The evaluation samples are small.** Thirty retrieval probes catch a broken filter, parser or
   ranking, not a slight loss of quality. Fifteen checkable answers means one flip moves accuracy by
   0.07. A wider labelled set is the next real improvement.
2. **Answer correctness is scored for numbers only.** `answer_accuracy` reads magnitudes, so a sign
   error passes, and it accepts the answer if *any* figure in it matches. The five narrative
   questions still need RAGAS and a human.
3. **It knows only what it has indexed:** ten companies, five fiscal years each, between 2021 and
   2026. It cannot look anything up on the web, and it reads 10-Ks only (no 10-Qs or earnings calls).
4. **Fiscal-year labelling assumes the common convention:** the calendar year in which the period
   ends, with a period ending in the first week of January counted as the year before. Correct for
   all ten default tickers, but some retailers label a year ending in early February as the previous
   one. Add them to `FISCAL_YEAR_OVERRIDES` in `src/finrag/ingest/metadata.py`.
5. **The shipped index cannot be rebuilt byte-for-byte.** It predates indexes recording their
   `unstructured` version. Re-chunking today with `unstructured` 0.27.39 gives 18,689 chunks and an
   MRR of 0.743, against the shipped 12,376 and 0.824, so the shipped one is kept. Every new index
   records what built it.
6. **The historical numbers predate every fix.** `docs/baseline-results.md` was produced with wrong
   fiscal years, fixed-width chunking and gold-context evaluation. It is a baseline to beat, not a
   description of this system.
7. **A cold start is slow.** After 15 idle minutes the API scales to zero, and the first visitor
   waits for it to load the index and models.

## Project history

- **v0.2: correctness and packaging.** Fiscal year resolved from the filing header. Notebook code
  moved into an installable package. Idempotent indexing, an AST-whitelisted calculator, CI.
- **v0.3: honest evaluation.** RAGAS runs through the retriever, with a gold-context mode for
  comparison. Evaluation sets in YAML, runs tracked with their configuration, a free retrieval gate
  in CI.
- **v0.4: deployment.** Docker image, FastAPI service, and a spend ledger with separate caps for
  evaluations and the demo.
- **v0.5: public demo.** API on Cloud Run, a Next.js interface on Cloudflare Pages that ticks each
  figure against its source, Turnstile and rate limits, Groq fallback, budget kill switch, tag-only
  deploys, a 20 × 256 reranker four times faster than before.
- **v0.6: cleanup.** The original Streamlit app retired, the image slimmed by half a gigabyte, the
  interface polished.

## Licence

MIT. See [LICENSE](LICENSE).
