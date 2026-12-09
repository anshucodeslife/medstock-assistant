# MedStock Sentinel

**An assistant that warns health facilities before essential medicines run out.**

Built for the PromptWars challenge *"The Last-Mile Healthcare Crisis: Preventing Essential Medicine Stockouts Before They Happen."*

---

## Chosen vertical

**Healthcare supply chain: last-mile essential-medicine availability.**

In rural public health systems (sub-centres, primary health centres and community health centres), stockouts of basic medicines such as ORS, zinc, amoxicillin and insulin are common. The causes are usually long resupply lead times, manual stock registers and sudden demand spikes, not a shortage at district level. Often a facility 20 km away holds a surplus of exactly the medicine that is missing.

MedStock Sentinel supports three personas, and its answers change depending on who is asking:

| Persona | What they see | How the assistant answers |
|---|---|---|
| **Facility pharmacist** | Their own facility | Exact order quantities, stockout dates, transfers in or out |
| **District health officer** | All facilities, or one | Ranked risks across the district and transfers to approve |
| **Community health worker** | Their own facility | Plain language and a clear escalation step ("tell your pharmacist today") |

## Approach and logic

Decisions are made by **deterministic, tested code**. The LLM (Google Gemini) only explains those decisions in natural language and **may not invent numbers**. If Gemini is unavailable, the assistant still works and gives a rule-based answer.

```
Stock register ──► Forecasting ──► Risk classification ──► Recommendations ──► Assistant
 (usage, stock,     (EWMA demand,    (critical / high /       (order qty,        (intent + role
  lead time,         trend, safety    medium / ok)             transfers,         context, Gemini
  expiry)            stock)                                    expiry)            phrasing)
```

### 1. Demand forecasting ([app/forecasting.py](app/forecasting.py))
- **Daily demand**: exponentially weighted moving average (alpha = 0.3) of the usage history, so a sudden outbreak-driven spike shows up within days.
- **Trend**: the last 7 days are compared with the earlier period (rising / stable / falling).
- **Safety stock**: `z × σ × √lead_time`. Essential medicines use a 98% service level (z = 2.05), others 95% (z = 1.65).
- **Reorder point**: `demand × lead_time + safety_stock`.
- **Recommended order** (periodic review): `demand × (lead_time + review_period) + safety_stock − stock − on_order`.
- **Expiry risk**: stock that cannot be used before it expires (`stock − demand × days_to_expiry`).

### 2. Risk classification
| Risk | Rule |
|---|---|
| **Critical** | Out of stock, or stock runs out **before a new order could arrive** (days left < lead time) |
| **High** | Stock plus pending orders is at or below the reorder point |
| **Medium** | Runs out within one lead time plus one review cycle |
| **OK** | Enough cover, or no demand |

Items are ranked by risk, then essential medicines first, then fewest days left.

### 3. Redistribution between facilities ([app/redistribution.py](app/redistribution.py))
A new order takes the full lead time; a transfer from a nearby facility arrives the same day. For each medicine:
- **Receivers**: critical or high-risk facilities. They need enough to bridge until resupply arrives.
- **Donors**: facilities with OK risk, giving only what is **above their own order-up-to level**, so a donor never puts itself at risk.
- Greedy matching, most urgent receiver first and **nearest donor first** (haversine distance, maximum 100 km).
- Each transfer carries a **Google Maps driving-directions link** from donor to receiver, so the driver can leave straight away.

### 4. The assistant ([app/assistant.py](app/assistant.py))
1. **Detect intent**: overview, a single medicine's status, reorder, transfers, expiry or help. It also recognises medicine names such as "insulin", "ORS" or "iron".
2. **Apply role and facility context**: data is scoped to what that user is responsible for.
3. **Build grounded facts**: a deterministic answer from the computed forecasts.
4. **Rephrase with Gemini** (optional): Gemini receives the facts, the role and the question. Its system instruction requires it to use only those facts, never change numbers and give no clinical advice. The question is wrapped as untrusted input to reduce prompt-injection risk. On any error or timeout, the rule-based answer is returned instead.

## Google services used

| Service | How it is used |
|---|---|
| **Gemini API** (`gemini-2.5-flash`) | Rephrases the computed facts for each role, with a strict grounding instruction, low temperature, platform safety settings and a cached answer per prompt ([app/gemini.py](app/gemini.py)) |
| **Google Maps** (Maps URLs) | Driving directions for every suggested transfer ([app/redistribution.py](app/redistribution.py)) |
| **Cloud Run** | Serverless hosting of the container (non-root, slim image) |
| **Cloud Build + Artifact Registry** | [cloudbuild.yaml](cloudbuild.yaml) lints, type-checks and tests, then builds, pushes and deploys |
| **Secret Manager** | Holds `GEMINI_API_KEY`; injected into Cloud Run at deploy time |
| **Cloud Logging + Cloud Trace** | Logs are structured JSON with `severity`, latency and request id, linked to the request trace via `X-Cloud-Trace-Context` ([app/logging_config.py](app/logging_config.py)) |

## How the solution works

- **Web UI** ([static/](static/)): choose your role and facility to see a risk table, suggested transfers, an assistant chat with one-click suggested questions, and a daily stock-register form. Saving a register entry updates the forecast immediately.
- **REST API** (interactive docs at `/docs`):

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/facilities`, `/api/medicines` | Reference data |
| GET | `/api/forecast?facility_id=` | Ranked forecasts and recommendations |
| GET | `/api/redistribution?facility_id=` | Suggested transfers |
| POST | `/api/facilities/{id}/stock` | Record today's issues and receipts |
| POST | `/api/assistant` | Ask the assistant (`message`, `role`, `facility_id`) |
| GET | `/healthz` | Health check |

### Project structure
```
app/
  main.py            FastAPI app factory and routes
  assistant.py       Intent detection, role context, grounded answers, Gemini call
  forecasting.py     Demand, safety stock, reorder point, risk (pure functions)
  redistribution.py  Transfer planning between nearby facilities (pure functions)
  store.py           Thread-safe in-memory store with cached forecasts
  gemini.py          Async Gemini REST client: safety settings, TTL cache, safe fallback
  security.py        Security headers, body size limit, rate limiting, request context
  logging_config.py  Cloud Logging structured JSON logs with trace correlation
  config.py          Environment-based settings
  models.py          Pydantic models (validation)
  data/sample_inventory.json   Synthetic demo data
static/              Accessible HTML/CSS/JS frontend (no build step)
tests/               pytest suite (90 tests, 99% line and branch coverage)
.github/workflows/   CI: ruff lint and format, mypy --strict, pytest with coverage gate
cloudbuild.yaml      Google Cloud Build pipeline to Cloud Run
```

## Quality in each evaluation area

- **Code quality**: small modules with one job each, pure functions for the maths, full type hints checked by `mypy --strict`, `ruff` lint and format, and a GitHub Actions CI workflow.
- **Security**: strict Pydantic validation on every input (ID patterns, length and number limits); request body size limit (413) checked before reading; Content-Security-Policy with no inline scripts; `nosniff`, `X-Frame-Options: DENY`, HSTS and other headers; `Cache-Control: no-store` on API data; per-client rate limiting on POST endpoints that cannot be bypassed by forging `X-Forwarded-For`; the API key comes from Secret Manager or the environment and is never logged; Gemini safety settings; the frontend renders server text with `textContent` only (no XSS) and accepts only Google Maps links; prompt-injection guard; the container runs as a non-root user.
- **Efficiency**: forecasts and transfers are computed once and cached until the next stock update; identical Gemini prompts are answered from a bounded TTL cache (the prompt contains the stock facts, so a stock update never returns a stale answer); algorithms are O(n) per item and O(n log n) for sorting; the LLM is skipped for help requests; the Docker image is slim with four runtime dependencies.
- **Testing**: 90 tests at 99% line and branch coverage, with a 95% gate in CI. Unit tests for forecasting maths, risk rules, transfer matching, intent detection, the Gemini client and its cache, and the Cloud Logging formatter, plus API tests covering validation, 404, 411, 413, 422 and 429 errors, forged-header rate limiting, request ids and security headers.
- **Accessibility**: semantic landmarks, a skip link, labelled controls, a table with caption and `scope` attributes, `aria-live` chat and status updates with `aria-busy` while the assistant thinks, risk shown as **text and colour** (not colour alone), map links with screen-reader context and a new-tab warning, WCAG AA contrast, visible focus rings, 44 px touch targets, `prefers-reduced-motion` support and a responsive layout.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
pytest --cov                       # run tests
ruff check . && mypy               # lint and type-check
uvicorn app.main:app --reload      # open http://127.0.0.1:8000
```
Optional: set `GEMINI_API_KEY` (see [.env.example](.env.example)) to turn on Gemini-generated answers.

## Deploy to Google Cloud Run

With Cloud Build (tests, image in Artifact Registry, deploy):

```bash
gcloud builds submit --config cloudbuild.yaml
```

Or directly from source:

```bash
gcloud run deploy medstock-sentinel \
  --source . \
  --region asia-south1 \
  --allow-unauthenticated \
  --set-env-vars GEMINI_MODEL=gemini-2.5-flash \
  --set-secrets GEMINI_API_KEY=gemini-api-key:latest   # or --set-env-vars GEMINI_API_KEY=...
```

## Assumptions

- **Demo data is synthetic**: 4 facilities, 8 essential medicines and 28 days of generated usage history. In production, `InventoryStore` would read from the state drug-logistics system or a database.
- Pending orders arrive at the **end of the lead time**, so they cannot prevent a stockout predicted before then.
- Lead time is known per facility and medicine. The review (ordering) cycle is 14 days, configurable with `REVIEW_PERIOD_DAYS`.
- Transfers are practical within **100 km**, and donors keep their full order-up-to stock.
- Usage history reflects real demand (it is not censored by past stockouts).
- State is in memory (per instance) for the demo. A production deployment would use Firestore or Cloud SQL.
- The tool gives **supply-chain guidance only, never clinical or dosing advice**.
