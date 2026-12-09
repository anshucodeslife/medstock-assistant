# MedStock Sentinel

**An AI-powered medicine supply intelligence platform that predicts shortages, finds surplus and soon-to-expire stock, and proposes redistribution between healthcare facilities before medicines run out.**

**Live demo:** https://medstocksentinel.anshusingh.com (free hosting, so the first load after a quiet period can take about 50 seconds). Try it as a *District health officer*: ask "Why shortages?", then approve a transfer proposal and watch both facilities' forecasts update.

Built for the PromptWars challenge *"The Last-Mile Healthcare Crisis: Preventing Essential Medicine Stockouts Before They Happen."*

---

## Challenge features and where they are built

| Challenge requirement | How MedStock Sentinel delivers it | Code |
|---|---|---|
| **1. Predictive stockout intelligence** | EWMA demand from consumption history, trend detection, days of usable stock, predicted stockout **date** and a risk level for every medicine at every facility | [forecasting.py](app/forecasting.py) |
| **2. Medicine expiry intelligence** | Expiry date per batch; units that will expire before use are excluded from cover; each item gets an action (*issue first (FEFO)*, *transfer the excess*, *reduce the next order*, *remove expired stock*) | [forecasting.py](app/forecasting.py) |
| **3. Smart resource redistribution** | Matches surplus with predicted shortages, **using soon-to-expire stock first**, never sending more than the receiver can use before expiry, within a 100 km transport limit, with road travel time and a Google Maps route. **Cold-chain medicines** (insulin) only move if the trip fits a 90-minute insulated-carrier limit, with 2-8 °C handling instructions | [redistribution.py](app/redistribution.py) |
| **4. Intelligent procurement planning** | Order quantity from demand trend, usable stock, pending orders, safety stock and replenishment lead time | [forecasting.py](app/forecasting.py) |
| **5. AI decision intelligence** | Every risk and proposal carries a plain-language *why*; the assistant explains causes, affected facilities and the best action, phrased by Gemini for each role | [assistant.py](app/assistant.py) |
| **Transfer proposal for authorised personnel** | Proposals are approved by a district health officer only; stock constraints are re-checked against live stock at approval, then stock moves and an audit log entry is written | [store.py](app/store.py), `POST /api/transfers/approve` |

### The challenge's example, in this app

The challenge describes Facility A about to run out of Medicine X while Facility B holds stock that will expire unused. The demo data contains the same situation:

- **Kalyani Sub-Centre** has about 6 days of Amoxicillin left, and a new order takes 14 days. Risk: **critical**.
- **Devgarh CHC** holds 4,000 capsules that expire in 25 days, but it will only use about 1,900 of them. About 2,100 would be wasted.
- **Sonpur PHC**, about the same distance away, also has spare Amoxicillin, but its stock is not expiring.

MedStock Sentinel proposes moving Amoxicillin from **Devgarh**, not Sonpur, because that stock would otherwise be thrown away. It checks that Kalyani can use the units before they expire and that Devgarh keeps its own safe stock, and estimates the road travel time. The district officer clicks **Approve transfer**, the stock moves, and both facilities' forecasts update immediately. Metformin from Sonpur PHC to Kalyani is a second example of the same rule.

**The challenge's exact table is also an automated test.** [tests/test_challenge_example.py](tests/test_challenge_example.py) loads Facilities A, B and C with Medicines X, Y and Z at the stock levels in the challenge, and checks every step: A runs out of X in about four days (critical), B has enough X but some of it will expire, the platform proposes moving B's expiring X to A within stock limits, no transfer is proposed for Medicine Z (nobody is short), the assistant explains the cause and the action, a pharmacist cannot approve (403), and the district officer's approval moves the stock.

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
- **Expiry risk**: stock that cannot be used before it expires (`stock − demand × days_to_expiry`). It is subtracted to give **usable stock**, which drives days left, risk and the order quantity, so a shelf of soon-to-expire medicine is not mistaken for safety.
- **Expiry action**: expired → remove and record wastage; will expire before use → issue first (FEFO), transfer the excess, reduce the next order; expires within 30 days → issue first.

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
- **Donors** can give units that **would expire before they could use them**, plus (if their own risk is OK) usable stock **above their own order-up-to level**. A donor never puts itself at risk.
- **Expiry constraint**: donors with expiring stock are used first, and a receiver never gets more than it can consume before that batch expires.
- **Transport constraint**: donors must be within 100 km (haversine distance); nearer donors are preferred, and road travel time is estimated (road factor 1.3, 35 km/h average).
- **Cold chain**: medicines flagged `cold_chain` (insulin) are only transferred if the road trip takes 90 minutes or less, the typical safe hold time of an insulated carrier with ice packs. The proposal says to keep them at 2-8 °C and not to freeze them.
- Greedy matching, most urgent receiver first. Each proposal has an id, a plain-language reason and the number of units it saves from expiry.
- **Approval**: only a district health officer can approve. The plan is recomputed from live stock at approval, so a stale proposal or one asking for too many units is rejected (HTTP 409). The receiver's mixed batch keeps the earlier expiry date.
- Each transfer carries a **Google Maps driving-directions link** from donor to receiver, so the driver can leave straight away.

### 4. The assistant ([app/assistant.py](app/assistant.py))
1. **Detect intent**: overview, *why* (causes, affected facilities and the best action), a single medicine's status, reorder, transfers, expiry or help. It also recognises medicine names such as "insulin", "ORS" or "iron".
2. **Apply role and facility context**: data is scoped to what that user is responsible for.
3. **Build grounded facts**: a deterministic answer from the computed forecasts.
4. **Rephrase with Gemini** (optional): Gemini receives the facts, the role and the question. Its system instruction requires it to use only those facts, never change numbers and give no clinical advice. The question is wrapped as untrusted input to reduce prompt-injection risk. On any error or timeout, the rule-based answer is returned instead.

## Google services used

| Service | How it is used |
|---|---|
| **Gemini API** (`gemini-3.5-flash-lite`) | Rephrases the computed facts for each role, with a strict grounding instruction, low temperature, platform safety settings and a cached answer per prompt ([app/gemini.py](app/gemini.py)) |
| **Google Maps** (Maps URLs) | Driving directions for every suggested transfer ([app/redistribution.py](app/redistribution.py)) |
| **Cloud Run** | Serverless hosting of the container (non-root, slim image) |
| **Cloud Build + Artifact Registry** | [cloudbuild.yaml](cloudbuild.yaml) lints, type-checks and tests, then builds, pushes and deploys |
| **Secret Manager** | Holds `GEMINI_API_KEY`; injected into Cloud Run at deploy time |
| **Cloud Logging + Cloud Trace** | Logs are structured JSON with `severity`, latency and request id, linked to the request trace via `X-Cloud-Trace-Context` ([app/logging_config.py](app/logging_config.py)) |

## How the solution works

- **Web UI** ([static/](static/)): choose your role and facility to see a risk table with expiry, transfer proposals (with reasons, travel time, a Google Maps route and an **Approve** button for district officers), an approved-transfers audit log, an assistant chat with one-click suggested questions, and a daily stock-register form. Saving a register entry updates the forecast immediately.
- **REST API** (interactive docs at `/docs`):

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/auth/session` | Issue a signed HMAC-SHA256 Bearer session token for the active role and facility |
| GET | `/api/facilities`, `/api/medicines` | Reference data |
| GET | `/api/forecast?facility_id=` | Ranked forecasts and recommendations |
| GET | `/api/redistribution?facility_id=` | Suggested transfers |
| POST | `/api/facilities/{id}/stock` | Record today's issues and receipts (authenticated pharmacist/officer, facility-scoped) |
| POST | `/api/transfers/approve` | District officer approves a transfer proposal (Bearer token verified, constraints re-checked, stock moved) |
| GET | `/api/transfers/approved` | Audit log of approved transfers |
| POST | `/api/assistant` | Ask the assistant (`message`, `role`, `facility_id`) |
| GET | `/healthz` | Health check |

### Project structure
```
app/
  main.py            FastAPI app factory, lifespan HTTP pool, APIRouter routes
  auth.py            HMAC-SHA256 signed session tokens and role/facility verification
  assistant.py       Intent enum + dispatch table, role context, grounded answers, Gemini call
  forecasting.py     Demand, safety stock, reorder point, risk (pure functions)
  redistribution.py  Transfer planning between nearby facilities (pure functions)
  store.py           Thread-safe in-memory store with cached forecasts
  gemini.py          Async Gemini REST client: safety settings, TTL cache, safe fallback
  security.py        Pure-ASGI security headers, streaming body limit, origin guard, rate limiter, request context
  logging_config.py  Cloud Logging structured JSON logs with trace correlation
  config.py          Environment-based settings
  models.py          Pydantic models (validation and input sanitization)
  data/sample_inventory.json   Synthetic demo data
static/              Accessible HTML/CSS/JS frontend (no build step)
tests/               pytest suite (146 tests, 99% line and branch coverage, strictly typed)
.github/workflows/   CI: ruff lint and format, mypy --strict (app + tests), pytest with coverage gate
cloudbuild.yaml      Google Cloud Build pipeline to Cloud Run
```

## Quality in each evaluation area

- **Code quality**: small single-purpose modules and `APIRouter` endpoints, pure functions for forecasting and redistribution, enum-backed intent dispatch, full type hints across both `app/` and `tests/` checked by `mypy --strict`, `ruff` lint and format, and GitHub Actions CI.
- **Security**: signed HMAC-SHA256 Bearer session tokens (`POST /api/auth/session`) enforcing server-side RBAC and facility scoping (preventing client-supplied role spoofing and cross-facility IDOR); same-origin `Origin` guard on state-changing API requests; strict Pydantic validation and control-character sanitization; pure-ASGI streaming request body size limit (`413` on both oversized `Content-Length` and chunked streams); strict Content-Security-Policy (with scoped CSP on `/docs` and optional `ENABLE_DOCS=false`), `nosniff`, `X-Frame-Options: DENY`, `Cross-Origin-Resource-Policy: same-origin`, `X-Permitted-Cross-Domain-Policies: none`, HSTS, and `Cache-Control: no-store` on API responses; LRU/TTL sliding-window rate limiter on POST endpoints that ignores forged `X-Forwarded-For` hops; Secret Manager/env `GEMINI_API_KEY` never logged; Gemini safety settings and prompt-injection delimiters; XSS-safe DOM (`textContent` only, Google Maps URL allowlist); non-root Docker user.
- **Efficiency**: forecasts and transfers are computed once and cached until the next stock update; identical Gemini prompts are answered from a bounded TTL/LRU cache while live requests share a pooled `httpx.AsyncClient` via FastAPI lifespan; pure-ASGI middlewares avoid `BaseHTTPMiddleware` response buffering; algorithms are O(n) per item and O(n log n) for sorting; static assets carry cache headers (`max-age=300`) with zero build overhead; slim Docker image with four runtime dependencies.
- **Testing**: 146 tests at 99% line and branch coverage (`fail_under = 95` in CI), covering forecasting maths, expiry-aware & cold-chain redistribution, the exact challenge A/B/C worked example, signed token auth/RBAC/IDOR checks, Gemini fallback and caching, Cloud Logging trace correlation, streaming body limits, cross-origin rejection, rate limiting, and automated HTML/CSS/JS accessibility & WCAG contrast checks.
- **Accessibility**: semantic landmarks (`header`, `main`, `aside`, `footer`, labelled `section`s), a skip link, explicitly labelled controls, table with `caption` and `scope` attributes, keyboard-scrollable `tabindex="0"` `aria-live` chat log plus explicit screen-reader status announcements, focus retention after transfer approvals, risk shown as **text, dot, and colour**, map links with screen-reader context and new-tab notice, verified WCAG AA contrast (`>= 4.5:1` text, `>= 3:1` high-contrast focus rings), 44 px touch targets, `forced-colors` and `prefers-reduced-motion` support, and a responsive layout.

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

## Deploy

The live demo runs the same Docker image on Render's free tier. The image is built for Google Cloud Run, the intended production target.

### Google Cloud Run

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
  --set-env-vars GEMINI_MODEL=gemini-3.5-flash-lite \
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
