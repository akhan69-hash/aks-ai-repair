# Auto Repair Shop Service Search — Pipeline API + Frontend

A fitted scikit-learn `Pipeline` (custom text normalizer → TF-IDF) over a
66-service auto-repair-shop catalog, served with FastAPI, deployed on
Modal, with a Vercel frontend and a Postman test collection. See
`SUBMISSION_BLURB.md` for the short write-up and `DEPLOY.md` for exact
deploy commands. (An earlier version added a `TruncatedSVD` step --
removed after a real A/B test, see "How search works" below.)

## Files

| File | Purpose |
|---|---|
| `data/services.json` | 66 generic auto-repair services (12 categories), researched prices/durations |
| `data/requested_services.json` | Synthetic demo queue data -- read by `build_pipeline.py` and embedded into the artifact, not shipped to Modal separately |
| `pipeline_def.py` | Custom transformer `AutoQueryNormalizer` (`BaseEstimator`, `TransformerMixin`) |
| `build_pipeline.py` | Fits the `Pipeline` on the catalog, dumps `pipeline.joblib` |
| `pipeline.joblib` | The fitted bundle (pipeline + doc vectors + documents + metadata + demo queue data) |
| `serve.py` | FastAPI app — loads the artifact once at import, `GET /health`, `GET /pipeline-info`, `POST /search` |
| `modal_serve.py` | Modal deployment wrapping `serve.py`, pinned to scikit-learn 1.8.0 -- ships exactly `serve.py`, `pipeline_def.py`, `pipeline.joblib` |
| `frontend/` | Static site (no build step) that calls the deployed Modal API |
| `postman/collection.json` | Health / info / valid / invalid assertions |
| `requirements.txt` | Local dev dependencies |
| `DEPLOY.md` | Step-by-step deploy commands |
| `SUBMISSION_BLURB.md` | The 3-5 sentence Canvas write-up |

## Quickstart

```bash
pip install -r requirements.txt
python3 build_pipeline.py      # only needed if you change data/services.json
uvicorn serve:app --reload     # http://localhost:8000/docs
```

Then see `DEPLOY.md` for Modal / Vercel / Postman.

## How search works

`POST /search` with `{"query": "...", "page": 1, "page_size": 5, "category": "Brakes"}`
runs the query through the *same fitted pipeline* used at build time
(`AutoQueryNormalizer` → `TfidfVectorizer`), then ranks the 66 services by
cosine similarity between the query vector and each service's pre-computed
document vector, returning one PAGE of the full ranked list. `page_size` is
bounded 1-20, `query` is bounded 1-300 characters, `category` (optional)
must be one of the catalog's real categories — anything else is a 422. If
`pipeline.joblib` is missing or fails to load, every endpoint that needs it
returns 503, never a bare 500.

`TruncatedSVD` was removed from the pipeline (see `experiment_svd_vs_raw.py`)
after a real A/B test showed it tied raw TF-IDF on accuracy but was
dangerously overconfident on the one wrong answer found -- raw TF-IDF's
score is also more interpretable, and is used internally to gate the
recall-match feature below (no longer shown in the UI itself).

`AutoQueryNormalizer`'s synonym dictionary also maps vague, non-mechanical
phrasing ("my car is making a noise", "not sure what's wrong") to the same
terms added to the Multi-Point Courtesy Inspection catalog entry, so a
customer with no mechanical vocabulary at all still gets a real, correct
answer ("get it inspected") instead of a weak match against everything.

## Vehicle + real recalls

`POST /search` optionally takes `make`, `model`, and `year` (all three or
none -- a partial vehicle can't be looked up). When given, it calls NHTSA's
real, free `recallsByVehicle` API and returns any open recall whose own
Component/Summary text is relevant (cosine similarity, via the same fitted
pipeline) to the issue you described, as `related_recalls`. `GET /recalls`
exposes the same real lookup unfiltered, for "what open recalls exist on
this vehicle" independent of any issue. Both surface a real upstream
failure (`recalls_error` / a 502) rather than silently reporting zero
recalls when NHTSA itself can't be reached.

## Demo shop queue

`GET /queue` returns a synthetic (not real customers, not a real shop)
current-queue dataset -- `data/requested_services.json` -- with a REAL
computed position-in-line and estimated wait, built by joining each
request's `service_id` against the actual catalog's `duration_minutes`.
Each entry's `status` is `waiting`, `in_progress`, `ready_for_pickup`, or
`done`; only the first three render in the frontend's sidebar (`done` jobs
aren't part of "the wait"). It's a demonstration of what a genuine "wait
time / next in line" feature would need, not a live shop-management
integration.

## Future work

Ideas for taking this closer to a real product, roughly in order of how
buildable they are with what already exists here:

- **Vehicle-aware pricing/duration.** The catalog has no make/model/year
  dimension at all today -- a real shop's price/duration for the same
  service genuinely varies by vehicle (an F-150 brake job isn't a Civic
  brake job). Would need a real labor-guide data source or per-vehicle
  catalog rows.
- **Real scheduling backend.** `/queue` is synthetic; a genuine wait-time
  feature needs a real system tracking technician count, bay occupancy,
  and live appointment slots -- nothing here can provide "right now" data.
- **Hybrid retrieval.** Fall back to a real sentence-embedding model when
  TF-IDF's top score is low-confidence, to catch paraphrases the synonym
  dictionary in `pipeline_def.py` doesn't cover.
- **A real feedback loop.** Log which result a customer actually books and
  use that as real signal to eventually re-rank (learning-to-rank) instead
  of a static, unsupervised fit.
- **More filters.** `category` is the only filter today; price range and
  max duration are the natural next ones, using data the catalog already has.
