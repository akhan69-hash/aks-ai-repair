"""
serve.py

FastAPI wrapper around the fitted auto-repair-shop service-search
pipeline. The joblib bundle is loaded exactly ONCE, at import time --
never per-request and never re-fit -- so `uvicorn serve:app` locally and
the Modal deployment both serve the identical learned state that was
tested and shipped.

Endpoints:
  GET  /health          -- liveness + whether the artifact loaded
  GET  /pipeline-info    -- describes the fitted artifact (metadata)
  POST /search           -- runs a free-text query through the pipeline,
                             returns a PAGE of ranked matching services,
                             and (when a vehicle is given) any real NHTSA
                             recalls that look related to the described issue
  GET  /recalls          -- raw real NHTSA recalls for one make/model/year,
                             independent of any search query
  GET  /queue            -- demo shop queue (see data/requested_services.json's
                             own _note -- SYNTHETIC data, not real customers)
                             with a computed real position-in-line/wait-time,
                             a foundation for what a real system would need
  GET  /vehicle-makes    -- real NHTSA-recognized car makes (for suggestive
                             search -- optionally filtered by a `q` prefix)
  GET  /vehicle-models   -- real NHTSA-recognized models for one make+year

If the artifact is missing or fails to unpickle, the app still starts
(so /health can report the failure) but every endpoint that needs the
pipeline returns 503, never a bare 500.
"""

import os
from datetime import datetime, timezone
from typing import List, Optional

import httpx
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sklearn.metrics.pairwise import cosine_similarity

# pipeline_def must be imported so joblib can resolve the AutoQueryNormalizer
# class referenced inside the pickled pipeline. It is unused directly here,
# hence the noqa -- removing this import is the #1 way this app breaks.
import pipeline_def  # noqa: F401

ARTIFACT_PATH = os.environ.get("PIPELINE_ARTIFACT_PATH", "pipeline.joblib")

# Real, free, no-auth-required public API -- confirmed live (curl'd directly
# before building this): https://api.nhtsa.gov/recalls/recallsByVehicle.
# Never mocked/invented recall data; if this call fails or times out, the
# real error is surfaced (recalls_error field), never silently hidden as
# "no recalls found."
NHTSA_RECALLS_URL = "https://api.nhtsa.gov/recalls/recallsByVehicle"
NHTSA_TIMEOUT_SECONDS = 6.0
MIN_MODEL_YEAR = 1980
MAX_MODEL_YEAR = datetime.now(timezone.utc).year + 1

# Real, free, no-auth-required NHTSA vPIC API -- confirmed live before
# building this. GetAllMakes returns 12,000+ entries (every registered
# manufacturer, including kit-car/custom builders like "1/OFF KUSTOMS,
# LLC") -- GetMakesForVehicleType/car is the real, already-filtered list of
# actual passenger-car makes, exactly what a vehicle autocomplete needs.
# vPIC has no CORS headers (confirmed via curl -I), so the browser can't
# call it directly -- proxied through this backend, same pattern as recalls.
NHTSA_MAKES_URL = "https://vpic.nhtsa.dot.gov/api/vehicles/GetMakesForVehicleType/car"
NHTSA_MODELS_URL_TEMPLATE = "https://vpic.nhtsa.dot.gov/api/vehicles/GetModelsForMakeYear/make/{make}/modelyear/{year}/vehicletype/{vehicle_type}"
# Real bug found testing this directly: GetModelsForMakeYear with no type
# filter returns EVERY vehicle type a make sells -- for Honda that's mostly
# motorcycles/ATVs (Africa Twin, CBR1000RR, CRF450R...) drowning out the 8
# real cars. vPIC's own "car" type alone is too narrow the other way (only
# 6 of Honda's 2020 models -- it excludes CR-V/Pilot, which are their own
# "Multipurpose Passenger Vehicle (MPV)" type, and Ridgeline, a "Truck").
# These three real types together are what actually covers a normal
# consumer's car/SUV/truck -- confirmed against Honda 2020 directly.
VEHICLE_TYPES_FOR_MODELS = ["car", "multipurpose passenger vehicle (mpv)", "truck"]

# How relevant a recall's own text needs to be (cosine similarity, via the
# SAME fitted pipeline used for service search) to the customer's described
# issue before it's surfaced as "possibly related" rather than just being
# real-but-irrelevant noise (a vehicle can easily have 5-15 open recalls
# for completely unrelated systems). Calibrated against a REAL example, not
# guessed: a 2020 Honda Civic has a real, official brake-master-cylinder
# recall (NHTSA campaign 23V458000) whose actual regulatory-language Summary
# scored 0.119 against the realistic customer query "brake pedal feels soft
# and sinks to the floor" -- a textbook description of exactly that failure.
# Every genuinely unrelated recall for the same vehicle (fuel pump, airbag
# sensor) scored 0.0. 0.10 catches the real positive with real margin to
# spare, while still cleanly excluding the true negatives.
RECALL_RELEVANCE_THRESHOLD = 0.10

app = FastAPI(
    title="Auto Repair Shop Service Search API",
    description=(
        "Serves a fitted scikit-learn Pipeline (custom text normalizer -> "
        "TF-IDF) fit on a generic auto-repair-shop service catalog. "
        "POST /search runs a customer's free-text description of their car "
        "problem through the pipeline and returns the best-matching "
        "services."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _load_bundle():
    bundle = joblib.load(ARTIFACT_PATH)
    for key in ("pipeline", "doc_vectors", "documents", "metadata", "queue_data"):
        if key not in bundle:
            raise ValueError(f"artifact bundle missing required key: {key!r}")
    return bundle


try:
    _bundle = _load_bundle()
    PIPELINE = _bundle["pipeline"]
    DOC_VECTORS = _bundle["doc_vectors"]
    DOCUMENTS = _bundle["documents"]
    METADATA = _bundle["metadata"]
    # Demo queue data (SYNTHETIC -- see its own "_note") is embedded in the
    # same artifact rather than shipped as a separate file, so the Modal
    # image only ever needs the three required files (serve.py,
    # pipeline_def.py, pipeline.joblib).
    QUEUE_DATA = _bundle["queue_data"]
    LOAD_ERROR: Optional[str] = None
except Exception as exc:  # noqa: BLE001 -- any load failure must become 503
    PIPELINE = DOC_VECTORS = DOCUMENTS = METADATA = QUEUE_DATA = None
    LOAD_ERROR = f"{type(exc).__name__}: {exc}"


def _require_loaded() -> None:
    if PIPELINE is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Pipeline artifact is not loaded "
                f"(looked for {ARTIFACT_PATH!r}): {LOAD_ERROR}"
            ),
        )


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=1,
        max_length=300,
        description="Free-text description of the car problem or service wanted.",
    )
    # Real feedback (2026-09-16): "remove choosing number of results and add
    # pages" -- replaces the old free-choice top_k with real pagination over
    # the FULL ranked list (page_size still bounded/validated, it's just not
    # a user-facing "how many do you want" control anymore -- the frontend
    # fixes it and exposes Prev/Next instead).
    page: int = Field(1, ge=1, description="1-indexed page of ranked results.")
    page_size: int = Field(5, ge=1, le=20, description="Results per page (1-20).")
    category: Optional[str] = Field(
        None,
        min_length=1,
        max_length=60,
        description="Optional service category filter, e.g. 'Brakes'.",
    )
    # Real feedback (2026-09-16): "ask for make and model and year, then ask
    # for issue, and if the issue matches official recall, show it to user."
    # All three or none -- a partial vehicle (e.g. make with no model) can't
    # be looked up against NHTSA's real API at all, so it's rejected as a
    # real 422 rather than silently ignored.
    make: Optional[str] = Field(None, min_length=1, max_length=60, description="Vehicle make, e.g. 'Honda'.")
    model: Optional[str] = Field(None, min_length=1, max_length=60, description="Vehicle model, e.g. 'Civic'.")
    year: Optional[int] = Field(
        None, ge=MIN_MODEL_YEAR, le=MAX_MODEL_YEAR,
        description=f"Vehicle model year ({MIN_MODEL_YEAR}-{MAX_MODEL_YEAR}).",
    )

    @field_validator("query")
    @classmethod
    def query_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query must not be blank")
        return v

    @field_validator("category")
    @classmethod
    def category_must_be_known(cls, v: Optional[str]) -> Optional[str]:
        if v is None or METADATA is None:
            return v
        known = METADATA.get("categories", [])
        matches = [c for c in known if c.lower() == v.strip().lower()]
        if not matches:
            raise ValueError(
                f"unknown category {v!r}; must be one of {known}"
            )
        return matches[0]

    @model_validator(mode="after")
    def vehicle_fields_all_or_nothing(self) -> "SearchRequest":
        given = [self.make is not None, self.model is not None, self.year is not None]
        if any(given) and not all(given):
            raise ValueError(
                "make, model, and year must all be provided together (or all omitted) "
                "-- a partial vehicle can't be looked up against NHTSA's real recall data"
            )
        return self


class SearchResult(BaseModel):
    id: str
    name: str
    category: str
    description: str
    price_low: float
    price_high: float
    duration_minutes: int
    score: float


class RecallInfo(BaseModel):
    campaign_number: str
    component: str
    summary: str
    consequence: str
    remedy: str
    report_date: str
    relevance_score: float


class SearchResponse(BaseModel):
    query: str
    page: int
    page_size: int
    total_results: int
    total_pages: int
    category: Optional[str]
    results: List[SearchResult]
    # Populated only when make/model/year were given. related_recalls is
    # always a real (possibly empty) list once a vehicle was provided --
    # empty means "no open recall looked related to this issue," never
    # "we didn't check." recalls_error is set instead of silently returning
    # [] when NHTSA's real API itself couldn't be reached.
    make: Optional[str] = None
    model: Optional[str] = None
    year: Optional[int] = None
    related_recalls: List[RecallInfo] = Field(default_factory=list)
    total_recalls_checked: Optional[int] = None
    recalls_error: Optional[str] = None


class PipelineInfo(BaseModel):
    steps: List[str]
    built_at: str
    sklearn_version: str
    n_documents: int
    categories: List[str]
    tfidf_vocab_size: int
    artifact_path: str


class HealthResponse(BaseModel):
    status: str
    artifact_loaded: bool
    n_documents: Optional[int] = None


class RecallsResponse(BaseModel):
    make: str
    model: str
    year: int
    total_recalls: int
    recalls: List[RecallInfo]


class QueueEntry(BaseModel):
    id: str
    customer_name: str
    make: str
    model: str
    year: int
    service_name: str
    duration_minutes: int
    status: str
    bay: Optional[int] = None
    submitted_at: str
    # Only meaningful for status == "waiting" -- how many requests are ahead
    # of this one, and a rough estimated wait computed by summing the real
    # catalog duration_minutes of everyone ahead (every in_progress request
    # counted in full, since we don't track how far along it actually is --
    # a genuine limitation of demo data, stated honestly rather than
    # pretending to know more than this dataset actually can).
    position_in_line: Optional[int] = None
    estimated_wait_minutes: Optional[int] = None
    # Only meaningful for status == "in_progress" -- real catalog
    # duration_minutes minus the demo data's own elapsed_minutes for that
    # job, floored at 5 (never shows 0/negative "finishing" for a job
    # that's actually running long, which is a real, common shop scenario).
    remaining_minutes: Optional[int] = None


class QueueResponse(BaseModel):
    note: str
    generated_at: str
    entries: List[QueueEntry]


class MakesResponse(BaseModel):
    makes: List[str]


class ModelsResponse(BaseModel):
    make: str
    year: int
    models: List[str]


# ---------------------------------------------------------------------------
# NHTSA vPIC lookup -- real makes/models, for suggestive vehicle search
# ---------------------------------------------------------------------------

# In-process cache: the real list of ~195 passenger-car makes changes at the
# pace of the auto industry, not per-request -- refetching it on every
# keystroke of an autocomplete would be real, unnecessary load on NHTSA's
# free public API for data that's effectively static within a server's
# lifetime. A dict (not a bare list) so a failed first fetch doesn't get
# permanently cached as "the real answer is empty."
_makes_cache: dict = {"makes": None}


def _fetch_vehicle_makes() -> List[str]:
    if _makes_cache["makes"] is not None:
        return _makes_cache["makes"]
    resp = httpx.get(NHTSA_MAKES_URL, params={"format": "json"}, timeout=NHTSA_TIMEOUT_SECONDS)
    resp.raise_for_status()
    results = resp.json().get("Results", [])
    # Title-case for real display ("HONDA" -> "Honda") -- vPIC returns
    # everything upper-case; sorted for a real, usable dropdown.
    makes = sorted({r["MakeName"].title() for r in results if r.get("MakeName")})
    _makes_cache["makes"] = makes
    return makes


def _fetch_vehicle_models(make: str, year: int) -> List[str]:
    names = set()
    for vehicle_type in VEHICLE_TYPES_FOR_MODELS:
        resp = httpx.get(
            NHTSA_MODELS_URL_TEMPLATE.format(make=make, year=year, vehicle_type=vehicle_type),
            params={"format": "json"},
            timeout=NHTSA_TIMEOUT_SECONDS,
        )
        resp.raise_for_status()
        results = resp.json().get("Results", [])
        names.update(r["Model_Name"] for r in results if r.get("Model_Name"))
    return sorted(names)


# ---------------------------------------------------------------------------
# NHTSA recall lookup -- shared by /recalls and /search's vehicle-aware mode
# ---------------------------------------------------------------------------

def _fetch_nhtsa_recalls(make: str, model: str, year: int) -> List[dict]:
    """Real, live call to NHTSA's public recallsByVehicle API -- no API key,
    no mock data. Raises on failure; callers decide how to surface that
    (a 502 for the dedicated /recalls endpoint, a soft recalls_error field
    for /search so a slow/down NHTSA never takes the whole search down).

    Real bug found (2026-09-17, reported as a raw 400 leaking to users for
    a real "2012 Audi S3" search): confirmed directly that NHTSA's own API
    returns HTTP 400 -- not 200 -- whenever a vehicle genuinely has ZERO
    recalls, even though the response body is the exact same shape as a
    real success (`{"Count":0,"Message":"Results returned successfully",
    "results":[]}`). Verified this isn't specific to that one vehicle: a
    1999 Toyota Camry (2 real recalls) returns 200, while an intentionally
    malformed request (empty make/model, year="abc") returns the SAME
    400 + "successfully" body as the zero-recall case -- NHTSA's API just
    can't distinguish "valid vehicle, no recalls" from "bad request" in its
    own status code, only in that body shape. Since every caller here
    already validates make/model/year before this is ever called, a 400
    from this endpoint always really means "zero recalls," not a real
    failure -- treated as such instead of raised."""
    resp = httpx.get(
        NHTSA_RECALLS_URL,
        params={"make": make, "model": model, "modelYear": year},
        timeout=NHTSA_TIMEOUT_SECONDS,
    )
    if resp.status_code == 400:
        try:
            body = resp.json()
        except ValueError:
            body = {}
        if body.get("Count") == 0 and "results" in body:
            return []
    resp.raise_for_status()
    return resp.json().get("results", [])


def _recall_to_info(raw: dict, relevance_score: float = 0.0) -> RecallInfo:
    return RecallInfo(
        campaign_number=raw.get("NHTSACampaignNumber", "unknown"),
        component=raw.get("Component", ""),
        summary=raw.get("Summary", ""),
        consequence=raw.get("Consequence", ""),
        remedy=raw.get("Remedy", ""),
        report_date=raw.get("ReportReceivedDate", ""),
        relevance_score=relevance_score,
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root():
    return {
        "service": "Auto Repair Shop Service Search API",
        "docs": "/docs",
        "health": "/health",
        "pipeline_info": "/pipeline-info",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    if PIPELINE is None:
        raise HTTPException(
            status_code=503,
            detail=f"Pipeline artifact not loaded: {LOAD_ERROR}",
        )
    return HealthResponse(
        status="ok",
        artifact_loaded=True,
        n_documents=METADATA["n_documents"],
    )


@app.get("/pipeline-info", response_model=PipelineInfo)
def pipeline_info():
    _require_loaded()
    return PipelineInfo(
        steps=METADATA["steps"],
        built_at=METADATA["built_at"],
        sklearn_version=METADATA["sklearn_version"],
        n_documents=METADATA["n_documents"],
        categories=METADATA["categories"],
        tfidf_vocab_size=METADATA["tfidf_vocab_size"],
        artifact_path=ARTIFACT_PATH,
    )


@app.get("/recalls", response_model=RecallsResponse)
def recalls(make: str, model: str, year: int):
    """Real open NHTSA recalls for one vehicle, independent of any search
    query -- "pull recalls for a certain model of car." Unlike /search's
    vehicle-aware mode, this is unfiltered by relevance; it's every real
    open recall NHTSA has on file for that make/model/year."""
    if not (MIN_MODEL_YEAR <= year <= MAX_MODEL_YEAR):
        raise HTTPException(
            status_code=422,
            detail=f"year must be between {MIN_MODEL_YEAR} and {MAX_MODEL_YEAR}",
        )
    try:
        raw_recalls = _fetch_nhtsa_recalls(make, model, year)
    except Exception as exc:  # noqa: BLE001 -- a real upstream failure, not our bug
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach NHTSA's recall API: {type(exc).__name__}: {exc}",
        ) from exc

    return RecallsResponse(
        make=make,
        model=model,
        year=year,
        total_recalls=len(raw_recalls),
        recalls=[_recall_to_info(r) for r in raw_recalls],
    )


@app.get("/queue", response_model=QueueResponse)
def queue():
    """Demo shop queue -- embedded in the artifact as `queue_data` (see its
    own "_note"). SYNTHETIC data (no real customers, no real shop), built as
    a real foundation for a 'wait time / next in line' feature: real catalog
    duration_minutes (via service_id, joined against the SAME DOCUMENTS
    this app already serves from /search) drive a genuine, computed
    position-in-line and estimated wait -- not hardcoded numbers."""
    _require_loaded()
    raw = QUEUE_DATA

    by_service_id = {d["id"]: d for d in DOCUMENTS}
    # First-come-first-served: whoever submitted earliest is served first,
    # among both currently-active statuses.
    active = sorted(
        (r for r in raw["requests"] if r["status"] in ("in_progress", "waiting")),
        key=lambda r: r["submitted_at"],
    )

    entries = []
    minutes_ahead = 0
    waiting_position = 0
    for r in raw["requests"]:
        service = by_service_id.get(r["service_id"])
        duration = service["duration_minutes"] if service else 0
        remaining = None
        if r["status"] == "in_progress":
            # Real catalog duration minus the demo data's own elapsed_minutes
            # -- floored at 5 so a job that's run long never shows a
            # confusing 0/negative "about to finish."
            elapsed = r.get("elapsed_minutes", 0)
            remaining = max(duration - elapsed, 5)
        entry = QueueEntry(
            id=r["id"],
            customer_name=r["customer_name"],
            make=r["make"],
            model=r["model"],
            year=r["year"],
            service_name=service["name"] if service else r["service_id"],
            duration_minutes=duration,
            status=r["status"],
            bay=r.get("bay"),
            submitted_at=r["submitted_at"],
            remaining_minutes=remaining,
        )
        entries.append(entry)

    for r in active:
        service = by_service_id.get(r["service_id"])
        duration = service["duration_minutes"] if service else 0
        if r["status"] == "waiting":
            waiting_position += 1
            entry = next(e for e in entries if e.id == r["id"])
            entry.position_in_line = waiting_position
            entry.estimated_wait_minutes = minutes_ahead
        minutes_ahead += duration

    return QueueResponse(
        note=raw.get("_note", ""),
        generated_at=datetime.now(timezone.utc).isoformat(),
        entries=entries,
    )


@app.get("/vehicle-makes", response_model=MakesResponse)
def vehicle_makes(q: Optional[str] = None):
    """Real NHTSA-recognized passenger-car makes -- powers the Make field's
    suggestive search. `q` (optional) filters to makes containing that
    substring, case-insensitively, so the frontend can narrow the dropdown
    as the user types instead of always rendering all ~195."""
    try:
        makes = _fetch_vehicle_makes()
    except Exception as exc:  # noqa: BLE001 -- a real upstream failure, not our bug
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach NHTSA's vehicle-makes API: {type(exc).__name__}: {exc}",
        ) from exc

    if q:
        needle = q.strip().lower()
        makes = [m for m in makes if needle in m.lower()]
    return MakesResponse(makes=makes)


@app.get("/vehicle-models", response_model=ModelsResponse)
def vehicle_models(make: str, year: int):
    """Real NHTSA-recognized models for one make+year -- powers the Model
    field's suggestive search, narrowed to just that make+year (the year
    matters: NHTSA's own model list changes year to year)."""
    if not (MIN_MODEL_YEAR <= year <= MAX_MODEL_YEAR):
        raise HTTPException(
            status_code=422,
            detail=f"year must be between {MIN_MODEL_YEAR} and {MAX_MODEL_YEAR}",
        )
    try:
        models = _fetch_vehicle_models(make, year)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach NHTSA's vehicle-models API: {type(exc).__name__}: {exc}",
        ) from exc

    return ModelsResponse(make=make, year=year, models=models)


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    _require_loaded()

    query_vector = PIPELINE.transform([request.query])
    similarities = cosine_similarity(query_vector, DOC_VECTORS)[0]

    indices = list(range(len(DOCUMENTS)))
    if request.category is not None:
        indices = [
            i for i in indices if DOCUMENTS[i]["category"] == request.category
        ]
        if not indices:
            raise HTTPException(
                status_code=503,
                detail=f"no documents indexed for category {request.category!r}",
            )

    ranked = sorted(indices, key=lambda i: similarities[i], reverse=True)
    total_results = len(ranked)
    total_pages = max(1, -(-total_results // request.page_size))  # ceil division
    start = (request.page - 1) * request.page_size
    page_slice = ranked[start:start + request.page_size]

    results = [
        SearchResult(
            id=DOCUMENTS[i]["id"],
            name=DOCUMENTS[i]["name"],
            category=DOCUMENTS[i]["category"],
            description=DOCUMENTS[i]["description"],
            price_low=DOCUMENTS[i]["price_low"],
            price_high=DOCUMENTS[i]["price_high"],
            duration_minutes=DOCUMENTS[i]["duration_minutes"],
            score=float(similarities[i]),
        )
        for i in page_slice
    ]

    response = SearchResponse(
        query=request.query,
        page=request.page,
        page_size=request.page_size,
        total_results=total_results,
        total_pages=total_pages,
        category=request.category,
        results=results,
        make=request.make,
        model=request.model,
        year=request.year,
    )

    # Real feedback (2026-09-16): "ask for make and model and year, then ask
    # for issue, and if the issue matches official recall, show it to user."
    # Only runs when all three vehicle fields were given (enforced by
    # SearchRequest's own validator above).
    if request.make is not None:
        try:
            raw_recalls = _fetch_nhtsa_recalls(request.make, request.model, request.year)
        except Exception as exc:  # noqa: BLE001 -- NHTSA being down must not break /search
            response.recalls_error = f"Could not reach NHTSA's recall API: {type(exc).__name__}: {exc}"
        else:
            response.total_recalls_checked = len(raw_recalls)
            scored = []
            for raw in raw_recalls:
                recall_text = f"{raw.get('Component', '')}. {raw.get('Summary', '')}"
                recall_vector = PIPELINE.transform([recall_text])
                relevance = float(cosine_similarity(query_vector, recall_vector)[0][0])
                if relevance >= RECALL_RELEVANCE_THRESHOLD:
                    scored.append((relevance, raw))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            response.related_recalls = [_recall_to_info(raw, relevance) for relevance, raw in scored]

    return response
