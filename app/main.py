"""FastAPI application: JSON API plus the accessible web UI."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__, assistant
from app.config import Settings, get_settings
from app.logging_config import configure_logging
from app.models import (
    ID_PATTERN,
    AssistantRequest,
    AssistantResponse,
    Facility,
    Forecast,
    Medicine,
    StockItem,
    StockUpdate,
    Transfer,
    TransferApproval,
    TransferRecord,
)
from app.security import (
    BodySizeLimitMiddleware,
    RateLimiter,
    RateLimitMiddleware,
    RequestContextMiddleware,
    SecurityHeadersMiddleware,
)
from app.store import InventoryStore, TransferRejectedError, UnknownEntityError

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

FacilityQuery = Annotated[str | None, Query(pattern=ID_PATTERN, description="Limit to one facility")]
FacilityPath = Annotated[str, PathParam(pattern=ID_PATTERN)]


def get_store(request: Request) -> InventoryStore:
    """The inventory store attached to this app instance."""
    store: InventoryStore = request.app.state.store
    return store


def get_today() -> date:
    """Today's date; overridden in tests for deterministic forecasts."""
    return date.today()


StoreDep = Annotated[InventoryStore, Depends(get_store)]
TodayDep = Annotated[date, Depends(get_today)]


def create_app(store: InventoryStore | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own store and settings."""
    settings = settings or get_settings()
    store = store or InventoryStore(review_period=settings.review_period_days)

    app = FastAPI(
        title="MedStock Sentinel",
        version=__version__,
        description="Predicts essential-medicine stockouts and recommends orders and transfers.",
    )
    # Starlette runs the last-added middleware first: context -> headers -> size -> rate limit.
    app.add_middleware(RateLimitMiddleware, limiter=RateLimiter(settings.rate_limit_per_minute))
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    app.state.store = store

    # HEAD is accepted too, so uptime monitors and link checkers see the page as live.
    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.api_route("/healthz", methods=["GET", "HEAD"], tags=["system"])
    def health() -> dict[str, object]:
        return {"status": "ok", "version": __version__, "ai": settings.gemini_enabled}

    @app.get("/api/facilities", response_model=list[Facility], tags=["data"])
    def list_facilities(s: StoreDep) -> list[Facility]:
        return list(s.facilities.values())

    @app.get("/api/medicines", response_model=list[Medicine], tags=["data"])
    def list_medicines(s: StoreDep) -> list[Medicine]:
        return list(s.medicines.values())

    @app.get("/api/forecast", response_model=list[Forecast], tags=["insights"])
    def forecast(s: StoreDep, today: TodayDep, facility_id: FacilityQuery = None) -> list[Forecast]:
        try:
            return s.forecasts(today, facility_id)
        except UnknownEntityError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc

    @app.get("/api/redistribution", response_model=list[Transfer], tags=["insights"])
    def redistribution(s: StoreDep, today: TodayDep, facility_id: FacilityQuery = None) -> list[Transfer]:
        try:
            return s.transfers(today, facility_id)
        except UnknownEntityError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc

    @app.post("/api/transfers/approve", response_model=TransferRecord, tags=["insights"])
    def approve_transfer(approval: TransferApproval, s: StoreDep, today: TodayDep) -> TransferRecord:
        # Demo authorisation by role. In production the officer would sign in
        # (e.g. Google Identity Platform) and the role would come from the token.
        if approval.role != "district_officer":
            raise HTTPException(status_code=403, detail="Only a district health officer can approve transfers.")
        try:
            record = s.approve_transfer(approval.transfer_id, approval.quantity, approval.approved_by, today)
        except TransferRejectedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        logger.info(
            "Transfer approved",
            extra={"transfer_id": record.transfer_id, "quantity": record.quantity},
        )
        return record

    @app.get("/api/transfers/approved", response_model=list[TransferRecord], tags=["insights"])
    def approved_transfers(s: StoreDep) -> list[TransferRecord]:
        return s.approved_transfers()

    @app.post("/api/facilities/{facility_id}/stock", response_model=StockItem, tags=["data"])
    def record_stock(facility_id: FacilityPath, update: StockUpdate, s: StoreDep) -> StockItem:
        try:
            return s.record(facility_id, update)
        except UnknownEntityError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc

    @app.post("/api/assistant", response_model=AssistantResponse, tags=["assistant"])
    async def ask(req: AssistantRequest, s: StoreDep, today: TodayDep) -> AssistantResponse:
        try:
            return await assistant.answer(req, s, settings, today)
        except assistant.ScopeError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except UnknownEntityError as exc:
            raise HTTPException(status_code=404, detail=str(exc.args[0])) from exc

    return app


configure_logging(project_id=get_settings().google_cloud_project)
app = create_app()
