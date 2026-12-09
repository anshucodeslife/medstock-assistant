"""FastAPI application: JSON API plus the accessible web UI."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, FastAPI, Header, Query, Request
from fastapi import Path as PathParam
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app import __version__, assistant
from app.auth import AuthError, ForbiddenError, SessionClaims, SessionManager, extract_bearer
from app.config import Settings, get_settings
from app.logging_config import configure_logging
from app.models import (
    ID_PATTERN,
    AssistantRequest,
    AssistantResponse,
    Facility,
    Forecast,
    Medicine,
    SessionRequest,
    SessionResponse,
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

router = APIRouter()


def get_store(request: Request) -> InventoryStore:
    """The inventory store attached to this app instance."""
    store: InventoryStore = request.app.state.store
    return store


def get_settings_dep(request: Request) -> Settings:
    """Application settings attached to this app instance."""
    settings: Settings = request.app.state.settings
    return settings


def get_sessions(request: Request) -> SessionManager:
    """Signed session-token manager attached to this app instance."""
    sessions: SessionManager = request.app.state.sessions
    return sessions


def get_http_client(request: Request) -> httpx.AsyncClient | None:
    """Shared async HTTP client managed by the app lifespan."""
    client: httpx.AsyncClient | None = getattr(request.app.state, "http_client", None)
    return client


def get_today() -> date:
    """Today's date; overridden in tests for deterministic forecasts."""
    return date.today()


def require_session(
    sessions: Annotated[SessionManager, Depends(get_sessions)],
    authorization: Annotated[str | None, Header()] = None,
) -> SessionClaims:
    """Extract and verify the caller's signed Bearer session token."""
    return sessions.verify(extract_bearer(authorization))


StoreDep = Annotated[InventoryStore, Depends(get_store)]
SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
SessionsDep = Annotated[SessionManager, Depends(get_sessions)]
HttpClientDep = Annotated[httpx.AsyncClient | None, Depends(get_http_client)]
SessionDep = Annotated[SessionClaims, Depends(require_session)]
TodayDep = Annotated[date, Depends(get_today)]


def _error(status_code: int, detail: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": detail})


def register_error_handlers(app: FastAPI) -> None:
    """Map domain and auth errors to HTTP responses in one place instead of in every route."""

    @app.exception_handler(AuthError)
    async def unauthorized(_: Request, exc: AuthError) -> JSONResponse:
        return JSONResponse(
            status_code=401,
            content={"detail": str(exc)},
            headers={"WWW-Authenticate": "Bearer"},
        )

    @app.exception_handler(ForbiddenError)
    async def forbidden(_: Request, exc: ForbiddenError) -> JSONResponse:
        return _error(403, str(exc))

    @app.exception_handler(UnknownEntityError)
    async def unknown_entity(_: Request, exc: UnknownEntityError) -> JSONResponse:
        return _error(404, str(exc.args[0]))

    @app.exception_handler(TransferRejectedError)
    async def transfer_rejected(_: Request, exc: TransferRejectedError) -> JSONResponse:
        return _error(409, str(exc))

    @app.exception_handler(assistant.ScopeError)
    async def out_of_scope(_: Request, exc: assistant.ScopeError) -> JSONResponse:
        return _error(422, str(exc))


# HEAD is accepted too, so uptime monitors and link checkers see the page as live.
@router.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def index() -> FileResponse:
    """Serve the single-page web UI."""
    return FileResponse(STATIC_DIR / "index.html")


@router.api_route("/healthz", methods=["GET", "HEAD"], tags=["system"])
def health(settings: SettingsDep) -> dict[str, object]:
    """Liveness probe; also reports whether Gemini is configured."""
    return {"status": "ok", "version": __version__, "ai": settings.gemini_enabled}


@router.post("/api/auth/session", response_model=SessionResponse, tags=["auth"])
def create_session(req: SessionRequest, s: StoreDep, sessions: SessionsDep, settings: SettingsDep) -> SessionResponse:
    """Issue a signed HMAC session token bound to the validated role and facility."""
    if req.facility_id is not None:
        s.require_facility(req.facility_id)
    elif req.role != "district_officer":
        raise assistant.ScopeError("Please select your facility for this role.")
    token = sessions.issue(req.role, req.facility_id)
    return SessionResponse(token=token, role=req.role, facility_id=req.facility_id, expires_in=settings.session_ttl_s)


@router.get("/api/facilities", response_model=list[Facility], tags=["data"])
def list_facilities(s: StoreDep) -> list[Facility]:
    """All facilities in the district."""
    return list(s.facilities.values())


@router.get("/api/medicines", response_model=list[Medicine], tags=["data"])
def list_medicines(s: StoreDep) -> list[Medicine]:
    """The essential-medicine catalogue."""
    return list(s.medicines.values())


@router.get("/api/forecast", response_model=list[Forecast], tags=["insights"])
def forecast(s: StoreDep, today: TodayDep, facility_id: FacilityQuery = None) -> list[Forecast]:
    """Stockout and expiry forecast per medicine, most urgent first."""
    return s.forecasts(today, facility_id)


@router.get("/api/redistribution", response_model=list[Transfer], tags=["insights"])
def redistribution(s: StoreDep, today: TodayDep, facility_id: FacilityQuery = None) -> list[Transfer]:
    """Proposed transfers from surplus or expiring stock to at-risk facilities."""
    return s.transfers(today, facility_id)


@router.post("/api/transfers/approve", response_model=TransferRecord, tags=["insights"])
def approve_transfer(
    approval: TransferApproval,
    session: SessionDep,
    s: StoreDep,
    today: TodayDep,
) -> TransferRecord:
    """Approve a proposed transfer and move the stock (district officer token required)."""
    if session.role != "district_officer":
        raise ForbiddenError("Only a district health officer can approve transfers.")
    record = s.approve_transfer(approval.transfer_id, approval.quantity, approval.approved_by, today)
    logger.info("Transfer approved", extra={"transfer_id": record.transfer_id, "quantity": record.quantity})
    return record


@router.get("/api/transfers/approved", response_model=list[TransferRecord], tags=["insights"])
def approved_transfers(s: StoreDep) -> list[TransferRecord]:
    """Audit log of approved transfers."""
    return s.approved_transfers()


@router.post("/api/facilities/{facility_id}/stock", response_model=StockItem, tags=["data"])
def record_stock(facility_id: FacilityPath, update: StockUpdate, session: SessionDep, s: StoreDep) -> StockItem:
    """Record a stock count and today's consumption for one medicine."""
    if session.role == "health_worker":
        raise ForbiddenError("Community health workers have read-only access to the stock register.")
    if session.role == "pharmacist" and session.facility_id != facility_id:
        raise ForbiddenError("You can only update stock for your assigned facility.")
    return s.record(facility_id, update)


@router.post("/api/assistant", response_model=AssistantResponse, tags=["assistant"])
async def ask(
    req: AssistantRequest,
    s: StoreDep,
    settings: SettingsDep,
    today: TodayDep,
    client: HttpClientDep,
) -> AssistantResponse:
    """Answer a question about the inventory, grounded in computed facts."""
    return await assistant.answer(req, s, settings, today, client=client)


def create_app(store: InventoryStore | None = None, settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own store and settings."""
    cfg = settings or get_settings()
    inv_store = store or InventoryStore(review_period=cfg.review_period_days)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        async with httpx.AsyncClient(timeout=cfg.gemini_timeout_s) as client:
            application.state.http_client = client
            yield

    app = FastAPI(
        title="MedStock Sentinel",
        version=__version__,
        description="Predicts essential-medicine stockouts and recommends orders and transfers.",
        docs_url="/docs" if cfg.enable_docs else None,
        redoc_url="/redoc" if cfg.enable_docs else None,
        openapi_url="/openapi.json" if cfg.enable_docs else None,
        lifespan=lifespan,
    )
    app.state.store = inv_store
    app.state.settings = cfg
    app.state.sessions = SessionManager(cfg.auth_secret, cfg.session_ttl_s)

    # Pure ASGI middlewares run outer-to-inner: context -> headers -> size -> rate/origin.
    app.add_middleware(
        RateLimitMiddleware,
        limiter=RateLimiter(cfg.rate_limit_per_minute),
        trust_proxy_headers=cfg.trust_proxy_headers,
    )
    app.add_middleware(BodySizeLimitMiddleware, max_bytes=cfg.max_body_bytes)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestContextMiddleware)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    app.include_router(router)
    register_error_handlers(app)
    return app


configure_logging(project_id=get_settings().google_cloud_project)
app = create_app()
