"""Structured JSON logging that Google Cloud Logging understands.

On Cloud Run, each line written to stdout as JSON becomes a structured log
entry: ``severity`` sets the log level, ``message`` is the summary, and
``logging.googleapis.com/trace`` groups the line with its request trace.
No client library or credentials are needed.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from datetime import UTC, datetime

# Trace id of the request being handled, set by RequestContextMiddleware.
current_trace: contextvars.ContextVar[str | None] = contextvars.ContextVar("current_trace", default=None)

_RESERVED = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


class CloudLoggingFormatter(logging.Formatter):
    """Format records as single-line JSON in the Cloud Logging structured format."""

    def __init__(self, project_id: str | None = None) -> None:
        super().__init__()
        self.project_id = project_id

    def format(self, record: logging.LogRecord) -> str:
        entry: dict[str, object] = {
            "severity": record.levelname,
            "message": record.getMessage(),
            "logger": record.name,
            "time": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
        }
        # Extra fields passed with logger.info(..., extra={...}).
        entry.update({k: v for k, v in vars(record).items() if k not in _RESERVED and not k.startswith("_")})
        trace = current_trace.get()
        if trace and self.project_id:
            entry["logging.googleapis.com/trace"] = f"projects/{self.project_id}/traces/{trace}"
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def configure_logging(level: int = logging.INFO, project_id: str | None = None) -> None:
    """Send all application logs to stdout as Cloud Logging JSON."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(CloudLoggingFormatter(project_id))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
