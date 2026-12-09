import json
import logging
import sys

from app.logging_config import CloudLoggingFormatter, configure_logging, current_trace
from app.security import parse_trace

TRACE = "105445aa7843bc8bf206b12000100000"


def _record(msg: str = "hello", **extra: object) -> logging.LogRecord:
    rec = logging.makeLogRecord({"name": "t", "levelname": "WARNING", "levelno": 30, "msg": msg})
    for k, v in extra.items():
        setattr(rec, k, v)
    return rec


def test_formatter_emits_cloud_logging_json() -> None:
    line = json.loads(CloudLoggingFormatter().format(_record(status=200)))
    assert line["severity"] == "WARNING"
    assert line["message"] == "hello"
    assert line["status"] == 200
    assert "logging.googleapis.com/trace" not in line


def test_formatter_links_trace_when_project_known() -> None:
    token = current_trace.set(TRACE)
    try:
        line = json.loads(CloudLoggingFormatter("my-proj").format(_record()))
    finally:
        current_trace.reset(token)
    assert line["logging.googleapis.com/trace"] == f"projects/my-proj/traces/{TRACE}"


def test_formatter_includes_exception() -> None:
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        rec = _record(exc_info=sys.exc_info())
    assert "RuntimeError" in json.loads(CloudLoggingFormatter().format(rec))["exception"]


def test_configure_logging_installs_single_json_handler() -> None:
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        configure_logging(project_id="p")
        assert len(root.handlers) == 1
        assert isinstance(root.handlers[0].formatter, CloudLoggingFormatter)
    finally:
        root.handlers[:], _ = saved
        root.setLevel(saved[1])


def test_parse_trace_header() -> None:
    assert parse_trace(f"{TRACE}/1;o=1") == TRACE
    assert parse_trace("not-a-trace") is None
    assert parse_trace(None) is None
