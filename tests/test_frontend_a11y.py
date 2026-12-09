"""Static accessibility, DOM-safety, and WCAG contrast verification for static/."""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class _HtmlAudit(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.lang: str | None = None
        self.ids: set[str] = set()
        self.headings: list[int] = []
        self.labels_for: set[str] = set()
        self.controls: list[tuple[str, str | None]] = []
        self.sections: list[dict[str, str | None]] = []
        self.skip_hrefs: list[str | None] = []
        self.chat_log_attrs: dict[str, str | None] = {}
        self.table_caption = False
        self.th_scopes: list[str | None] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if el_id := attr_map.get("id"):
            self.ids.add(el_id)
        if tag == "html":
            self.lang = attr_map.get("lang")
        elif tag in {"h1", "h2", "h3", "h4"}:
            self.headings.append(int(tag[1]))
        elif tag == "label" and (target := attr_map.get("for")):
            self.labels_for.add(target)
        elif tag in {"input", "select", "textarea"}:
            self.controls.append((tag, attr_map.get("id")))
        elif tag == "section":
            self.sections.append(attr_map)
        elif tag == "a" and "skip-link" in (attr_map.get("class") or ""):
            self.skip_hrefs.append(attr_map.get("href"))
        elif tag == "caption":
            self.table_caption = True
        elif tag == "th":
            self.th_scopes.append(attr_map.get("scope"))
        if attr_map.get("id") == "chat-log":
            self.chat_log_attrs = attr_map


def _luminance(hex_color: str) -> float:
    channels = [int(hex_color[i : i + 2], 16) / 255.0 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(fg: str, bg: str) -> float:
    l1, l2 = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (l1 + 0.05) / (l2 + 0.05)


def test_html_landmarks_labels_and_keyboard_support() -> None:
    parser = _HtmlAudit()
    parser.feed((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    assert parser.lang == "en"
    assert parser.headings.count(1) == 1
    assert parser.skip_hrefs == ["#main"] and "main" in parser.ids
    assert parser.table_caption is True
    assert parser.th_scopes and all(scope == "col" for scope in parser.th_scopes)
    assert parser.chat_log_attrs.get("tabindex") == "0"
    assert parser.chat_log_attrs.get("aria-live") == "polite"

    for tag, control_id in parser.controls:
        assert control_id is not None and control_id in parser.labels_for, f"{tag} missing label"

    for sec in parser.sections:
        assert sec.get("aria-label") or sec.get("aria-labelledby"), f"Section missing accessible name: {sec}"


def test_js_has_no_xss_sinks_and_validates_map_urls() -> None:
    raw_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    code = re.sub(r"/\*[\s\S]*?\*/", "", raw_js)
    code = re.sub(r"^\s*//[^\n]*", "", code, flags=re.MULTILINE)
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in code
    assert 'startsWith("https://www.google.com/maps/")' in code
    assert 'rel: "noopener noreferrer"' in code


def test_css_wcag_aa_and_focus_contrast() -> None:
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    vars_map = dict(re.findall(r"(--[a-z0-9-]+):\s*(#[0-9a-fA-F]{6})", css))
    text_pairs = [
        (vars_map["--text"], vars_map["--surface"]),
        (vars_map["--text"], vars_map["--bg"]),
        (vars_map["--muted"], vars_map["--surface"]),
        (vars_map["--muted"], vars_map["--surface-2"]),
        (vars_map["--muted"], vars_map["--bg"]),
        (vars_map["--brand"], vars_map["--surface"]),
        (vars_map["--critical-fg"], vars_map["--critical-bg"]),
        (vars_map["--high-fg"], vars_map["--high-bg"]),
        (vars_map["--medium-fg"], vars_map["--medium-bg"]),
        (vars_map["--ok-fg"], vars_map["--ok-bg"]),
        ("#ffffff", "#0b5cad"),
        ("#ffffff", "#0b5375"),
        ("#ffffff", "#15803d"),
    ]
    for fg, bg in text_pairs:
        assert _contrast(fg, bg) >= 4.5, f"Contrast below AA 4.5:1 for {fg} on {bg}"

    # Non-text focus indicator contrast >= 3.0:1 on white surfaces and dark header.
    assert _contrast(vars_map["--brand-dark"], vars_map["--surface"]) >= 3.0
    assert _contrast(vars_map["--focus"], "#0b3d91") >= 3.0
