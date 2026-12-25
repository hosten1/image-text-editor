"""
Tiny backend i18n helper.

The frontend stores the chosen UI language in a cookie (`lang=zh|en`).
Every request therefore carries the language automatically, so backend
error messages can be localized without changing any API contract.
"""

from flask import has_request_context, request


def current_lang() -> str:
    """Return 'zh' or 'en' for the current request (default 'zh')."""
    if not has_request_context():
        return "zh"
    lang = (
        request.cookies.get("lang")
        or request.args.get("lang")
        or request.headers.get("Accept-Language", "")
    )
    return "en" if lang.lower().startswith("en") else "zh"


def tr(zh: str, en: str) -> str:
    """Pick the Chinese or English text for the current request language."""
    return en if current_lang() == "en" else zh
