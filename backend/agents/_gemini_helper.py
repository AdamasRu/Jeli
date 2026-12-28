"""Helper panggilan Gemini dengan auto-retry error sementara & model cadangan.

Menangani lonjakan trafik sesaat (`503 UNAVAILABLE`, `429 RESOURCE_EXHAUSTED`,
`overloaded`) dan error `404 NOT_FOUND` dengan mencoba ulang model utama
sebelum beralih ke model Gemini Flash cadangan.
"""

from __future__ import annotations

import time
from typing import Any, List, Tuple

BACKUP_GEMINI_MODELS: Tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
)

_RETRYABLE_MARKERS = (
    "503",
    "UNAVAILABLE",
    "429",
    "RESOURCE_EXHAUSTED",
    "OVERLOADED",
    "HIGH DEMAND",
    "TRY AGAIN LATER",
)

_NOT_FOUND_MARKERS = (
    "404",
    "NOT_FOUND",
    "NO LONGER AVAILABLE",
)


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(m in msg for m in _RETRYABLE_MARKERS)


def _is_not_found_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(m in msg for m in _NOT_FOUND_MARKERS)


def call_gemini_with_retry(
    client: Any,
    primary_model: str,
    contents: Any,
    config: Any,
    max_retries_primary: int = 2,
    backup_models: Tuple[str, ...] = BACKUP_GEMINI_MODELS,
) -> Tuple[Any, str]:
    """Panggil `client.models.generate_content` dengan retry & fallback model Gemini.

    Mengembalikan tuple `(response, actual_model_used)`.
    """
    last_exc: Exception | None = None

    # 1. Coba model utama (dengan retry singkat untuk 503/429 sementara)
    for attempt in range(max_retries_primary + 1):
        try:
            resp = client.models.generate_content(
                model=primary_model,
                contents=contents,
                config=config,
            )
            return resp, primary_model
        except Exception as exc:
            last_exc = exc
            if _is_not_found_error(exc):
                break
            if _is_transient_error(exc) and attempt < max_retries_primary:
                time.sleep(1.5 * (attempt + 1))
                continue
            if not _is_transient_error(exc):
                raise
            break

    # 2. Coba model Gemini cadangan jika model utama 503/429/404
    candidates: List[str] = [m for m in backup_models if m and m != primary_model]
    for backup in candidates:
        try:
            resp = client.models.generate_content(
                model=backup,
                contents=contents,
                config=config,
            )
            return resp, backup
        except Exception as exc:
            last_exc = exc
            if _is_transient_error(exc) or _is_not_found_error(exc):
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gagal memanggil Gemini API tanpa detail error.")
