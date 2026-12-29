"""Helper panggilan Gemini dengan pemisahan API key per sub-agen, failover, & retry.

Mendukung:
1. API key khusus per sub-agen (`INVESTIGATOR_API_KEY`, `RESOLVER_API_KEY`, `VERIFIER_API_KEY`)
   agar kuota free tier RPM/RPD tidak saling berebut bila memakai akun Google berbeda.
2. Fallback otomatis ke `GEMINI_API_KEY`, `GEMINI_API_KEY_BACKUP`, `GEMINI_API_KEYS` (dipisah koma),
   serta key milik sub-agen Gemini lain jika key utama kena `429`/`503`/`401`/`403`/kuota habis.
3. Auto-retry singkat & fallback model cadangan (`gemini-3.5-flash`, `gemini-3.1-flash-lite`).
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

BACKUP_GEMINI_MODELS: Tuple[str, ...] = (
    "gemini-3.5-flash",
    "gemini-3.1-flash-lite",
)

_PER_AGENT_KEY_VARS: Tuple[str, ...] = (
    "INVESTIGATOR_API_KEY",
    "RESOLVER_API_KEY",
    "VERIFIER_API_KEY",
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

_FAILOVER_MARKERS = (
    *_RETRYABLE_MARKERS,
    "QUOTA",
    "401",
    "403",
    "API_KEY_INVALID",
    "PERMISSION_DENIED",
    "INVALID API KEY",
)

_NOT_FOUND_MARKERS = (
    "404",
    "NOT_FOUND",
    "NO LONGER AVAILABLE",
)


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(m in msg for m in _RETRYABLE_MARKERS)


def _is_key_failover_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(m in msg for m in _FAILOVER_MARKERS)


def _is_not_found_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(m in msg for m in _NOT_FOUND_MARKERS)


def _append_unique(target: List[str], value: str) -> None:
    cleaned = value.strip()
    if cleaned and cleaned not in target:
        target.append(cleaned)


def resolve_gemini_api_keys(primary_env_var: str = "") -> List[str]:
    """Kumpulkan daftar API key Gemini unik sesuai urutan prioritas untuk sub-agen."""
    keys: List[str] = []
    if primary_env_var:
        _append_unique(keys, os.getenv(primary_env_var, ""))
    _append_unique(keys, os.getenv("GEMINI_API_KEY", ""))
    _append_unique(keys, os.getenv("GEMINI_API_KEY_BACKUP", ""))
    for raw in os.getenv("GEMINI_API_KEYS", "").split(","):
        _append_unique(keys, raw)
    for var in _PER_AGENT_KEY_VARS:
        if var != primary_env_var:
            _append_unique(keys, os.getenv(var, ""))
    return keys


def _try_parse_json_dict(candidate: str) -> Optional[Dict[str, Any]]:
    """Coba parse satu kandidat string menjadi dict JSON, termasuk perbaikan trailing comma."""
    cleaned = candidate.strip()
    if not cleaned:
        return None
    attempts = [
        cleaned,
        re.sub(r",(\s*[}\]])", r"\1", cleaned),
    ]
    for text in attempts:
        try:
            obj = json.loads(text, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
        decoder = json.JSONDecoder(strict=False)
        idx = text.find("{")
        while idx != -1:
            try:
                obj, _ = decoder.raw_decode(text[idx:])
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                pass
            idx = text.find("{", idx + 1)
    return None


def extract_json_object(text: str, agent_label: str = "LLM") -> Dict[str, Any]:
    """Ekstrak objek JSON pertama dari respons teks LLM secara toleran.

    Menangani fenced code block (` ```json ... ``` `), teks pengantar/penutup,
    trailing comma (mis. `, ]` atau `, }`), serta control character ringan.
    """
    cleaned = str(text or "").strip()
    if not cleaned:
        raise ValueError(f"Respons {agent_label} kosong.")

    # 1. Cek semua fenced code block terlebih dahulu
    for m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL | re.IGNORECASE):
        parsed = _try_parse_json_dict(m.group(1))
        if parsed is not None:
            return parsed

    # 2. Coba substring dari '{' pertama ke '}' terakhir
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        parsed = _try_parse_json_dict(cleaned[start : end + 1])
        if parsed is not None:
            return parsed

    # 3. Coba pindai langsung seluruh teks
    parsed = _try_parse_json_dict(cleaned)
    if parsed is not None:
        return parsed

    raise ValueError(f"Respons {agent_label} tidak mengandung objek JSON valid.")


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


def call_gemini_with_key_failover(
    genai_mod: Any,
    api_keys: List[str],
    primary_model: str,
    contents: Any,
    config: Any,
    max_retries_primary: int = 1,
    backup_models: Tuple[str, ...] = BACKUP_GEMINI_MODELS,
    clients_cache: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, str]:
    """Panggil Gemini melintasi beberapa API key (beda akun) dengan failover otomatis.

    Jika key pertama kena 429/kuota/503/401/403, otomatis berpindah ke key berikutnya.
    """
    if not api_keys:
        raise ValueError("Tidak ada GEMINI_API_KEY yang tersedia.")

    cache = clients_cache if clients_cache is not None else {}
    retries = max_retries_primary if len(api_keys) > 1 else max(2, max_retries_primary)
    last_exc: Exception | None = None

    for idx, key in enumerate(api_keys):
        client = cache.get(key)
        if client is None:
            client = genai_mod.Client(api_key=key)
            cache[key] = client
        try:
            return call_gemini_with_retry(
                client=client,
                primary_model=primary_model,
                contents=contents,
                config=config,
                max_retries_primary=retries,
                backup_models=backup_models,
            )
        except Exception as exc:
            last_exc = exc
            if _is_key_failover_error(exc) and idx + 1 < len(api_keys):
                continue
            raise

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Gagal memanggil seluruh API key Gemini.")
