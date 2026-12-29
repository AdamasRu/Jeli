"""Konektor database Supabase (PostgREST) untuk backend FastAPI Jeli.

Menghubungkan pipeline 4 sub-agen AI dan mesin deterministik di backend Python
langsung ke database PostgreSQL Supabase yang sama dengan autentikasi frontend:
- `company_policies`  : sinkronisasi parameter 5 aturan deterministik
- `contracts`         : sinkronisasi status kontrak payung (mis. KPR-2026-09)
- `payment_runs`      : pencatatan batch Payment Run
- `invoices`          : pembaruan status tagihan (mis. HELD / PENDING)
- `incidents`         : sinkronisasi status kasus, closure gates, biaya token, & segel SHA-256
- `agent_traces`      : penyimpanan jejak langkah nyata 4 agen AI (PLAN, TOOL_CALL, OUTPUT)
- `actions_audit_log` : buku audit terpusat untuk aksi sistem, AI, dan manusia

Dirancang menggunakan pustaka standar Python (`urllib.request`) tanpa dependensi
tambahan, mendukung penerusan JWT `Authorization: Bearer <access_token>` dari
sesi Supabase Auth pengguna agar kompatibel penuh dengan Row-Level Security (RLS),
serta otomatis nonaktif (in-memory) saat environment variable Supabase dikosongkan
pada pengujian unit offline.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from backend.schemas import (
    CloseCaseResponse,
    ClosureGatesState,
    FrameworkContract,
    IncidentContext,
    InvestigateResponse,
    PolicyConfig,
    TraceItem,
)
from backend.tools import JeliDataStore


def get_supabase_credentials() -> Tuple[str, str, str]:
    """Ambil `(url, anon_or_publishable_key, service_role_key)` dari environment."""
    if os.getenv("JELI_DISABLE_SUPABASE", "").strip() in ("1", "true", "TRUE", "yes"):
        return "", "", ""
    url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    anon_key = os.getenv("SUPABASE_KEY", "").strip()
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    return url, anon_key, service_key


def is_supabase_configured() -> bool:
    """True jika `SUPABASE_URL` dan minimal satu key Supabase tersedia di env."""
    url, anon_key, service_key = get_supabase_credentials()
    return bool(url and (anon_key or service_key))


def extract_bearer_token(authorization: Optional[str]) -> Optional[str]:
    """Ekstrak JWT dari header `Authorization: Bearer <token>`."""
    if not authorization:
        return None
    raw = authorization.strip()
    if raw.lower().startswith("bearer "):
        token = raw[7:].strip()
        return token or None
    return None


def _build_headers(
    access_token: Optional[str] = None,
    prefer: Optional[str] = None,
) -> Dict[str, str]:
    """Bangun header PostgREST Supabase dengan dukungan RLS user JWT / service key."""
    _, anon_key, service_key = get_supabase_credentials()
    api_key = service_key or anon_key
    bearer = service_key or (access_token or "").strip() or anon_key

    headers: Dict[str, str] = {
        "apikey": api_key,
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    if bearer and bearer.count(".") == 2:
        # Format JWT standar (user session access_token atau JWT anon/service key)
        headers["Authorization"] = f"Bearer {bearer}"
    if prefer:
        headers["Prefer"] = prefer
    return headers


def _rest_request(
    method: str,
    table_and_query: str,
    payload: Optional[Any] = None,
    access_token: Optional[str] = None,
    prefer: Optional[str] = None,
    timeout: float = 4.5,
) -> Tuple[int, Any]:
    """Kirim request HTTP ke endpoint `/rest/v1/{table_and_query}` Supabase."""
    url, _, _ = get_supabase_credentials()
    if not url or not is_supabase_configured():
        return 0, None

    endpoint = f"{url}/rest/v1/{table_and_query.lstrip('/')}"
    data_bytes = (
        json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if payload is not None
        else None
    )
    req = urllib.request.Request(
        endpoint,
        data=data_bytes,
        headers=_build_headers(access_token=access_token, prefer=prefer),
        method=method.upper(),
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            raw = resp.read().decode("utf-8", errors="replace").strip()
            if not raw:
                return status, None
            try:
                return status, json.loads(raw)
            except json.JSONDecodeError:
                return status, raw
    except urllib.error.HTTPError as exc:
        raw_err = ""
        try:
            raw_err = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        try:
            parsed_err = json.loads(raw_err) if raw_err else {"message": str(exc)}
        except json.JSONDecodeError:
            parsed_err = {"message": raw_err or str(exc)}
        return int(exc.code), parsed_err
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return 0, {"error": str(exc)}


def get_supabase_status(
    access_token: Optional[str] = None,
    probe: bool = False,
) -> Dict[str, Any]:
    """Laporkan status konfigurasi (dan konektivitas opsional) database Supabase."""
    url, anon_key, service_key = get_supabase_credentials()
    configured = bool(url and (anon_key or service_key))
    info: Dict[str, Any] = {
        "configured": configured,
        "url": url or None,
        "has_publishable_key": bool(anon_key),
        "has_service_role_key": bool(service_key),
        "has_user_jwt": bool(access_token),
    }
    if probe and configured:
        status, data = _rest_request(
            "GET",
            "company_policies?select=company_id,approval_limit&limit=1",
            access_token=access_token,
            timeout=3.5,
        )
        info["reachable"] = 200 <= status < 300
        info["http_status"] = status
        if 200 <= status < 300 and isinstance(data, list):
            info["policies_visible"] = len(data)
    return info


def sync_policy_and_contracts_from_supabase(
    store: JeliDataStore,
    company_id: str = "COMP-NLD-01",
    access_token: Optional[str] = None,
) -> Dict[str, Any]:
    """Tarik `company_policies` & `contracts` dari Supabase ke `JeliDataStore`."""
    if not is_supabase_configured():
        return {"synced": False, "reason": "supabase_not_configured"}

    cid_q = urllib.parse.quote(company_id, safe="")
    pol_status, pol_data = _rest_request(
        "GET",
        f"company_policies?company_id=eq.{cid_q}&select=*&limit=1",
        access_token=access_token,
    )
    ctr_status, ctr_data = _rest_request(
        "GET",
        f"contracts?company_id=eq.{cid_q}&select=*",
        access_token=access_token,
    )
    # Kompatibilitas sebelum migrasi multi-tenant dijalankan (tabel contracts belum punya kolom company_id)
    if ctr_status == 400 and company_id == "COMP-NLD-01":
        ctr_status, ctr_data = _rest_request(
            "GET",
            "contracts?select=*",
            access_token=access_token,
        )

    pol_synced = False
    ctr_synced = False

    if 200 <= pol_status < 300 and isinstance(pol_data, list) and pol_data:
        row = pol_data[0]
        store.policy = PolicyConfig(
            company_id=str(row.get("company_id") or company_id),
            approval_limit=max(1, int(row.get("approval_limit") or 50_000_000)),
            near_threshold_pct=float(row.get("split_pct") or 85.0),
            bank_cooling_off_days=max(0, int(row.get("cool_days") or 14)),
            approval_velocity_minutes=max(0, int(row.get("vel_min") or 45)),
            new_supplier_days=max(0, int(row.get("new_supplier_days") or 30)),
            gr_tolerance=max(0, int(row.get("shortfall_tolerance") or 0)),
        )
        pol_synced = True

    if 200 <= ctr_status < 300 and isinstance(ctr_data, list):
        mapped_contracts: List[FrameworkContract] = []
        for row in ctr_data:
            code = str(
                row.get("contract_code") or row.get("contract_id") or "KPR-2026-09"
            )
            vendor = str(
                row.get("vendor_name")
                or row.get("supplier_name")
                or "PT Mitra Kemasan Sejahtera"
            )
            raw_status = str(row.get("status") or "ACTIVE").upper()
            norm_status = "ACTIVE" if raw_status == "ACTIVE" else "INACTIVE"
            mapped_contracts.append(
                FrameworkContract(
                    contract_id=code,
                    company_id=str(row.get("company_id") or company_id),
                    vendor_name=vendor,
                    status=norm_status,
                    valid_until=str(row.get("valid_until") or "2026-12-31"),
                    description=str(
                        row.get("description")
                        or "Kontrak Payung Pengiriman Kemasan Karton Mingguan"
                    ),
                )
            )
        # Set daftar kontrak termasuk [] agar kontrak tenant lain tidak bocor
        store.contracts = mapped_contracts
        ctr_synced = True

    return {
        "synced": pol_synced or ctr_synced,
        "policy_synced": pol_synced,
        "contracts_synced": ctr_synced,
        "policy": store.policy.model_dump(),
        "contracts": [c.model_dump() for c in store.contracts],
    }


def _map_step_type(action_type: str, fallback_output: bool = False) -> str:
    if action_type == "PLAN":
        return "PLAN"
    if action_type == "TOOL_CALL":
        return "OUTPUT" if fallback_output else "TOOL_CALL"
    return "OUTPUT"


def _insert_traces_to_supabase(
    incident_id: str,
    traces: List[TraceItem],
    access_token: Optional[str] = None,
) -> bool:
    """Simpan daftar TraceItem agen AI ke tabel `agent_traces` di Supabase."""
    if not is_supabase_configured() or not traces:
        return False

    def _rows(use_output_fallback: bool) -> List[Dict[str, Any]]:
        return [
            {
                "incident_id": incident_id,
                "agent_name": t.agent,
                "model_name": t.model or "deterministic-engine",
                "step_type": _map_step_type(t.action_type, fallback_output=use_output_fallback),
                "tool_name": t.tool_name or t.action_type.lower(),
                "summary": t.message,
                "payload_json": {
                    "timestamp": t.timestamp,
                    "action_type": t.action_type,
                    "tool_args": t.tool_args,
                    "tool_result_summary": t.tool_result_summary,
                },
            }
            for t in traces
        ]

    status, _ = _rest_request(
        "POST",
        "agent_traces",
        payload=_rows(use_output_fallback=False),
        access_token=access_token,
        prefer="return=minimal",
    )
    if 200 <= status < 300:
        return True
    if status == 400:
        # Jika tabel Supabase memiliki CHECK constraint step_type IN ('PLAN', 'OUTPUT')
        retry_status, _ = _rest_request(
            "POST",
            "agent_traces",
            payload=_rows(use_output_fallback=True),
            access_token=access_token,
            prefer="return=minimal",
        )
        return 200 <= retry_status < 300
    return False


def _insert_audit_log_to_supabase(
    incident_id: str,
    action_code: str,
    action_label: str,
    status_label: str,
    notes: str,
    actor_user_id: Optional[str] = None,
    actor_role: Optional[str] = None,
    access_token: Optional[str] = None,
) -> bool:
    """Catat satu entri ke tabel `actions_audit_log` di Supabase."""
    if not is_supabase_configured():
        return False

    payload: Dict[str, Any] = {
        "incident_id": incident_id,
        "action_code": action_code,
        "action_label": action_label,
        "status": status_label,
        "actor_role": actor_role or "AI_ORCHESTRATOR",
        "notes": notes,
    }
    if actor_user_id and len(actor_user_id.strip()) >= 32:
        payload["actor_user_id"] = actor_user_id.strip()

    code, _ = _rest_request(
        "POST",
        "actions_audit_log",
        payload=payload,
        access_token=access_token,
        prefer="return=minimal",
    )
    return 200 <= code < 300


def persist_screening_to_supabase(
    result: Dict[str, Any],
    access_token: Optional[str] = None,
    actor_user_id: Optional[str] = None,
    actor_role: Optional[str] = None,
    company_id: Optional[str] = None,
) -> bool:
    """Sinkronkan hasil pemindaian batch baru (CSV/JSON) ke Supabase bila diizinkan RLS."""
    if not is_supabase_configured():
        return False

    run_id = str(result.get("run_id") or "PR-LIVE-UI")
    cid = (company_id or "").strip() or "COMP-NLD-01"
    incidents: List[IncidentContext] = list(result.get("incidents") or [])
    ok_any = False

    # Upsert payment_runs ringan (abaikan bila skema kolom berbeda atau dibatasi RLS)
    pr_status, _ = _rest_request(
        "POST",
        "payment_runs?on_conflict=id",
        payload={
            "id": run_id,
            "company_id": cid,
            "total_invoices": len(result.get("invoices") or []),
            "total_amount": int(result.get("total_amount") or 0),
        },
        access_token=access_token,
        prefer="resolution=merge-duplicates,return=minimal",
    )
    if 200 <= pr_status < 300:
        ok_any = True

    for inc in incidents:
        inc_q = urllib.parse.quote(inc.incident_id, safe="")
        patch_status, _ = _rest_request(
            "PATCH",
            f"incidents?id=eq.{inc_q}",
            payload={
                "status": "OPEN",
                "gates_json": {
                    "hold": False,
                    "call": False,
                    "gr": False,
                    "terima": False,
                },
                "closure_hash_sha256": None,
                "token_cost_idr": 0,
            },
            access_token=access_token,
            prefer="return=minimal",
        )
        if 200 <= patch_status < 300:
            ok_any = True

        logged = _insert_audit_log_to_supabase(
            incident_id=inc.incident_id,
            action_code="PRE_SCREENING",
            action_label=f"Screening Deterministik ({run_id})",
            status_label="COMPLETED",
            notes=(
                f"Batch {run_id}: klaster {inc.incident_id} ({len(inc.invoices)} invoice, "
                f"eksposur Rp{inc.exposure_total:,}, {inc.failed_count} aturan gagal)."
            ).replace(",", "."),
            actor_user_id=actor_user_id,
            actor_role=actor_role or "RULE_ENGINE",
            access_token=access_token,
        )
        ok_any = ok_any or logged

    return ok_any


def persist_investigation_to_supabase(
    incident: IncidentContext,
    inv_resp: InvestigateResponse,
    access_token: Optional[str] = None,
    actor_user_id: Optional[str] = None,
    actor_role: Optional[str] = None,
) -> bool:
    """Simpan hasil nyata pipeline 3 agen (Investigator, Challenger, Resolver) ke Supabase."""
    if not is_supabase_configured():
        return False

    inc_q = urllib.parse.quote(incident.incident_id, safe="")
    upd_status, _ = _rest_request(
        "PATCH",
        f"incidents?id=eq.{inc_q}",
        payload={
            "status": "PENDING_APPROVAL",
            "token_cost_idr": 1210,
        },
        access_token=access_token,
        prefer="return=minimal",
    )
    traces_ok = _insert_traces_to_supabase(
        incident_id=incident.incident_id,
        traces=inv_resp.all_traces,
        access_token=access_token,
    )
    audit_ok = _insert_audit_log_to_supabase(
        incident_id=incident.incident_id,
        action_code="AI_INVESTIGATION",
        action_label="Investigasi Live 3 Agen AI (Backend)",
        status_label="COMPLETED",
        notes=(
            f"Risk={inv_resp.investigator.risk_level} | "
            f"Challenger ({inv_resp.challenger.model_used})={inv_resp.challenger.verdict} | "
            f"Resolver: {len(inv_resp.resolver.recommended_actions)} rekomendasi (Dana AI: Rp0)."
        ),
        actor_user_id=actor_user_id,
        actor_role=actor_role or "AI_ORCHESTRATOR",
        access_token=access_token,
    )
    return (200 <= upd_status < 300) or traces_ok or audit_ok


def persist_close_to_supabase(
    incident: IncidentContext,
    close_resp: CloseCaseResponse,
    gates: ClosureGatesState,
    access_token: Optional[str] = None,
    actor_user_id: Optional[str] = None,
    actor_role: Optional[str] = None,
) -> bool:
    """Simpan hasil Agen 4 (Verifier) beserta segel SHA-256 ke Supabase."""
    if not is_supabase_configured():
        return False

    inc_q = urllib.parse.quote(incident.incident_id, safe="")
    is_closed = close_resp.status == "CLOSED" and bool(close_resp.verifier.sha256_seal)
    gates_dict = {
        "hold": bool(gates.hold),
        "call": bool(gates.call),
        "gr": bool(gates.gr),
        "terima": bool(gates.terima),
    }

    upd_status = 0
    if is_closed:
        upd_status, _ = _rest_request(
            "PATCH",
            f"incidents?id=eq.{inc_q}",
            payload={
                "status": "CLOSED",
                "gates_json": gates_dict,
                "closure_hash_sha256": close_resp.verifier.sha256_seal,
                "token_cost_idr": 1390,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
            access_token=access_token,
            prefer="return=minimal",
        )
        if upd_status == 400:
            # Fallback bila tabel incidents tidak memiliki kolom updated_at
            upd_status, _ = _rest_request(
                "PATCH",
                f"incidents?id=eq.{inc_q}",
                payload={
                    "status": "CLOSED",
                    "gates_json": gates_dict,
                    "closure_hash_sha256": close_resp.verifier.sha256_seal,
                    "token_cost_idr": 1390,
                },
                access_token=access_token,
                prefer="return=minimal",
            )

    traces_ok = _insert_traces_to_supabase(
        incident_id=incident.incident_id,
        traces=close_resp.all_traces,
        access_token=access_token,
    )
    audit_ok = _insert_audit_log_to_supabase(
        incident_id=incident.incident_id,
        action_code="CLOSE_CASE" if is_closed else "CLOSE_REJECTED",
        action_label=(
            "Penutupan Kasus + Segel SHA-256 (Verifier Backend)"
            if is_closed
            else "evaluate_closure_gates() (Verifier Backend)"
        ),
        status_label="COMPLETED" if is_closed else "REJECTED",
        notes=close_resp.verifier.summary,
        actor_user_id=actor_user_id,
        actor_role=actor_role or close_resp.verifier.closed_by_role,
        access_token=access_token,
    )
    return (200 <= upd_status < 300) or traces_ok or audit_ok
