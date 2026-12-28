"""Agen 4 — Verifier / Verification Agent (PIC: Adrian).

Memastikan seluruh 4 tahap verifikasi manusia (closure gates: `hold`, `call`,
`gr`, `terima`) telah lolos sebelum mengirim notifikasi webhook audit dan
mengunci penutupan kasus dengan segel digital SHA-256.

Tool yang diikat (`VERIFIER_TOOLS`):
- `evaluate_closure_gates(incident_id)`
- `send_audit_webhook(incident_id, summary, webhook_url="")`
- `seal_case_sha256(incident_id, closed_by_name, closed_by_role)`

Environment variable yang didukung:
- `GEMINI_API_KEY` — API key Google AI Studio
- `VERIFIER_MODEL` — default `gemini-3.5-flash-lite`
- `AUDIT_WEBHOOK_URL` — opsional, jika kosong maka dicatat ke log audit lokal
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from backend.agents._gemini_helper import (
    call_gemini_with_key_failover,
    resolve_gemini_api_keys,
)
from backend.schemas import (
    TraceItem,
    VerifierInput,
    VerifierOutput,
)
from backend.tools import (
    evaluate_closure_gates,
    get_store,
    make_trace,
    seal_case_sha256,
    send_audit_webhook,
)

AGENT_NAME = "Verification Agent"
DEFAULT_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "fallback-rule-engine"

_SYSTEM_PROMPT = """Kamu adalah Verification Agent (Agen Verifikasi Akhir) dalam sistem audit Jeli.
Tugasmu adalah menyusun ringkasan audit penutupan kasus yang singkat, jelas, dan objektif
dalam bahasa Indonesia berdasarkan hasil validasi closure gates dan segel SHA-256 yang
SUDAH dieksekusi oleh sistem deterministik.

Aturan ketat:
- Jangan mengarang hash SHA-256, status gate, atau hasil webhook.
- Sebutkan status akhir (CLOSED atau REJECTED_INCOMPLETE_GATES), jumlah gate selesai (X/4),
  dan jika ditolak sebutkan gate mana yang belum selesai.
- Maksimal 2-3 kalimat.
"""


def _sync_gates_to_store(input_data: VerifierInput) -> None:
    """Pastikan `JeliDataStore` memiliki state insiden & gates terbaru sebelum tool dipanggil."""
    store = get_store()
    inc_id = input_data.incident.incident_id
    if inc_id in store.incidents:
        store.incidents[inc_id] = store.incidents[inc_id].model_copy(
            update={"gates": input_data.gates.model_copy()}
        )
    else:
        store.incidents[inc_id] = input_data.incident.model_copy(
            update={"gates": input_data.gates.model_copy()}
        )


def _generate_summary_with_gemini(
    payload: Dict[str, Any],
    model_name: str,
) -> Optional[str]:
    """Opsional: susun narasi penutupan kasus menggunakan Gemini jika API key tersedia."""
    api_keys = resolve_gemini_api_keys("VERIFIER_API_KEY")
    if not api_keys:
        return None
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore
    except ImportError:
        return None

    try:
        response, _used_model = call_gemini_with_key_failover(
            genai_mod=genai,
            api_keys=api_keys,
            primary_model=model_name,
            contents=(
                "Ringkas hasil verifikasi penutupan kasus berikut dalam 2-3 kalimat:\n"
                + json.dumps(payload, ensure_ascii=False, indent=2)
            ),
            config=types.GenerateContentConfig(
                system_instruction=_SYSTEM_PROMPT,
                temperature=0.1,
            ),
        )
        text = (getattr(response, "text", None) or "").strip()
        return text or None
    except Exception:  # pragma: no cover - fallback ke ringkasan deterministik
        return None


def run_verifier(
    input_data: VerifierInput,
    model: Optional[str] = None,
    webhook_url: str = "",
) -> VerifierOutput:
    """Jalankan Agen 4 (Verifier).

    Keamanan penutupan kasus (evaluasi 4/4 gates, webhook, dan SHA-256 seal)
    SELALU dieksekusi oleh tool deterministik agar tidak pernah bisa di-bypass LLM.
    Gemini dipakai untuk menyusun ringkasan audit akhir jika `GEMINI_API_KEY` tersedia.
    """
    resolved_model = (
        (model or "").strip()
        or os.getenv("VERIFIER_MODEL", DEFAULT_MODEL).strip()
        or DEFAULT_MODEL
    )
    has_gemini = bool(resolve_gemini_api_keys("VERIFIER_API_KEY"))
    active_model = resolved_model if has_gemini else FALLBACK_MODEL

    inc_id = input_data.incident.incident_id
    traces: List[TraceItem] = []

    # 1. Sinkronkan status gates dari request ke store
    _sync_gates_to_store(input_data)

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=active_model,
            action_type="PLAN",
            message=f"Memulai verifikasi 4 closure gates untuk penutupan {inc_id} oleh {input_data.closed_by_name} ({input_data.closed_by_role}).",
        )
    )

    # 2. Evaluasi 4/4 closure gates (deterministik)
    gate_res = evaluate_closure_gates(inc_id)
    all_passed = bool(gate_res.get("all_gates_passed"))
    completed_count = int(gate_res.get("completed_gates_count", 0))
    missing_gates: List[str] = list(gate_res.get("missing_gates", []))

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=active_model,
            action_type="TOOL_CALL",
            tool_name="evaluate_closure_gates",
            tool_args={"incident_id": inc_id},
            tool_result_summary=(
                f"{completed_count}/4 PASS"
                if all_passed
                else f"{completed_count}/4 FAIL (belum: {', '.join(missing_gates)})"
            ),
            message=(
                f"TOOL_CALL evaluate_closure_gates({inc_id}) → "
                f"{completed_count}/4 gate selesai."
            ),
        )
    )

    # 3. Jika belum lengkap 4/4, tolak penutupan tanpa segel SHA-256
    if not all_passed:
        default_summary = (
            f"Penutupan kasus {inc_id} ditolak: baru {completed_count}/4 tahap verifikasi selesai. "
            f"Gate yang belum lengkap: {', '.join(missing_gates)}."
        )
        llm_summary = _generate_summary_with_gemini(
            {
                "incident_id": inc_id,
                "status": "REJECTED_INCOMPLETE_GATES",
                "completed_gates_count": completed_count,
                "missing_gates": missing_gates,
                "closed_by_name": input_data.closed_by_name,
                "closed_by_role": input_data.closed_by_role,
                "webhook_sent": False,
                "sha256_seal": None,
            },
            resolved_model,
        )
        summary = llm_summary or default_summary
        traces.append(
            make_trace(
                agent=AGENT_NAME,
                model=resolved_model if llm_summary else FALLBACK_MODEL,
                action_type="RESULT",
                message=summary,
            )
        )
        return VerifierOutput(
            incident_id=inc_id,
            all_gates_passed=False,
            completed_gates_count=completed_count,
            missing_gates=missing_gates,
            webhook_sent=False,
            webhook_target=None,
            sha256_seal=None,
            closed_by_name=input_data.closed_by_name,
            closed_by_role=input_data.closed_by_role,
            status="REJECTED_INCOMPLETE_GATES",
            summary=summary,
            traces=traces,
        )

    # 4. Kunci kasus dengan segel digital SHA-256
    seal_res = seal_case_sha256(
        incident_id=inc_id,
        closed_by_name=input_data.closed_by_name,
        closed_by_role=input_data.closed_by_role,
    )
    sha256_seal = seal_res.get("sha256_seal")

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=active_model,
            action_type="AUDIT_SEAL",
            tool_name="seal_case_sha256",
            tool_args={
                "incident_id": inc_id,
                "closed_by_name": input_data.closed_by_name,
                "closed_by_role": input_data.closed_by_role,
            },
            tool_result_summary=f"SHA-256: {sha256_seal}",
            message=(
                f"4/4 Closure Gates PASS. {inc_id} ditutup oleh {input_data.closed_by_name} "
                f"({input_data.closed_by_role}) dengan segel SHA-256: {sha256_seal}"
            ),
        )
    )

    # 5. Kirim notifikasi webhook audit (atau catat ke log audit lokal jika URL kosong)
    hook_summary_msg = (
        f"4/4 Closure Gates PASS. {inc_id} CLOSED oleh "
        f"{input_data.closed_by_name} ({input_data.closed_by_role}) | SHA-256: {sha256_seal}"
    )
    hook_res = send_audit_webhook(
        incident_id=inc_id,
        summary=hook_summary_msg,
        webhook_url=webhook_url,
    )
    webhook_sent = bool(hook_res.get("webhook_sent"))
    webhook_target = hook_res.get("webhook_target")

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=active_model,
            action_type="TOOL_CALL",
            tool_name="send_audit_webhook",
            tool_args={"incident_id": inc_id, "webhook_target": webhook_target},
            tool_result_summary=f"webhook_sent={webhook_sent} ({webhook_target})",
            message=(
                f"TOOL_CALL send_audit_webhook({inc_id}) → "
                + (
                    f"terkirim ke {webhook_target}."
                    if webhook_sent
                    else f"dicatat ke {webhook_target or 'log audit lokal'}."
                )
            ),
        )
    )

    # 6. Susun ringkasan akhir (Gemini jika aktif, fallback deterministik jika tidak)
    default_summary = (
        f"4/4 Closure Gates PASS. Kasus {inc_id} resmi ditutup (CLOSED) oleh "
        f"{input_data.closed_by_name} ({input_data.closed_by_role}) dengan segel SHA-256: {sha256_seal}."
    )
    llm_summary = _generate_summary_with_gemini(
        {
            "incident_id": inc_id,
            "status": "CLOSED",
            "completed_gates_count": completed_count,
            "missing_gates": [],
            "closed_by_name": input_data.closed_by_name,
            "closed_by_role": input_data.closed_by_role,
            "webhook_sent": webhook_sent,
            "webhook_target": webhook_target,
            "sha256_seal": sha256_seal,
        },
        resolved_model,
    )
    summary = llm_summary or default_summary

    traces.append(
        make_trace(
            agent=AGENT_NAME,
            model=resolved_model if llm_summary else FALLBACK_MODEL,
            action_type="RESULT",
            message=summary,
        )
    )

    return VerifierOutput(
        incident_id=inc_id,
        all_gates_passed=True,
        completed_gates_count=completed_count,
        missing_gates=[],
        webhook_sent=webhook_sent,
        webhook_target=webhook_target,
        sha256_seal=sha256_seal,
        closed_by_name=input_data.closed_by_name,
        closed_by_role=input_data.closed_by_role,
        status="CLOSED",
        summary=summary,
        traces=traces,
    )
