"""Orchestrator deterministik untuk pipeline 4 sub-agen AI Jeli.

Urutan eksekusi dikunci secara pasti oleh kode (Workflow-Orchestrated Agents)
agar aman dari prompt injection dan selalu berhenti di gerbang manusia:

1. `run_investigation_pipeline`:
   Investigator (Rifqi) -> Challenger (Adrian) -> Resolver (Rifqi)
   -> STOP pada status `WAITING_HUMAN_APPROVAL` (akses dana AI = Rp0).
2. `run_close_pipeline`:
   Setelah manusia menyelesaikan 4 tahap verifikasi (closure gates),
   Verifier (Adrian) memvalidasi 4/4 gates, menerbitkan segel SHA-256,
   dan mengirim webhook audit.
"""

from __future__ import annotations

from typing import List, Optional

from backend.agents.challenger import run_challenger
from backend.agents.investigator import run_investigator
from backend.agents.resolver import run_resolver
from backend.agents.verifier import run_verifier
from backend.schemas import (
    ChallengerInput,
    CloseCaseResponse,
    ClosureGatesState,
    IncidentContext,
    InvestigateResponse,
    InvestigatorInput,
    ResolverInput,
    TraceItem,
    VerifierInput,
)
from backend.tools import get_store


def sync_incident_context(incident: IncidentContext) -> IncidentContext:
    """Sinkronkan IncidentContext dan daftar invoice-nya ke `JeliDataStore`.

    Memastikan seluruh tool (`get_cluster_invoices`, `run_policy_checks`,
    `get_vendor_history`, `calculate_exposure`, `evaluate_closure_gates`, dll.)
    bekerja di atas data terbaru yang sama — termasuk saat frontend mengirim
    batch default `PR-2026-W52` atau hasil upload CSV dinamis.
    """
    store = get_store()
    copy_inc = incident.model_copy(deep=True)
    store.incidents[copy_inc.incident_id] = copy_inc

    # Merge invoice berdasarkan invoice_id agar get_vendor_history selalu menemukan data terbaru
    by_id = {inv.invoice_id: inv for inv in store.invoices}
    for inv in copy_inc.invoices:
        by_id[inv.invoice_id] = inv.model_copy(deep=True)
    store.invoices = list(by_id.values())
    return copy_inc


def run_investigation_pipeline(
    incident: IncidentContext,
    investigator_model: Optional[str] = None,
    challenger_model: Optional[str] = None,
    resolver_model: Optional[str] = None,
) -> InvestigateResponse:
    """Jalankan Agen 1 -> Agen 2 -> Agen 3 secara berurutan lalu berhenti di gerbang manusia."""
    synced_inc = sync_incident_context(incident)

    # 1. Investigator (Rifqi — Gemini)
    inv_out = run_investigator(
        InvestigatorInput(incident=synced_inc),
        model=investigator_model,
    )

    # 2. Challenger (Adrian — model berbeda: Groq / OpenAI-compatible)
    ch_out = run_challenger(
        ChallengerInput(incident=synced_inc, investigator_output=inv_out),
        model=challenger_model,
    )

    # Perbarui flag contract_verified di store agar konsisten dengan hasil Challenger
    synced_inc = synced_inc.model_copy(
        update={"contract_verified": ch_out.contract_verified}
    )
    get_store().incidents[synced_inc.incident_id] = synced_inc

    # 3. Resolver (Rifqi — Gemini, akses dana Rp0, berhenti di WAITING_HUMAN_APPROVAL)
    res_out = run_resolver(
        ResolverInput(
            incident=synced_inc,
            investigator_output=inv_out,
            challenger_output=ch_out,
        ),
        model=resolver_model,
    )

    all_traces: List[TraceItem] = [
        *inv_out.traces,
        *ch_out.traces,
        *res_out.traces,
    ]

    return InvestigateResponse(
        incident_id=synced_inc.incident_id,
        status="WAITING_HUMAN_APPROVAL",
        investigator=inv_out,
        challenger=ch_out,
        resolver=res_out,
        all_traces=all_traces,
    )


def run_close_pipeline(
    incident: IncidentContext,
    gates: ClosureGatesState,
    closed_by_name: str,
    closed_by_role: str,
    verifier_model: Optional[str] = None,
    webhook_url: str = "",
    prior_traces: Optional[List[TraceItem]] = None,
) -> CloseCaseResponse:
    """Jalankan Agen 4 (Verifier) untuk memvalidasi 4/4 gates, webhook audit, dan segel SHA-256."""
    synced_inc = sync_incident_context(
        incident.model_copy(update={"gates": gates.model_copy()})
    )

    ver_out = run_verifier(
        VerifierInput(
            incident=synced_inc,
            gates=gates,
            closed_by_name=closed_by_name,
            closed_by_role=closed_by_role,
            prior_traces=list(prior_traces or []),
        ),
        model=verifier_model,
        webhook_url=webhook_url,
    )

    return CloseCaseResponse(
        incident_id=synced_inc.incident_id,
        status=ver_out.status,
        verifier=ver_out,
        all_traces=ver_out.traces,
    )
