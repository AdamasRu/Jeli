"""Server FastAPI lokal untuk menguji backend AI Jeli (Challenger & Verifier — PIC: Adrian).

Endpoint:
- GET  /api/health                        -> cek status server & env API key
- GET  /api/incidents                     -> daftar klaster insiden aktif (seed dari kasus-uji-live.csv)
- POST /api/incidents/{id}/challenge      -> jalankan Agen 2 (Challenger / Groq)
- POST /api/incidents/{id}/close          -> jalankan Agen 4 (Verifier / Gemini + SHA-256)
- GET  / & /Jeli.html                     -> sajikan frontend Jeli.html di origin yang sama

Jalankan dengan:
    python -m uvicorn backend.api:app --reload --port 8000
Lalu buka http://localhost:8000/Jeli.html
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.agents.challenger import run_challenger
from backend.agents.verifier import run_verifier
from backend.rules import evaluate_cluster_rules
from backend.schemas import (
    ChallengerInput,
    ChallengerOutput,
    CloseCaseRequest,
    CloseCaseResponse,
    IncidentContext,
    InvestigatorOutput,
    InvoiceRecord,
    VerifierInput,
)
from backend.tools import get_store

ROOT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT_DIR / "kasus-uji-live.csv"


def _seed_store_if_empty() -> None:
    store = get_store()
    if not store.incidents and CSV_PATH.exists():
        store.seed_from_csv(CSV_PATH, run_id="PR-2026-W52")


@asynccontextmanager
async def lifespan(_: FastAPI):
    _seed_store_if_empty()
    yield


app = FastAPI(
    title="Jeli AI Backend API",
    version="0.1.0",
    description="API backend untuk pengujian Agen 2 (Challenger) & Agen 4 (Verifier).",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChallengeRequest(BaseModel):
    """Opsional: frontend bisa mengirim data klaster insiden jika berbeda dari seed CSV."""

    run_id: Optional[str] = None
    invoices: Optional[List[InvoiceRecord]] = None
    investigator_summary: Optional[str] = None
    prompt_injection_detected: bool = False


class CloseWithContextRequest(CloseCaseRequest):
    """Perluasan CloseCaseRequest agar frontend juga bisa mengirim invoices bila dinamis."""

    run_id: Optional[str] = None
    invoices: Optional[List[InvoiceRecord]] = Field(default=None)


def _resolve_incident(
    incident_id: str,
    run_id: Optional[str] = None,
    invoices: Optional[List[InvoiceRecord]] = None,
) -> IncidentContext:
    _seed_store_if_empty()
    store = get_store()
    if incident_id in store.incidents:
        return store.incidents[incident_id]

    if invoices:
        rules, vel, exp, gr_tot, shortfall, new_bank = evaluate_cluster_rules(
            invoices, store.policy
        )
        inc = IncidentContext(
            incident_id=incident_id,
            run_id=run_id or "PR-LIVE-UI",
            invoices=invoices,
            exposure_total=exp,
            gr_total=gr_tot,
            shortfall_total=shortfall,
            new_bank_exposure=new_bank,
            rules=rules,
            failed_count=sum(1 for r in rules if not r.passed),
            shared_bank=invoices[0].bank_account,
            velocity=vel,
            policy=store.policy,
        )
        store.incidents[incident_id] = inc
        return inc

    raise HTTPException(
        status_code=404,
        detail=f"Incident '{incident_id}' tidak ditemukan di store backend.",
    )


def _make_stub_investigator(
    inc: IncidentContext,
    summary_override: Optional[str] = None,
    prompt_injection_detected: bool = False,
) -> InvestigatorOutput:
    """Output Investigator sementara sampai Agen 1 (Rifqi) diintegrasikan."""
    failed = [r.code for r in inc.rules if not r.passed]
    return InvestigatorOutput(
        incident_id=inc.incident_id,
        plan_steps=["Periksa klaster invoice", "Evaluasi 5 aturan deterministik"],
        risk_level="CRITICAL" if len(failed) >= 3 else "HIGH",
        failed_rules=failed,
        key_findings=[f"{len(failed)} aturan gagal pada klaster {inc.incident_id}."],
        evidence_quotes=[],
        prompt_injection_detected=prompt_injection_detected,
        summary=summary_override
        or f"Temuan awal deterministik: {len(failed)} aturan gagal pada {inc.incident_id}.",
    )


@app.get("/api/health")
def health() -> Dict[str, Any]:
    _seed_store_if_empty()
    store = get_store()
    return {
        "status": "ok",
        "incidents_loaded": list(store.incidents.keys()),
        "groq_key_configured": bool(
            os.getenv("CHALLENGER_API_KEY", "").strip()
            or os.getenv("GROQ_API_KEY", "").strip()
        ),
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "challenger_model": os.getenv("CHALLENGER_MODEL", "openai/gpt-oss-120b"),
        "verifier_model": os.getenv("VERIFIER_MODEL", "gemini-2.5-flash"),
    }


@app.get("/api/incidents")
def list_incidents() -> Dict[str, Any]:
    _seed_store_if_empty()
    store = get_store()
    return {
        "count": len(store.incidents),
        "incidents": [
            {
                "incident_id": inc.incident_id,
                "run_id": inc.run_id,
                "invoice_count": len(inc.invoices),
                "exposure_total": inc.exposure_total,
                "shortfall_total": inc.shortfall_total,
                "failed_count": inc.failed_count,
                "contract_verified": inc.contract_verified,
            }
            for inc in store.incidents.values()
        ],
    }


@app.post("/api/incidents/{incident_id}/challenge", response_model=ChallengerOutput)
def challenge_incident(
    incident_id: str,
    body: Optional[ChallengeRequest] = None,
) -> ChallengerOutput:
    req = body or ChallengeRequest()
    inc = _resolve_incident(incident_id, run_id=req.run_id, invoices=req.invoices)
    inv_out = _make_stub_investigator(
        inc,
        summary_override=req.investigator_summary,
        prompt_injection_detected=req.prompt_injection_detected,
    )
    return run_challenger(ChallengerInput(incident=inc, investigator_output=inv_out))


@app.post("/api/incidents/{incident_id}/close", response_model=CloseCaseResponse)
def close_incident(
    incident_id: str,
    body: CloseWithContextRequest,
) -> CloseCaseResponse:
    inc = _resolve_incident(incident_id, run_id=body.run_id, invoices=body.invoices)
    verifier_out = run_verifier(
        VerifierInput(
            incident=inc,
            gates=body.gates,
            closed_by_name=body.closed_by_name,
            closed_by_role=body.closed_by_role,
        )
    )
    return CloseCaseResponse(
        incident_id=incident_id,
        status=verifier_out.status,
        verifier=verifier_out,
        all_traces=verifier_out.traces,
    )


@app.get("/")
def serve_index() -> FileResponse:
    target = ROOT_DIR / "Jeli.html"
    if not target.exists():
        raise HTTPException(status_code=404, detail="Jeli.html tidak ditemukan.")
    return FileResponse(target)


@app.get("/Jeli.html")
def serve_jeli_html() -> FileResponse:
    return FileResponse(ROOT_DIR / "Jeli.html")


@app.get("/index.html")
def serve_landing_html() -> FileResponse:
    return FileResponse(ROOT_DIR / "index.html")


@app.get("/kasus-uji-live.csv")
def serve_sample_csv() -> FileResponse:
    return FileResponse(CSV_PATH)
