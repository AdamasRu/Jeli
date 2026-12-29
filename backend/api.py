"""Server FastAPI untuk backend AI Jeli (4 sub-agen + orchestrator deterministik).

Endpoint:
- GET  /api/health                        -> cek status server, orchestrator & env API key
- GET  /api/incidents                     -> daftar klaster insiden aktif dari batch yang sudah diunggah
- POST /api/batches/screen                -> jalankan screening deterministik untuk batch JSON
- POST /api/batches/upload                -> unggah file CSV baru, validasi, & jalankan screening deterministik
- POST /api/incidents/{id}/investigate    -> jalankan pipeline Agen 1 -> Agen 2 -> Agen 3
- POST /api/incidents/{id}/challenge      -> jalankan Agen 2 (Challenger / Groq) secara terpisah
- POST /api/incidents/{id}/close          -> jalankan Agen 4 (Verifier / Gemini + SHA-256)
- GET  / & /Jeli.html                     -> sajikan frontend Jeli.html di origin yang sama

Jalankan dengan:
    py -m uvicorn backend.api:app --reload --port 8000
Lalu buka http://localhost:8000/Jeli.html
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from backend.agents._gemini_helper import resolve_gemini_api_keys
from backend.agents.challenger import _resolve_api_keys as resolve_challenger_api_keys, run_challenger
from backend.orchestrator import (
    run_close_pipeline,
    run_investigation_pipeline,
    sync_incident_context,
)
from backend.rules import (
    detect_injection_pattern,
    evaluate_cluster_rules,
    is_look_alike_domain,
    normalize_phone,
    parse_invoices_from_csv_text,
    verify_framework_agreement,
)
from backend.schemas import (
    ChallengerInput,
    ChallengerOutput,
    CloseCaseRequest,
    CloseCaseResponse,
    ExternalEmailEvidence,
    FrameworkContract,
    IncidentContext,
    InvestigateResponse,
    InvestigatorOutput,
    InvoiceRecord,
    LookAlikeDomain,
    PolicyConfig,
    SharedPhoneLink,
)
from backend.tools import get_store

ROOT_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT_DIR / "kasus-uji-live.csv"
MAX_CSV_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield


app = FastAPI(
    title="Jeli AI Backend API",
    version="0.2.0",
    description=(
        "API backend multi-agent AI Jeli: Investigator (Rifqi), Challenger (Adrian), "
        "Resolver (Rifqi), dan Verifier (Adrian) dengan orchestrator deterministik."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class InvestigateRequest(BaseModel):
    """Payload opsional dari frontend agar backend menganalisis klaster yang persis tampil di UI."""

    run_id: Optional[str] = None
    invoices: Optional[List[InvoiceRecord]] = None
    email_evidence: Optional[ExternalEmailEvidence] = None
    policy: Optional[PolicyConfig] = None


class ChallengeRequest(BaseModel):
    """Opsional: frontend bisa mengirim data klaster insiden jika berbeda dari seed CSV."""

    run_id: Optional[str] = None
    invoices: Optional[List[InvoiceRecord]] = None
    email_evidence: Optional[ExternalEmailEvidence] = None
    policy: Optional[PolicyConfig] = None
    investigator_summary: Optional[str] = None
    prompt_injection_detected: bool = False


class CloseWithContextRequest(CloseCaseRequest):
    """Perluasan CloseCaseRequest agar frontend juga bisa mengirim invoices bila dinamis."""

    run_id: Optional[str] = None
    invoices: Optional[List[InvoiceRecord]] = Field(default=None)
    email_evidence: Optional[ExternalEmailEvidence] = None
    policy: Optional[PolicyConfig] = None


class ScreenBatchRequest(BaseModel):
    """Request body untuk screening deterministik satu batch invoice dari frontend."""

    run_id: str = "PR-LIVE-UI"
    invoices: List[InvoiceRecord] = Field(default_factory=list)
    policy: Optional[PolicyConfig] = None
    contracts: Optional[List[FrameworkContract]] = None
    external_email: Optional[ExternalEmailEvidence] = None


def _build_dynamic_incident(
    incident_id: str,
    run_id: Optional[str],
    invoices: List[InvoiceRecord],
    email_evidence: Optional[ExternalEmailEvidence],
    policy: Optional[PolicyConfig],
) -> IncidentContext:
    """Bangun IncidentContext lengkap dari daftar invoice yang dikirim frontend."""
    store = get_store()
    pol = policy or store.policy
    rules, vel, exp, gr_tot, shortfall, new_bank = evaluate_cluster_rules(invoices, pol)

    shared_banks = list(dict.fromkeys(x.bank_account for x in invoices if x.bank_account))

    phone_map: Dict[str, List[str]] = {}
    phone_display: Dict[str, str] = {}
    for inv in invoices:
        np = normalize_phone(inv.vendor_phone)
        if not np:
            continue
        phone_display.setdefault(np, str(inv.vendor_phone or ""))
        vendors_list = phone_map.setdefault(np, [])
        if inv.vendor_name not in vendors_list:
            vendors_list.append(inv.vendor_name)
    shared_phone_link: Optional[SharedPhoneLink] = None
    for np, vendors_list in phone_map.items():
        if len(vendors_list) > 1:
            shared_phone_link = SharedPhoneLink(
                phone=phone_display[np], vendors=vendors_list
            )
            break

    look_alike_inv = next(
        (x for x in invoices if is_look_alike_domain(x.email_domain, x.official_domain)),
        None,
    )
    look_alike: Optional[LookAlikeDomain] = (
        LookAlikeDomain(
            fake=str(look_alike_inv.email_domain),
            official=str(look_alike_inv.official_domain),
            vendor=look_alike_inv.vendor_name,
        )
        if look_alike_inv is not None
        else None
    )

    attached_email: Optional[ExternalEmailEvidence] = None
    if email_evidence is not None:
        attached_email = email_evidence.model_copy(
            update={
                "prompt_injection_detected": detect_injection_pattern(email_evidence.body)
            }
        )

    single_vendor = len({x.vendor_name.strip().lower() for x in invoices}) == 1
    active_contract = (
        verify_framework_agreement(
            invoices[0].vendor_name,
            invoices[0].contract_id,
            store.contracts,
            pol.company_id,
        )
        if single_vendor and invoices
        else None
    )

    inc = IncidentContext(
        incident_id=incident_id,
        run_id=run_id or "PR-LIVE-UI",
        invoices=invoices,
        exposure_total=exp,
        gr_total=gr_tot,
        shortfall_total=shortfall,
        new_bank_exposure=new_bank or exp,
        rules=rules,
        failed_count=sum(1 for r in rules if not r.passed),
        shared_bank=shared_banks[0] if shared_banks else "Rekening Tujuan",
        shared_phone=shared_phone_link,
        look_alike=look_alike,
        velocity=vel,
        email_evidence=attached_email,
        contract_verified=active_contract is not None,
        policy=pol,
    )
    return sync_incident_context(inc)


def _resolve_incident(
    incident_id: str,
    run_id: Optional[str] = None,
    invoices: Optional[List[InvoiceRecord]] = None,
    email_evidence: Optional[ExternalEmailEvidence] = None,
    policy: Optional[PolicyConfig] = None,
) -> IncidentContext:
    # Jika frontend mengirim `invoices`, selalu bangun ulang konteks dari data itu
    # agar sesuai dengan batch CSV yang sedang aktif di UI.
    if invoices:
        return _build_dynamic_incident(
            incident_id=incident_id,
            run_id=run_id,
            invoices=invoices,
            email_evidence=email_evidence,
            policy=policy,
        )

    store = get_store()
    if incident_id in store.incidents:
        return store.incidents[incident_id]

    raise HTTPException(
        status_code=404,
        detail=f"Incident '{incident_id}' tidak ditemukan di store backend.",
    )


def _make_stub_investigator(
    inc: IncidentContext,
    summary_override: Optional[str] = None,
    prompt_injection_detected: bool = False,
) -> InvestigatorOutput:
    """Helper Investigator ringkas jika endpoint /challenge dipanggil terpisah."""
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
    store = get_store()
    inv_keys = resolve_gemini_api_keys("INVESTIGATOR_API_KEY")
    res_keys = resolve_gemini_api_keys("RESOLVER_API_KEY")
    ver_keys = resolve_gemini_api_keys("VERIFIER_API_KEY")
    ch_keys = resolve_challenger_api_keys()
    return {
        "status": "ok",
        "orchestrator": "deterministic_pipeline",
        "incidents_loaded": list(store.incidents.keys()),
        "groq_key_configured": bool(ch_keys),
        "gemini_key_configured": bool(inv_keys or res_keys or ver_keys),
        "investigator_key_configured": bool(inv_keys),
        "challenger_key_configured": bool(ch_keys),
        "resolver_key_configured": bool(res_keys),
        "verifier_key_configured": bool(ver_keys),
        "gemini_unique_keys_count": len(set(inv_keys + res_keys + ver_keys)),
        "challenger_unique_keys_count": len(set(ch_keys)),
        "investigator_model": os.getenv("INVESTIGATOR_MODEL", "gemini-3.5-flash-lite"),
        "challenger_model": os.getenv("CHALLENGER_MODEL", "openai/gpt-oss-120b"),
        "resolver_model": os.getenv("RESOLVER_MODEL", "gemini-3.5-flash-lite"),
        "verifier_model": os.getenv("VERIFIER_MODEL", "gemini-3.5-flash-lite"),
    }


@app.get("/api/incidents")
def list_incidents() -> Dict[str, Any]:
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


def _serialize_cleared_cluster(cl: Dict[str, Any]) -> Dict[str, Any]:
    """Serialisasi klaster kontrak sah ke bentuk JSON-friendly."""
    contract = cl.get("contract")
    return {
        "id": cl["id"],
        "status": cl.get("status", "CLEARED"),
        "vendor_name": cl["vendor_name"],
        "invoices": [
            inv.model_dump() if isinstance(inv, BaseModel) else inv
            for inv in cl.get("invoices", [])
        ],
        "exposure_total": cl.get("exposure_total", 0),
        "shortfall_total": cl.get("shortfall_total", 0),
        "contract": contract.model_dump() if isinstance(contract, BaseModel) else contract,
        "rules": [
            r.model_dump() if isinstance(r, BaseModel) else r
            for r in cl.get("rules", [])
        ],
    }


def _format_screening_response(
    result: Dict[str, Any],
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """Bentuk respons seragam untuk endpoint screening JSON maupun upload CSV."""
    payload: Dict[str, Any] = {
        "run_id": result["run_id"],
        "invoice_count": len(result["invoices"]),
        "total_amount": result["total_amount"],
        "auto_clear_ids": result["auto_clear_ids"],
        "cleared_count": len(result["cleared_clusters"]),
        "cleared_clusters": [
            _serialize_cleared_cluster(cl) for cl in result["cleared_clusters"]
        ],
        "invoices": [inv.model_dump() for inv in result["invoices"]],
        "incidents": [inc.model_dump() for inc in result["incidents"]],
    }
    if filename is not None:
        payload["filename"] = filename
    return payload


@app.post("/api/batches/screen")
def screen_batch(body: ScreenBatchRequest) -> Dict[str, Any]:
    store = get_store()
    result = store.screen_invoices(
        invoices=body.invoices,
        run_id=body.run_id,
        policy=body.policy,
        contracts=body.contracts,
        external_email=body.external_email,
    )
    return _format_screening_response(result)


@app.post("/api/batches/upload")
async def upload_batch_csv(
    file: UploadFile = File(..., description="File CSV daftar tagihan Payment Run"),
    run_id: str = Form("PR-LIVE-UI"),
    mail_body: Optional[str] = Form(None),
    policy_json: Optional[str] = Form(None),
    contracts_json: Optional[str] = Form(None),
) -> Dict[str, Any]:
    """Unggah file CSV baru, validasi & pindai di backend, lalu simpan ke JeliDataStore."""
    filename = (file.filename or "").strip()
    if not filename or not filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="File tidak valid. Unggah file berformat .csv.",
        )

    raw_bytes = await file.read(MAX_CSV_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="File CSV kosong.")
    if len(raw_bytes) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail="Ukuran file CSV melebihi batas maksimum 5 MB.",
        )

    try:
        csv_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="Encoding file CSV tidak valid. Simpan file dalam format UTF-8.",
        ) from exc

    try:
        invoices = parse_invoices_from_csv_text(csv_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    parsed_policy: Optional[PolicyConfig] = None
    if policy_json and policy_json.strip():
        try:
            parsed_policy = PolicyConfig.model_validate(json.loads(policy_json))
        except (json.JSONDecodeError, ValidationError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Format policy_json tidak valid: {exc}",
            ) from exc

    parsed_contracts: Optional[List[FrameworkContract]] = None
    if contracts_json and contracts_json.strip():
        try:
            raw_contracts = json.loads(contracts_json)
            if not isinstance(raw_contracts, list):
                raise ValueError("contracts_json harus berupa array JSON.")
            parsed_contracts = [
                FrameworkContract.model_validate(item) for item in raw_contracts
            ]
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Format contracts_json tidak valid: {exc}",
            ) from exc

    external_email: Optional[ExternalEmailEvidence] = None
    cleaned_mail = (mail_body or "").strip()
    if cleaned_mail:
        fake_row = next(
            (
                r
                for r in invoices
                if r.email_domain
                and r.official_domain
                and r.email_domain.lower() != r.official_domain.lower()
            ),
            None,
        )
        sender = (
            f"finance@{fake_row.email_domain}"
            if fake_row and fake_row.email_domain
            else "external@vendor.id"
        )
        target_bank = fake_row.bank_account if fake_row else None
        external_email = ExternalEmailEvidence(
            sender=sender,
            target_bank=target_bank,
            body=cleaned_mail,
            user_added=True,
            prompt_injection_detected=detect_injection_pattern(cleaned_mail),
        )

    clean_run_id = (run_id or "").strip() or "PR-LIVE-UI"
    store = get_store()
    result = store.screen_invoices(
        invoices=invoices,
        run_id=clean_run_id,
        policy=parsed_policy,
        contracts=parsed_contracts,
        external_email=external_email,
        action="UPLOAD_BATCH_CSV",
        source_label=filename,
    )
    return _format_screening_response(result, filename=filename)


@app.post("/api/incidents/{incident_id}/investigate", response_model=InvestigateResponse)
def investigate_incident(
    incident_id: str,
    body: Optional[InvestigateRequest] = None,
) -> InvestigateResponse:
    req = body or InvestigateRequest()
    inc = _resolve_incident(
        incident_id,
        run_id=req.run_id,
        invoices=req.invoices,
        email_evidence=req.email_evidence,
        policy=req.policy,
    )
    return run_investigation_pipeline(inc)


@app.post("/api/incidents/{incident_id}/challenge", response_model=ChallengerOutput)
def challenge_incident(
    incident_id: str,
    body: Optional[ChallengeRequest] = None,
) -> ChallengerOutput:
    req = body or ChallengeRequest()
    inc = _resolve_incident(
        incident_id,
        run_id=req.run_id,
        invoices=req.invoices,
        email_evidence=req.email_evidence,
        policy=req.policy,
    )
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
    inc = _resolve_incident(
        incident_id,
        run_id=body.run_id,
        invoices=body.invoices,
        email_evidence=body.email_evidence,
        policy=body.policy,
    )
    return run_close_pipeline(
        incident=inc,
        gates=body.gates,
        closed_by_name=body.closed_by_name,
        closed_by_role=body.closed_by_role,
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
