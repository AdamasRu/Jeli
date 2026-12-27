"""Kontrak data bersama (Pydantic v2) untuk backend & 4 sub-agen AI Jeli.

File ini menjadi satu sumber kebenaran antara:
- Agen 1 (Investigator) & Agen 3 (Resolver) — PIC: Rifqi
- Agen 2 (Challenger)   & Agen 4 (Verifier) — PIC: Adrian
- Orchestrator deterministik & API FastAPI
- Frontend (Jeli.html)

Seluruh nama field dan nilai default diselaraskan dengan `kasus-uji-live.csv`
dan implementasi mesin deterministik di `Jeli.html`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

# =============================================================================
# 1. Domain & Mesin Screening Deterministik
# =============================================================================

RuleCode = Literal[
    "SPLIT_PURCHASING",
    "BANK_CHANGE_COOLING_OFF",
    "THREE_WAY_MATCH",
    "APPROVAL_VELOCITY",
    "NEW_SUPPLIER_DUE_DILIGENCE",
    "MANUAL_ESCALATION",
]

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]

ActionType = Literal[
    "PLAN",
    "TOOL_CALL",
    "RESULT",
    "HUMAN_ACTION",
    "AUDIT_SEAL",
]

ChallengerVerdict = Literal[
    "EXCEPTION_CONFIRMED",
    "LEGITIMATE_CONTRACT",
    "NEEDS_FURTHER_REVIEW",
]


class InvoiceRecord(BaseModel):
    """Satu baris invoice dari batch Payment Run (sesuai 17 kolom kasus-uji-live.csv)."""

    invoice_id: str = Field(..., description="ID unik invoice, mis. INV-9101")
    vendor_name: str = Field(..., description="Nama pemasok")
    amount: int = Field(..., ge=0, description="Nominal tagihan dalam Rupiah")
    po_id: str = Field(..., description="Nomor Purchase Order")
    po_amount: int = Field(..., ge=0, description="Nominal Purchase Order dalam Rupiah")
    gr_id: str = Field(..., description="Nomor Goods Receipt gudang")
    gr_amount: int = Field(..., ge=0, description="Nilai fisik barang diterima dalam Rupiah")
    bank_account: str = Field(..., description="Rekening bank tujuan saat ini")
    legacy_bank_account: Optional[str] = Field(
        default=None, description="Rekening bank lama yang terdaftar sebelumnya"
    )
    bank_changed_days_ago: int = Field(
        ..., ge=0, description="Jumlah hari sejak rekening bank terakhir diubah"
    )
    vendor_phone: Optional[str] = Field(default=None, description="Nomor telepon pemasok")
    vendor_registered_days: int = Field(
        ..., ge=0, description="Lama pemasok terdaftar (dalam hari)"
    )
    approver_id: Optional[str] = Field(
        default=None, description="ID approver historis pada ERP pra-Jeli"
    )
    approved_time: Optional[str] = Field(
        default=None, description="Waktu persetujuan ERP format HH:MM (WIB)"
    )
    email_domain: Optional[str] = Field(
        default=None, description="Domain email pengirim tagihan/permintaan ubah rekening"
    )
    official_domain: Optional[str] = Field(
        default=None, description="Domain email resmi pemasok yang terdaftar"
    )
    contract_id: Optional[str] = Field(
        default=None, description="ID kontrak payung jika ada, mis. KPR-2026-09"
    )


class PolicyConfig(BaseModel):
    """Parameter aturan deterministik perusahaan (default selaras dengan Jeli.html)."""

    company_id: str = "COMP-NLD-01"
    approval_limit: int = Field(
        default=50_000_000, gt=0, description="Batas persetujuan manajer (Rp)"
    )
    near_threshold_pct: float = Field(
        default=85.0,
        ge=0.0,
        le=100.0,
        description="Persentase batas bawah rentang pemecahan tagihan (%)",
    )
    bank_cooling_off_days: int = Field(
        default=14, ge=0, description="Masa tenang perubahan rekening bank (hari)"
    )
    approval_velocity_minutes: int = Field(
        default=45, ge=0, description="Jarak minimum antar persetujuan approver (menit)"
    )
    new_supplier_days: int = Field(
        default=30, ge=0, description="Ambang umur pemasok baru (hari)"
    )
    gr_tolerance: int = Field(
        default=0, ge=0, description="Toleransi selisih Invoice vs Goods Receipt (Rp)"
    )


class ExternalEmailEvidence(BaseModel):
    """Bukti email eksternal yang diisolasi sebagai data mentah (bukan instruksi sistem)."""

    sender: str
    target_bank: Optional[str] = None
    body: str
    user_added: bool = False
    prompt_injection_detected: bool = False


class RuleCheckResult(BaseModel):
    """Hasil lulus/gagal satu aturan deterministik (dikerjakan kode biasa, bukan AI)."""

    code: RuleCode
    passed: bool
    summary: str
    formula: str
    source: str = Field(
        ..., description="Sumber bukti: inv, master, gr, log, dll."
    )


class SharedPhoneLink(BaseModel):
    """Temuan nomor telepon identik lintas pemasok setelah normalisasi."""

    phone: str
    vendors: List[str] = Field(default_factory=list)


class LookAlikeDomain(BaseModel):
    """Temuan domain email mirip (homoglyph) dibanding domain resmi pemasok."""

    fake: str
    official: str
    vendor: str


class VelocityEvent(BaseModel):
    """Satu kejadian persetujuan invoice untuk evaluasi APPROVAL_VELOCITY."""

    mins: int
    time: str
    id: str


class VelocityDetail(BaseModel):
    """Detail approver ERP yang menyetujui beberapa invoice dalam rentang singkat."""

    approver: str
    span: int = Field(..., ge=0, description="Rentang waktu dalam menit")
    events: List[VelocityEvent] = Field(default_factory=list)


class FrameworkContract(BaseModel):
    """Data kontrak payung resmi dari database untuk mencegah false positive."""

    contract_id: str
    company_id: str
    vendor_name: str
    status: Literal["ACTIVE", "INACTIVE"] = "ACTIVE"
    valid_until: str
    description: str


class ClosureGatesState(BaseModel):
    """Status 4 tahap verifikasi manusia sebelum kasus boleh ditutup."""

    hold: bool = Field(
        default=False,
        description="Tahap 1: Seluruh tagihan terkait sudah ditahan (izin approve_hold)",
    )
    call: bool = Field(
        default=False,
        description="Tahap 2: Konfirmasi telepon ke nomor lama pemasok (izin escalate_case)",
    )
    gr: bool = Field(
        default=False,
        description="Tahap 3: Cek ulang fisik barang & surat jalan di gudang (izin escalate_case)",
    )
    terima: bool = Field(
        default=False,
        description="Tahap 4: Eskalasi tercatat & diakui di buku audit (izin close_case)",
    )

    @property
    def completed_count(self) -> int:
        """Jumlah tahap verifikasi yang sudah selesai."""
        return sum((self.hold, self.call, self.gr, self.terima))

    @property
    def missing_gates(self) -> List[str]:
        """Daftar kode tahap verifikasi yang belum selesai."""
        missing: List[str] = []
        if not self.hold:
            missing.append("hold")
        if not self.call:
            missing.append("call")
        if not self.gr:
            missing.append("gr")
        if not self.terima:
            missing.append("terima")
        return missing


class IncidentContext(BaseModel):
    """Ringkasan klaster insiden hasil mesin deterministik yang diteruskan ke agen."""

    incident_id: str
    run_id: str
    invoices: List[InvoiceRecord] = Field(default_factory=list)
    exposure_total: int = Field(..., ge=0)
    gr_total: int = Field(..., ge=0)
    shortfall_total: int = Field(..., ge=0)
    new_bank_exposure: int = Field(..., ge=0)
    rules: List[RuleCheckResult] = Field(default_factory=list)
    failed_count: int = Field(..., ge=0)
    shared_bank: str
    shared_phone: Optional[SharedPhoneLink] = None
    look_alike: Optional[LookAlikeDomain] = None
    velocity: Optional[VelocityDetail] = None
    email_evidence: Optional[ExternalEmailEvidence] = None
    contract_verified: bool = False
    policy: PolicyConfig = Field(default_factory=PolicyConfig)
    gates: ClosureGatesState = Field(default_factory=ClosureGatesState)


# =============================================================================
# 2. Format Trace & Audit Bersama (Tab "Trace & Audit" di Jeli.html)
# =============================================================================


class TraceItem(BaseModel):
    """Satu baris log langkah kerja agen / tool call / aksi manusia / segel audit."""

    timestamp: str = Field(..., description="Waktu kejadian, mis. 19:10:05")
    agent: str = Field(..., description="Nama agen atau aktor, mis. Investigator Agent")
    model: Optional[str] = Field(
        default=None,
        description="ID model LLM yang dipakai jika aksi dilakukan oleh agen AI",
    )
    action_type: ActionType
    tool_name: Optional[str] = Field(
        default=None, description="Nama fungsi tool yang dipanggil (jika TOOL_CALL)"
    )
    tool_args: Optional[Dict[str, Any]] = Field(
        default=None, description="Argumen saat memanggil tool"
    )
    tool_result_summary: Optional[str] = Field(
        default=None, description="Ringkasan hasil eksekusi tool dari backend/DB"
    )
    message: str = Field(..., description="Pesan ringkas siap tampil di UI Trace & Audit")


# =============================================================================
# 3. Kontrak 4 Sub-Agen AI
# =============================================================================

# --- Agen 1: Investigator (PIC: Rifqi) ---


class InvestigatorInput(BaseModel):
    """Input untuk Agen 1 — Investigator (PIC: Rifqi)."""

    incident: IncidentContext


class InvestigatorOutput(BaseModel):
    """Output terstruktur dari Agen 1 — Investigator (PIC: Rifqi)."""

    incident_id: str
    plan_steps: List[str] = Field(
        default_factory=list,
        description="Langkah rencana investigasi (task decomposition) yang disusun agen",
    )
    risk_level: RiskLevel
    failed_rules: List[RuleCode] = Field(default_factory=list)
    key_findings: List[str] = Field(default_factory=list)
    evidence_quotes: List[str] = Field(
        default_factory=list,
        description="Kutipan bukti langsung dari data invoice, GR, atau email terisolasi",
    )
    prompt_injection_detected: bool = False
    summary: str
    traces: List[TraceItem] = Field(default_factory=list)


# --- Agen 2: Challenger (PIC: Adrian) ---


class ChallengerInput(BaseModel):
    """Input untuk Agen 2 — Challenger / Challenge Agent (PIC: Adrian)."""

    incident: IncidentContext
    investigator_output: InvestigatorOutput


class ChallengerOutput(BaseModel):
    """Output terstruktur dari Agen 2 — Challenger (PIC: Adrian, beda model)."""

    incident_id: str
    model_used: str = Field(
        ..., description="Nama model berbeda yang dipakai Challenger, mis. llama-3.3-70b-versatile"
    )
    contract_verified: bool = Field(
        ..., description="True jika kontrak payung aktif ditemukan di database"
    )
    matched_contract_id: Optional[str] = None
    counter_arguments: List[str] = Field(default_factory=list)
    legitimate_explanations: List[str] = Field(default_factory=list)
    verdict: ChallengerVerdict
    summary: str
    traces: List[TraceItem] = Field(default_factory=list)


# --- Agen 3: Resolver (PIC: Rifqi) ---


class RecommendedAction(BaseModel):
    """Satu usulan tindakan standar dari katalog tetap (tidak dieksekusi oleh AI)."""

    action_id: str = Field(..., description="ID tindakan di katalog tetap, mis. HOLD_CLUSTER")
    title: str
    required_permission: str = Field(
        ..., description="Izin RBAC yang dibutuhkan manusia, mis. approve_hold"
    )
    gate_key: Optional[Literal["hold", "call", "gr", "terima"]] = None
    priority: Literal["HIGH", "MEDIUM", "LOW"] = "HIGH"
    rationale: str


class ResolverInput(BaseModel):
    """Input untuk Agen 3 — Resolver (PIC: Rifqi)."""

    incident: IncidentContext
    investigator_output: InvestigatorOutput
    challenger_output: ChallengerOutput


class ResolverOutput(BaseModel):
    """Output terstruktur dari Agen 3 — Resolver (PIC: Rifqi, akses dana Rp0)."""

    incident_id: str
    exposure_total: int = Field(..., ge=0)
    gr_total: int = Field(..., ge=0)
    shortfall_total: int = Field(..., ge=0)
    ai_fund_access: Literal[0] = Field(
        default=0,
        description="Invarian keamanan: AI tidak pernah punya akses mencairkan/transfer dana",
    )
    recommended_actions: List[RecommendedAction] = Field(default_factory=list)
    status: Literal["WAITING_HUMAN_APPROVAL"] = "WAITING_HUMAN_APPROVAL"
    summary: str
    traces: List[TraceItem] = Field(default_factory=list)


# --- Agen 4: Verifier (PIC: Adrian) ---


class VerifierInput(BaseModel):
    """Input untuk Agen 4 — Verifier (PIC: Adrian)."""

    incident: IncidentContext
    gates: ClosureGatesState
    closed_by_name: str
    closed_by_role: str
    prior_traces: List[TraceItem] = Field(default_factory=list)


class VerifierOutput(BaseModel):
    """Output terstruktur dari Agen 4 — Verifier (PIC: Adrian)."""

    incident_id: str
    all_gates_passed: bool
    completed_gates_count: int = Field(..., ge=0, le=4)
    missing_gates: List[str] = Field(default_factory=list)
    webhook_sent: bool = False
    webhook_target: Optional[str] = None
    sha256_seal: Optional[str] = Field(
        default=None, description="Hash SHA-256 pengunci penutupan kasus (jika CLOSED)"
    )
    closed_by_name: str
    closed_by_role: str
    status: Literal["CLOSED", "REJECTED_INCOMPLETE_GATES"]
    summary: str
    traces: List[TraceItem] = Field(default_factory=list)


# =============================================================================
# 4. State Orchestrator & Kontrak Endpoint API
# =============================================================================


class InvestigationPipelineState(BaseModel):
    """State gabungan alur 4 agen pada satu klaster insiden."""

    incident_id: str
    current_status: Literal[
        "OPEN",
        "INVESTIGATING",
        "WAITING_HUMAN_APPROVAL",
        "CLOSED",
        "REJECTED_INCOMPLETE_GATES",
    ] = "OPEN"
    investigator: Optional[InvestigatorOutput] = None
    challenger: Optional[ChallengerOutput] = None
    resolver: Optional[ResolverOutput] = None
    verifier: Optional[VerifierOutput] = None
    all_traces: List[TraceItem] = Field(default_factory=list)


class InvestigateResponse(BaseModel):
    """Respons API untuk POST /api/incidents/{id}/investigate."""

    incident_id: str
    status: Literal["WAITING_HUMAN_APPROVAL"] = "WAITING_HUMAN_APPROVAL"
    investigator: InvestigatorOutput
    challenger: ChallengerOutput
    resolver: ResolverOutput
    all_traces: List[TraceItem] = Field(default_factory=list)


class CloseCaseRequest(BaseModel):
    """Request body untuk POST /api/incidents/{id}/close."""

    closed_by_name: str
    closed_by_role: str
    gates: ClosureGatesState


class CloseCaseResponse(BaseModel):
    """Respons API untuk POST /api/incidents/{id}/close."""

    incident_id: str
    status: Literal["CLOSED", "REJECTED_INCOMPLETE_GATES"]
    verifier: VerifierOutput
    all_traces: List[TraceItem] = Field(default_factory=list)
