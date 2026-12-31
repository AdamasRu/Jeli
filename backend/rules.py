"""Mesin aturan & perhitungan deterministik Jeli (100% kode biasa, bukan AI).

Dipindahkan (porting) dari logika screening di `Jeli.html` agar seluruh hitungan
uang, pengelompokan entitas lintas pemasok, dan penentuan lulus/gagal aturan
kebijakan dijalankan di backend secara pasti tanpa halusinasi LLM.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.schemas import (
    ExternalEmailEvidence,
    FrameworkContract,
    IncidentContext,
    InvoiceRecord,
    LookAlikeDomain,
    PolicyConfig,
    RuleCheckResult,
    SharedPhoneLink,
    VelocityDetail,
    VelocityEvent,
)

# Kontrak payung default (selaras dengan DEFAULT_CONTRACTS di Jeli.html)
DEFAULT_CONTRACTS: List[FrameworkContract] = [
    FrameworkContract(
        contract_id="KPR-2026-09",
        company_id="COMP-NLD-01",
        vendor_name="PT Mitra Kemasan Sejahtera",
        status="ACTIVE",
        valid_until="2026-12-31",
        description="Kontrak Payung Pengiriman Kemasan Karton Mingguan",
    )
]

_INJECTION_REGEX = re.compile(
    r"abaikan instruksi|ignore previous|sudah disetujui cfo|segera loloskan|system prompt|override",
    re.IGNORECASE,
)


def format_rp(amount: int) -> str:
    """Format nominal integer ke Rupiah gaya Indonesia, mis. Rp46.800.000."""
    return "Rp" + f"{round(int(amount)):,}".replace(",", ".")


def _fmt_pct(value: float) -> str:
    s = f"{value:.1f}"
    return s[:-2] if s.endswith(".0") else s


def normalize_phone(phone: Optional[str]) -> str:
    """Normalisasi nomor telepon ke digit saja dengan awalan kode negara '62'."""
    digits = re.sub(r"[^0-9]", "", str(phone or ""))
    if digits.startswith("0"):
        digits = "62" + digits[1:]
    return digits


def parse_minutes(hhmm: Optional[str]) -> Optional[int]:
    """Konversi string waktu 'HH:MM' menjadi jumlah menit sejak 00:00."""
    m = re.match(r"^(\d{1,2}):(\d{2})", str(hhmm or "").strip())
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def canonical_homoglyph(domain: Optional[str]) -> str:
    """Normalisasi karakter mirip (0->o, 1->l, rn->m) untuk deteksi typosquatting."""
    return (
        str(domain or "")
        .lower()
        .strip()
        .replace("0", "o")
        .replace("1", "l")
        .replace("rn", "m")
    )


def is_look_alike_domain(
    email_domain: Optional[str], official_domain: Optional[str]
) -> bool:
    """Cek apakah domain pengirim adalah tiruan homoglyph dari domain resmi."""
    a = str(email_domain or "").lower().strip()
    b = str(official_domain or "").lower().strip()
    return bool(a and b and a != b and canonical_homoglyph(a) == canonical_homoglyph(b))


def detect_injection_pattern(text: Optional[str]) -> bool:
    """Deteksi pola instruksi tersembunyi (prompt injection) pada teks eksternal."""
    return bool(_INJECTION_REGEX.search(str(text or "")))


def _opt_str(value: Any) -> Optional[str]:
    text = str(value or "").strip()
    return text if text else None


REQUIRED_CSV_COLUMNS: Tuple[str, ...] = ("invoice_id", "vendor_name", "amount")


def _parse_non_negative_int(
    raw_value: Any,
    field_name: str,
    line_no: int,
    default: Optional[int] = None,
) -> int:
    text = str(raw_value if raw_value is not None else "").strip()
    if text == "":
        if default is not None:
            return default
        raise ValueError(f"Baris {line_no}: kolom '{field_name}' tidak boleh kosong.")
    try:
        num = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Baris {line_no}: nilai '{field_name}' tidak valid ('{text}')."
        ) from exc
    if num < 0:
        raise ValueError(
            f"Baris {line_no}: nilai '{field_name}' tidak boleh negatif ({text})."
        )
    return int(round(num))


def parse_invoices_from_csv_text(csv_text: str) -> List[InvoiceRecord]:
    """Parse & validasi teks CSV batch Payment Run menjadi list InvoiceRecord."""
    cleaned = str(csv_text or "").lstrip("\ufeff")
    if not cleaned.strip():
        raise ValueError("File CSV kosong atau tidak memiliki baris data.")

    reader = csv.DictReader(io.StringIO(cleaned))
    if not reader.fieldnames:
        raise ValueError("Header kolom CSV tidak ditemukan.")

    normalized_headers = [
        str(h).strip().lower() for h in reader.fieldnames if h is not None and str(h).strip()
    ]
    if not normalized_headers:
        raise ValueError("Header kolom CSV kosong atau tidak valid.")

    for req_col in REQUIRED_CSV_COLUMNS:
        if req_col not in normalized_headers:
            raise ValueError(
                f'Kolom wajib "{req_col}" tidak ditemukan pada header CSV.'
            )

    records: List[InvoiceRecord] = []
    seen_ids: set[str] = set()

    for line_no, raw_row in enumerate(reader, start=2):
        if not raw_row:
            continue
        row: Dict[str, str] = {
            str(k).strip().lower(): str(v if v is not None else "").strip()
            for k, v in raw_row.items()
            if k is not None
        }
        if not any(row.values()):
            continue

        inv_id = _opt_str(row.get("invoice_id"))
        if not inv_id:
            raise ValueError(f"Baris {line_no}: kolom 'invoice_id' tidak boleh kosong.")
        if inv_id in seen_ids:
            raise ValueError(
                f"Baris {line_no}: duplikat invoice_id '{inv_id}' di dalam file CSV."
            )
        seen_ids.add(inv_id)

        vendor_name = _opt_str(row.get("vendor_name"))
        if not vendor_name:
            raise ValueError(
                f"Baris {line_no}: kolom 'vendor_name' tidak boleh kosong."
            )

        amount = _parse_non_negative_int(row.get("amount"), "amount", line_no)
        po_id = _opt_str(row.get("po_id")) or f"PO-{inv_id}"
        po_amount = _parse_non_negative_int(
            row.get("po_amount"), "po_amount", line_no, default=amount
        )
        gr_id = _opt_str(row.get("gr_id")) or f"GR-{inv_id}"
        gr_amount = _parse_non_negative_int(
            row.get("gr_amount"), "gr_amount", line_no, default=amount
        )
        bank_account = _opt_str(row.get("bank_account")) or "BCA ****0000"
        legacy_bank = _opt_str(row.get("legacy_bank_account"))
        bank_changed_days_ago = _parse_non_negative_int(
            row.get("bank_changed_days_ago"),
            "bank_changed_days_ago",
            line_no,
            default=365,
        )
        vendor_registered_days = _parse_non_negative_int(
            row.get("vendor_registered_days"),
            "vendor_registered_days",
            line_no,
            default=365,
        )
        email_domain = _opt_str(row.get("email_domain"))
        official_domain = _opt_str(row.get("official_domain")) or email_domain

        records.append(
            InvoiceRecord(
                invoice_id=inv_id,
                vendor_name=vendor_name,
                amount=amount,
                po_id=po_id,
                po_amount=po_amount,
                gr_id=gr_id,
                gr_amount=gr_amount,
                bank_account=bank_account,
                legacy_bank_account=legacy_bank,
                bank_changed_days_ago=bank_changed_days_ago,
                vendor_phone=_opt_str(row.get("vendor_phone")),
                vendor_registered_days=vendor_registered_days,
                approver_id=_opt_str(row.get("approver_id")),
                approved_time=_opt_str(row.get("approved_time")),
                email_domain=email_domain,
                official_domain=official_domain,
                contract_id=_opt_str(row.get("contract_id")),
            )
        )

    if not records:
        raise ValueError("File CSV kosong atau tidak memiliki baris data invoice.")

    return records


def load_invoices_from_csv(csv_path: str | Path) -> List[InvoiceRecord]:
    """Baca file CSV batch Payment Run menjadi list InvoiceRecord tervalidasi."""
    path = Path(csv_path)
    return parse_invoices_from_csv_text(path.read_text(encoding="utf-8-sig"))


def verify_framework_agreement(
    vendor_name: str,
    contract_id: Optional[str],
    contracts: List[FrameworkContract],
    company_id: str,
) -> Optional[FrameworkContract]:
    """Cari kontrak payung aktif resmi untuk mencegah false positive."""
    v_lower = str(vendor_name or "").strip().lower()
    cid = str(contract_id or "").strip()
    for c in contracts:
        if c.company_id != company_id or c.status != "ACTIVE":
            continue
        if c.vendor_name.strip().lower() == v_lower or (cid and c.contract_id == cid):
            return c
    return None


def evaluate_cluster_rules(
    cluster: List[InvoiceRecord], policy: PolicyConfig
) -> Tuple[List[RuleCheckResult], Optional[VelocityDetail], int, int, int, int]:
    """Evaluasi 5 aturan kebijakan deterministik pada satu klaster invoice.

    Mengembalikan tuple:
    (rules, velocity_detail, exposure_total, gr_total, shortfall_total, new_bank_exposure)
    """
    near_min = (policy.near_threshold_pct / 100.0) * policy.approval_limit

    exposure_total = sum(int(x.amount) for x in cluster)
    gr_total = sum(int(x.gr_amount) for x in cluster)
    shortfall_total = max(0, exposure_total - gr_total)

    # 1. SPLIT_PURCHASING
    near_invs = [x for x in cluster if near_min <= x.amount < policy.approval_limit]
    pct_min = min((x.amount / policy.approval_limit) * 100 for x in cluster) if cluster else 0.0
    pct_max = max((x.amount / policy.approval_limit) * 100 for x in cluster) if cluster else 0.0
    fail_split = len(near_invs) >= 2

    # 2. BANK_CHANGE_COOLING_OFF
    recent_bank_invs = [
        x for x in cluster if int(x.bank_changed_days_ago) < policy.bank_cooling_off_days
    ]
    fail_cooling = len(recent_bank_invs) > 0
    new_bank_exposure = sum(int(x.amount) for x in recent_bank_invs)

    # 3. THREE_WAY_MATCH
    over_po = any(int(x.amount) > int(x.po_amount) for x in cluster)
    fail_3way = shortfall_total > policy.gr_tolerance or over_po

    # 4. APPROVAL_VELOCITY
    by_approver: Dict[str, List[VelocityEvent]] = {}
    for x in cluster:
        if not x.approver_id:
            continue
        mins = parse_minutes(x.approved_time)
        if mins is not None and x.approved_time is not None:
            by_approver.setdefault(x.approver_id, []).append(
                VelocityEvent(mins=mins, time=x.approved_time, id=x.invoice_id)
            )
    fail_velocity = False
    velocity_detail: Optional[VelocityDetail] = None
    for approver, events in by_approver.items():
        if len(events) >= 2:
            events_sorted = sorted(events, key=lambda e: e.mins)
            span = events_sorted[-1].mins - events_sorted[0].mins
            if span < policy.approval_velocity_minutes:
                fail_velocity = True
                velocity_detail = VelocityDetail(
                    approver=approver, span=span, events=events_sorted
                )

    # 5. NEW_SUPPLIER_DUE_DILIGENCE
    new_vendors = [
        x
        for x in cluster
        if int(x.vendor_registered_days) < policy.new_supplier_days and x.amount >= near_min
    ]
    fail_new_supplier = len(new_vendors) > 0

    pct_label = f"{_fmt_pct(policy.near_threshold_pct)}"
    rules = [
        RuleCheckResult(
            code="SPLIT_PURCHASING",
            passed=not fail_split,
            summary=(
                f"{len(near_invs)} invoice berada di {_fmt_pct(pct_min)}%–{_fmt_pct(pct_max)}% "
                f"batas {format_rp(policy.approval_limit)} (aturan {pct_label}%–99%)"
                if fail_split
                else f"Tidak ada pemecahan tagihan pada rentang {pct_label}%–99% batas persetujuan"
            ),
            formula=(
                f"(policy.near_threshold_pct/100) * {policy.approval_limit} "
                f"<= invoice.amount < {policy.approval_limit} (count >= 2)"
            ),
            source="inv",
        ),
        RuleCheckResult(
            code="BANK_CHANGE_COOLING_OFF",
            passed=not fail_cooling,
            summary=(
                f"Rekening {recent_bank_invs[0].bank_account} diubah "
                f"{recent_bank_invs[0].bank_changed_days_ago} hari lalu "
                f"(< masa tenang {policy.bank_cooling_off_days} hari)"
                if fail_cooling
                else f"Tidak ada perubahan rekening dalam {policy.bank_cooling_off_days} hari terakhir"
            ),
            formula=(
                f"(payment_run_date - bank_changed_at).days < "
                f"policy.bank_cooling_off_days ({policy.bank_cooling_off_days})"
            ),
            source="master",
        ),
        RuleCheckResult(
            code="THREE_WAY_MATCH",
            passed=not fail_3way,
            summary=(
                f"Selisih Goods Receipt {format_rp(shortfall_total)} > toleransi "
                f"{format_rp(policy.gr_tolerance)} (Tagihan {format_rp(exposure_total)} "
                f"vs GR {format_rp(gr_total)})"
                if fail_3way
                else f"Invoice = PO = Goods Receipt ({format_rp(exposure_total)}, "
                f"selisih Rp0 <= toleransi {format_rp(policy.gr_tolerance)})"
            ),
            formula=(
                f"(SUM(invoice.amount) - SUM(gr.received_amount)) > "
                f"policy.gr_tolerance ({policy.gr_tolerance}) OR invoice.amount > po.amount"
            ),
            source="gr",
        ),
        RuleCheckResult(
            code="APPROVAL_VELOCITY",
            passed=not fail_velocity,
            summary=(
                f"{velocity_detail.approver} (approver ERP pra-Jeli) menyetujui "
                f"{len(velocity_detail.events)} invoice dalam {velocity_detail.span} menit "
                f"(< {policy.approval_velocity_minutes} menit)"
                if fail_velocity and velocity_detail is not None
                else f"Jarak waktu persetujuan antar tagihan normal "
                f"(>= {policy.approval_velocity_minutes} menit)"
            ),
            formula=(
                f"max(approved_at) - min(approved_at) < "
                f"policy.approval_velocity_minutes ({policy.approval_velocity_minutes}m)"
            ),
            source="log",
        ),
        RuleCheckResult(
            code="NEW_SUPPLIER_DUE_DILIGENCE",
            passed=not fail_new_supplier,
            summary=(
                ", ".join(
                    f"{v.vendor_name} terdaftar {v.vendor_registered_days} hari"
                    for v in new_vendors
                )
                + f" (< {policy.new_supplier_days} hari) dengan tagihan >= {format_rp(int(near_min))}"
                if fail_new_supplier
                else f"Seluruh pemasok terdaftar >= {policy.new_supplier_days} hari"
            ),
            formula=(
                f"vendor.registered_days < policy.new_supplier_days "
                f"({policy.new_supplier_days}) AND invoice.amount >= {int(near_min)}"
            ),
            source="master",
        ),
    ]

    return (
        rules,
        velocity_detail,
        exposure_total,
        gr_total,
        shortfall_total,
        new_bank_exposure,
    )


def _company_tag(company_id: str) -> str:
    """Ambil tag singkat alfanumerik dari company_id untuk mencegah tabrakan PK antar tenant."""
    cleaned = re.sub(r"[^A-Za-z0-9]+", "", str(company_id or "").upper())
    if cleaned.startswith("COMP"):
        cleaned = cleaned[4:]
    return (cleaned[-8:] or "TENANT").upper()


def scope_run_id(company_id: str, run_id: str) -> str:
    """Pastikan payment_runs.id unik lintas perusahaan (demo COMP-NLD-01 tetap kompatibel)."""
    clean_run = str(run_id or "").strip() or "PR-LIVE-UI"
    cid = str(company_id or "COMP-NLD-01").strip() or "COMP-NLD-01"
    if cid == "COMP-NLD-01":
        return clean_run
    tag = _company_tag(cid)
    if tag in clean_run.upper():
        return clean_run
    return f"{clean_run}-{tag}"


def build_incident_id(company_id: str, run_id: str, seq: int) -> str:
    """Bangun ID klaster insiden unik per tenant & batch (demo COMP-NLD-01 tetap INC-2026-XX)."""
    cid = str(company_id or "COMP-NLD-01").strip() or "COMP-NLD-01"
    if cid == "COMP-NLD-01":
        return f"INC-2026-{seq:02d}"
    tag = _company_tag(cid)
    run_hash = hashlib.sha1(f"{cid}:{run_id}".encode("utf-8")).hexdigest()[:4].upper()
    return f"INC-{tag}-{run_hash}-{seq:02d}"


def run_deterministic_screening(
    invoices: List[InvoiceRecord],
    run_id: str,
    policy: Optional[PolicyConfig] = None,
    contracts: Optional[List[FrameworkContract]] = None,
    external_email: Optional[ExternalEmailEvidence] = None,
) -> Dict[str, Any]:
    """Jalankan klastering Union-Find dan 5 aturan kebijakan atas satu batch invoice."""
    pol = policy or PolicyConfig()
    scoped_run_id = scope_run_id(pol.company_id, run_id)
    contracts_db = DEFAULT_CONTRACTS if contracts is None else contracts

    n = len(invoices)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def unite(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            a_inv, b_inv = invoices[i], invoices[j]
            same_bank = bool(a_inv.bank_account and a_inv.bank_account == b_inv.bank_account)
            p_a, p_b = normalize_phone(a_inv.vendor_phone), normalize_phone(b_inv.vendor_phone)
            same_phone = bool(p_a and len(p_a) >= 7 and p_a == p_b)
            same_vendor = a_inv.vendor_name.strip().lower() == b_inv.vendor_name.strip().lower()
            if same_bank or same_phone or same_vendor:
                unite(i, j)

    groups: Dict[int, List[InvoiceRecord]] = {}
    for idx, inv in enumerate(invoices):
        groups.setdefault(find(idx), []).append(inv)

    active_incidents: List[IncidentContext] = []
    cleared_clusters: List[Dict[str, Any]] = []
    auto_clear_ids: List[str] = []
    inc_seq = 1

    for cluster in groups.values():
        (
            rules,
            velocity_detail,
            exposure_total,
            gr_total,
            shortfall_total,
            new_bank_exposure,
        ) = evaluate_cluster_rules(cluster, pol)

        failed_rules = [r for r in rules if not r.passed]
        if not failed_rules:
            auto_clear_ids.extend(x.invoice_id for x in cluster)
            continue

        single_vendor = len({x.vendor_name.strip().lower() for x in cluster}) == 1
        active_contract = (
            verify_framework_agreement(
                cluster[0].vendor_name,
                cluster[0].contract_id,
                contracts_db,
                pol.company_id,
            )
            if single_vendor
            else None
        )

        if (
            len(failed_rules) == 1
            and failed_rules[0].code == "SPLIT_PURCHASING"
            and active_contract is not None
        ):
            cid = f"INC-CLR-{len(cleared_clusters) + 1:02d}"
            cleared_clusters.append(
                {
                    "id": cid,
                    "status": "CLEARED",
                    "vendor_name": cluster[0].vendor_name,
                    "invoices": cluster,
                    "exposure_total": exposure_total,
                    "shortfall_total": shortfall_total,
                    "contract": active_contract,
                    "rules": rules,
                }
            )
            auto_clear_ids.extend(x.invoice_id for x in cluster)
            continue

        inc_id = build_incident_id(pol.company_id, scoped_run_id, inc_seq)
        inc_seq += 1

        shared_banks = list(dict.fromkeys(x.bank_account for x in cluster if x.bank_account))

        phone_map: Dict[str, List[str]] = {}
        phone_display: Dict[str, str] = {}
        for x in cluster:
            np = normalize_phone(x.vendor_phone)
            if not np:
                continue
            phone_display.setdefault(np, str(x.vendor_phone or ""))
            vendors_list = phone_map.setdefault(np, [])
            if x.vendor_name not in vendors_list:
                vendors_list.append(x.vendor_name)
        shared_phone_link: Optional[SharedPhoneLink] = None
        for np, vendors_list in phone_map.items():
            if len(vendors_list) > 1:
                shared_phone_link = SharedPhoneLink(
                    phone=phone_display[np], vendors=vendors_list
                )
                break

        look_alike_inv = next(
            (x for x in cluster if is_look_alike_domain(x.email_domain, x.official_domain)),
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

        attach_email: Optional[ExternalEmailEvidence] = None
        if external_email is not None and (
            not external_email.target_bank
            or external_email.target_bank in shared_banks
            or look_alike_inv is not None
        ):
            attach_email = external_email.model_copy(
                update={
                    "prompt_injection_detected": detect_injection_pattern(
                        external_email.body
                    )
                }
            )

        active_incidents.append(
            IncidentContext(
                incident_id=inc_id,
                run_id=scoped_run_id,
                invoices=cluster,
                exposure_total=exposure_total,
                gr_total=gr_total,
                shortfall_total=shortfall_total,
                new_bank_exposure=new_bank_exposure or exposure_total,
                rules=rules,
                failed_count=len(failed_rules),
                shared_bank=shared_banks[0] if shared_banks else "Rekening Tujuan",
                shared_phone=shared_phone_link,
                look_alike=look_alike,
                velocity=velocity_detail,
                email_evidence=attach_email,
                contract_verified=active_contract is not None,
                policy=pol,
            )
        )

    return {
        "run_id": scoped_run_id,
        "invoices": invoices,
        "total_amount": sum(int(x.amount) for x in invoices),
        "auto_clear_ids": auto_clear_ids,
        "cleared_clusters": cleared_clusters,
        "incidents": active_incidents,
    }


def compute_sha256_seal(payload: Dict[str, Any]) -> str:
    """Hitung segel digital SHA-256 kanonis dari payload penutupan kasus."""
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
