"""Skrip uji cepat Agen 2 (Challenger) & Agen 4 (Verifier) — PIC: Adrian.

Cara pakai:
1. Salin `.env.example` menjadi `.env`, lalu isi `GROQ_API_KEY` dan `GEMINI_API_KEY`.
2. Jalankan: `python -m tests.demo_adrian_live`

Skrip ini menampilkan output asli (LLM jika `.env` terisi, atau fallback lokal jika kosong)
untuk:
- Klaster fraud `INC-2026-01` (Challenger)
- Klaster kontrak payung sah `KPR-2026-09` (Challenger)
- Penutupan ditolak saat gate < 4/4 (Verifier)
- Penutupan resmi 4/4 gate + segel SHA-256 (Verifier)
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from backend.agents.challenger import run_challenger
from backend.agents.verifier import run_verifier
from backend.rules import evaluate_cluster_rules
from backend.schemas import (
    ChallengerInput,
    ClosureGatesState,
    IncidentContext,
    InvestigatorOutput,
    VerifierInput,
)
from backend.tools import get_store

CSV_PATH = Path(__file__).resolve().parent.parent / "kasus-uji-live.csv"


def _mock_investigator(inc: IncidentContext) -> InvestigatorOutput:
    failed = [r.code for r in inc.rules if not r.passed]
    return InvestigatorOutput(
        incident_id=inc.incident_id,
        plan_steps=["Periksa klaster invoice", "Jalankan 5 aturan kebijakan"],
        risk_level="CRITICAL" if len(failed) >= 3 else "HIGH",
        failed_rules=failed,
        key_findings=[f"{len(failed)} aturan gagal pada {inc.incident_id}."],
        evidence_quotes=[],
        prompt_injection_detected=False,
        summary=f"Investigator menemukan {len(failed)} pelanggaran aturan pada {inc.incident_id}.",
    )


def _header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> None:
    print("Status env:")
    print("  GROQ_API_KEY / CHALLENGER_API_KEY :", "TERISI" if (os.getenv("CHALLENGER_API_KEY") or os.getenv("GROQ_API_KEY")) else "KOSONG (fallback)")
    print("  GEMINI_API_KEY                    :", "TERISI" if os.getenv("GEMINI_API_KEY") else "KOSONG (fallback)")

    store = get_store()
    store.seed_from_csv(CSV_PATH, run_id="PR-DEMO-LIVE")

    # 1. Challenger — Klaster Fraud (INC-2026-01)
    inc_fraud = store.incidents["INC-2026-01"]
    _header("1. CHALLENGER — Klaster Fraud (INC-2026-01)")
    res_fraud = run_challenger(
        ChallengerInput(incident=inc_fraud, investigator_output=_mock_investigator(inc_fraud))
    )
    print(f"Model dipakai      : {res_fraud.model_used}")
    print(f"Kontrak aktif      : {res_fraud.contract_verified} ({res_fraud.matched_contract_id})")
    print(f"Verdict            : {res_fraud.verdict}")
    print(f"Ringkasan          : {res_fraud.summary}")
    print("Jejak Trace:")
    for t in res_fraud.traces:
        print(f"  [{t.action_type}] {t.message}")

    # 2. Challenger — Klaster Kontrak Payung Sah (KPR-2026-09)
    _header("2. CHALLENGER — Klaster Kontrak Payung Sah (KPR-2026-09)")
    contract_invs = [inv for inv in store.invoices if inv.contract_id == "KPR-2026-09"]
    rules, vel, exp, gr_tot, shortfall, new_bank = evaluate_cluster_rules(contract_invs, store.policy)
    inc_contract = IncidentContext(
        incident_id="INC-CONTRACT-DEMO",
        run_id="PR-DEMO-LIVE",
        invoices=contract_invs,
        exposure_total=exp,
        gr_total=gr_tot,
        shortfall_total=shortfall,
        new_bank_exposure=new_bank,
        rules=rules,
        failed_count=sum(1 for r in rules if not r.passed),
        shared_bank=contract_invs[0].bank_account,
        velocity=vel,
        contract_verified=True,
        policy=store.policy,
    )
    res_contract = run_challenger(
        ChallengerInput(incident=inc_contract, investigator_output=_mock_investigator(inc_contract))
    )
    print(f"Model dipakai      : {res_contract.model_used}")
    print(f"Kontrak aktif      : {res_contract.contract_verified} ({res_contract.matched_contract_id})")
    print(f"Verdict            : {res_contract.verdict}")
    print(f"Ringkasan          : {res_contract.summary}")
    print("Jejak Trace:")
    for t in res_contract.traces:
        print(f"  [{t.action_type}] {t.message}")

    # 3. Verifier — Gate belum lengkap (ditolak)
    _header("3. VERIFIER — Gate Belum Lengkap (2/4)")
    res_rej = run_verifier(
        VerifierInput(
            incident=inc_fraud,
            gates=ClosureGatesState(hold=True, call=False, gr=True, terima=False),
            closed_by_name="Adrian",
            closed_by_role="CFO",
        )
    )
    print(f"Status             : {res_rej.status}")
    print(f"Gate selesai       : {res_rej.completed_gates_count}/4 (kurang: {res_rej.missing_gates})")
    print(f"SHA-256 Seal       : {res_rej.sha256_seal}")
    print(f"Ringkasan          : {res_rej.summary}")

    # 4. Verifier — Gate lengkap (4/4) + segel SHA-256
    _header("4. VERIFIER — Gate Lengkap (4/4) + Segel SHA-256")
    res_closed = run_verifier(
        VerifierInput(
            incident=inc_fraud,
            gates=ClosureGatesState(hold=True, call=True, gr=True, terima=True),
            closed_by_name="Adrian",
            closed_by_role="CFO",
        )
    )
    print(f"Status             : {res_closed.status}")
    print(f"Gate selesai       : {res_closed.completed_gates_count}/4")
    print(f"Webhook            : sent={res_closed.webhook_sent} target={res_closed.webhook_target}")
    print(f"SHA-256 Seal       : {res_closed.sha256_seal}")
    print(f"Ringkasan          : {res_closed.summary}")


if __name__ == "__main__":
    main()
