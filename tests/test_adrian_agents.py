"""Unit test untuk Agen 2 (Challenger) & Agen 4 (Verifier) — PIC: Adrian.

Berjalan dengan `python -m unittest tests/test_adrian_agents.py`.
Menguji kedua agen menggunakan data nyata `kasus-uji-live.csv` dalam mode
fallback lokal (deterministik) agar cepat dan bebas kuota API.
"""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import patch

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


def _make_dummy_investigator_output(inc: IncidentContext) -> InvestigatorOutput:
    failed = [r.code for r in inc.rules if not r.passed]
    return InvestigatorOutput(
        incident_id=inc.incident_id,
        plan_steps=["Periksa relasi klaster", "Cek 5 aturan deterministik"],
        risk_level="CRITICAL" if len(failed) >= 3 else "HIGH",
        failed_rules=failed,
        key_findings=[f"{len(failed)} aturan gagal pada klaster {inc.incident_id}."],
        evidence_quotes=[],
        prompt_injection_detected=False,
        summary=f"Temuan awal untuk {inc.incident_id}.",
    )


class TestAdrianAgents(unittest.TestCase):
    def setUp(self) -> None:
        self.store = get_store()
        self.store.audit_logs.clear()
        self.store.seed_from_csv(CSV_PATH, run_id="PR-TEST-01")
        self.env_patcher = patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": "",
                "GROQ_API_KEY_BACKUP": "",
                "GROQ_API_KEYS": "",
                "CHALLENGER_API_KEY": "",
                "CHALLENGER_API_KEY_BACKUP": "",
                "CHALLENGER_API_KEYS": "",
                "GEMINI_API_KEY": "",
                "GEMINI_API_KEY_BACKUP": "",
                "GEMINI_API_KEYS": "",
                "INVESTIGATOR_API_KEY": "",
                "RESOLVER_API_KEY": "",
                "VERIFIER_API_KEY": "",
                "AUDIT_WEBHOOK_URL": "",
            },
            clear=False,
        )
        self.env_patcher.start()

    def tearDown(self) -> None:
        self.env_patcher.stop()

    def test_challenger_confirms_fraud_cluster(self) -> None:
        inc = self.store.incidents["INC-2026-01"]
        inv_out = _make_dummy_investigator_output(inc)

        result = run_challenger(
            ChallengerInput(incident=inc, investigator_output=inv_out)
        )

        self.assertEqual(result.incident_id, "INC-2026-01")
        self.assertFalse(result.contract_verified)
        self.assertIsNone(result.matched_contract_id)
        self.assertEqual(result.verdict, "EXCEPTION_CONFIRMED")
        self.assertTrue(any(t.tool_name == "verify_framework_agreement_tool" for t in result.traces))
        self.assertTrue(any(t.tool_name == "get_vendor_history" for t in result.traces))

    def test_challenger_recognizes_legitimate_framework_contract(self) -> None:
        # Ambil invoice kontrak payung sah (INV-9104, INV-9105) dari batch CSV
        contract_invs = [
            inv for inv in self.store.invoices if inv.contract_id == "KPR-2026-09"
        ]
        self.assertEqual(len(contract_invs), 2)

        rules, vel, exp, gr_tot, shortfall, new_bank = evaluate_cluster_rules(
            contract_invs, self.store.policy
        )
        inc = IncidentContext(
            incident_id="INC-CONTRACT-TEST",
            run_id="PR-TEST-01",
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
            policy=self.store.policy,
        )
        inv_out = _make_dummy_investigator_output(inc)

        result = run_challenger(
            ChallengerInput(incident=inc, investigator_output=inv_out)
        )

        self.assertTrue(result.contract_verified)
        self.assertEqual(result.matched_contract_id, "KPR-2026-09")
        self.assertEqual(result.verdict, "LEGITIMATE_CONTRACT")

    def test_verifier_rejects_incomplete_gates(self) -> None:
        inc = self.store.incidents["INC-2026-01"]
        gates = ClosureGatesState(hold=True, call=False, gr=True, terima=False)

        result = run_verifier(
            VerifierInput(
                incident=inc,
                gates=gates,
                closed_by_name="Adrian",
                closed_by_role="CFO",
            )
        )

        self.assertFalse(result.all_gates_passed)
        self.assertEqual(result.completed_gates_count, 2)
        self.assertEqual(result.missing_gates, ["call", "terima"])
        self.assertIsNone(result.sha256_seal)
        self.assertEqual(result.status, "REJECTED_INCOMPLETE_GATES")

    def test_verifier_seals_case_when_all_gates_passed(self) -> None:
        inc = self.store.incidents["INC-2026-01"]
        gates = ClosureGatesState(hold=True, call=True, gr=True, terima=True)

        result = run_verifier(
            VerifierInput(
                incident=inc,
                gates=gates,
                closed_by_name="Adrian",
                closed_by_role="CFO",
            )
        )

        self.assertTrue(result.all_gates_passed)
        self.assertEqual(result.completed_gates_count, 4)
        self.assertEqual(result.missing_gates, [])
        self.assertEqual(result.status, "CLOSED")
        self.assertIsNotNone(result.sha256_seal)
        self.assertEqual(len(result.sha256_seal or ""), 64)
        self.assertEqual(result.webhook_target, "local_audit_log")
        self.assertTrue(any(t.action_type == "AUDIT_SEAL" for t in result.traces))


if __name__ == "__main__":
    unittest.main()
