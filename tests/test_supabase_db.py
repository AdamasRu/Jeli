"""Unit test untuk konektor database Supabase di backend FastAPI Jeli."""

from __future__ import annotations

import io
import json
import os
import unittest
from unittest.mock import patch

from backend.schemas import (
    ChallengerOutput,
    CloseCaseResponse,
    ClosureGatesState,
    InvestigateResponse,
    InvestigatorOutput,
    ResolverOutput,
    TraceItem,
    VerifierOutput,
)
from backend.supabase_db import (
    extract_bearer_token,
    get_supabase_status,
    is_supabase_configured,
    persist_close_to_supabase,
    persist_investigation_to_supabase,
    persist_screening_to_supabase,
    sync_policy_and_contracts_from_supabase,
)
from backend.tools import JeliDataStore


class _FakeHttpResponse:
    def __init__(self, status: int, body: object) -> None:
        self.status = status
        self._raw = json.dumps(body).encode("utf-8") if body is not None else b""

    def read(self) -> bytes:
        return self._raw

    def __enter__(self) -> "_FakeHttpResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class TestSupabaseDbConnector(unittest.TestCase):
    def test_disabled_or_missing_env_skips_network(self) -> None:
        with patch.dict(
            os.environ,
            {"SUPABASE_URL": "", "SUPABASE_KEY": "", "SUPABASE_SERVICE_ROLE_KEY": ""},
            clear=False,
        ):
            self.assertFalse(is_supabase_configured())
            status = get_supabase_status(probe=True)
            self.assertFalse(status["configured"])

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_KEY": "sb_publishable_test",
                "JELI_DISABLE_SUPABASE": "1",
            },
            clear=False,
        ):
            self.assertFalse(is_supabase_configured())

    def test_extract_bearer_token(self) -> None:
        self.assertEqual(extract_bearer_token("Bearer abc.def.ghi"), "abc.def.ghi")
        self.assertEqual(extract_bearer_token("bearer   xyz  "), "xyz")
        self.assertIsNone(extract_bearer_token("Basic 123"))
        self.assertIsNone(extract_bearer_token(None))

    def test_sync_policy_and_contracts_from_supabase(self) -> None:
        store = JeliDataStore()

        def _fake_urlopen(req, timeout=4.5):
            url = req.full_url
            if "company_policies" in url:
                return _FakeHttpResponse(
                    200,
                    [
                        {
                            "company_id": "COMP-NLD-01",
                            "approval_limit": 75_000_000,
                            "split_pct": 80,
                            "cool_days": 21,
                            "vel_min": 60,
                            "new_supplier_days": 45,
                            "shortfall_tolerance": 500_000,
                        }
                    ],
                )
            if "contracts" in url:
                return _FakeHttpResponse(
                    200,
                    [
                        {
                            "contract_code": "KPR-2026-09",
                            "company_id": "COMP-NLD-01",
                            "vendor_name": "PT Mitra Kemasan Sejahtera",
                            "status": "EXPIRED",
                            "valid_until": "2026-12-31",
                        }
                    ],
                )
            return _FakeHttpResponse(200, [])

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_KEY": "sb_publishable_test",
                "JELI_DISABLE_SUPABASE": "",
            },
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            res = sync_policy_and_contracts_from_supabase(
                store, access_token="eyJhbGciOi.eyJzdWIiOi.sig"
            )

        self.assertTrue(res["synced"])
        self.assertEqual(store.policy.approval_limit, 75_000_000)
        self.assertEqual(store.policy.bank_cooling_off_days, 21)
        self.assertEqual(store.policy.gr_tolerance, 500_000)
        self.assertEqual(store.contracts[0].contract_id, "KPR-2026-09")
        self.assertEqual(store.contracts[0].status, "INACTIVE")

    def test_persist_investigation_and_close_to_supabase(self) -> None:
        store = JeliDataStore()
        from pathlib import Path

        csv_path = Path(__file__).resolve().parent.parent / "kasus-uji-live.csv"
        store.seed_from_csv(csv_path, run_id="PR-SB-TEST")
        inc = store.incidents["INC-2026-01"]

        calls: list[tuple[str, str]] = []

        def _fake_urlopen(req, timeout=4.5):
            calls.append((req.get_method(), req.full_url))
            return _FakeHttpResponse(201, [])

        trace = TraceItem(
            timestamp="10:00:00",
            agent="Investigator Agent",
            model="gemini-3.5-flash-lite",
            action_type="TOOL_CALL",
            tool_name="run_policy_checks",
            message="5 aturan gagal",
        )
        inv_resp = InvestigateResponse(
            incident_id=inc.incident_id,
            investigator=InvestigatorOutput(
                incident_id=inc.incident_id,
                risk_level="CRITICAL",
                summary="Temuan kritis",
                traces=[trace],
            ),
            challenger=ChallengerOutput(
                incident_id=inc.incident_id,
                model_used="openai/gpt-oss-120b",
                contract_verified=False,
                verdict="EXCEPTION_CONFIRMED",
                summary="Terkonfirmasi",
            ),
            resolver=ResolverOutput(
                incident_id=inc.incident_id,
                exposure_total=inc.exposure_total,
                gr_total=inc.gr_total,
                shortfall_total=inc.shortfall_total,
                summary="Tahan klaster",
            ),
            all_traces=[trace],
        )
        close_resp = CloseCaseResponse(
            incident_id=inc.incident_id,
            status="CLOSED",
            verifier=VerifierOutput(
                incident_id=inc.incident_id,
                all_gates_passed=True,
                completed_gates_count=4,
                sha256_seal="a" * 64,
                closed_by_name="Hendra Wijaya",
                closed_by_role="FINANCE_DIRECTOR",
                status="CLOSED",
                summary="CLOSED SHA-256",
            ),
            all_traces=[trace],
        )

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_KEY": "sb_publishable_test",
                "JELI_DISABLE_SUPABASE": "",
            },
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            ok_inv = persist_investigation_to_supabase(
                inc,
                inv_resp,
                access_token="eyJhbGciOi.eyJzdWIiOi.sig",
                actor_role="AP_STAFF",
            )
            ok_close = persist_close_to_supabase(
                inc,
                close_resp,
                ClosureGatesState(hold=True, call=True, gr=True, terima=True),
                access_token="eyJhbGciOi.eyJzdWIiOi.sig",
                actor_role="FINANCE_DIRECTOR",
            )

        self.assertTrue(ok_inv)
        self.assertTrue(ok_close)
        hit_urls = " ".join(u for _, u in calls)
        self.assertIn("/rest/v1/incidents", hit_urls)
        self.assertIn("/rest/v1/agent_traces", hit_urls)
        self.assertIn("/rest/v1/actions_audit_log", hit_urls)

    def test_persist_screening_upserts_payment_run_and_incidents(self) -> None:
        store = JeliDataStore()
        from pathlib import Path

        csv_path = Path(__file__).resolve().parent.parent / "kasus-uji-komprehensif.csv"
        result = store.seed_from_csv(csv_path, run_id="PR-MULTI-TENANT-01")
        calls: list[tuple[str, str]] = []

        def _fake_urlopen(req, timeout=4.5):
            calls.append((req.get_method(), req.full_url))
            return _FakeHttpResponse(201, [])

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_KEY": "sb_publishable_test",
                "JELI_DISABLE_SUPABASE": "",
            },
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            ok = persist_screening_to_supabase(
                result,
                access_token="eyJhbGciOi.eyJzdWIiOi.sig",
                actor_role="AP_STAFF",
                company_id="COMP-NEW-9999",
            )

        self.assertTrue(ok)
        self.assertTrue(any(m == "POST" and "payment_runs?on_conflict=id" in u for m, u in calls))
        inc_upserts = [u for m, u in calls if m == "POST" and "incidents?on_conflict=id" in u]
        self.assertEqual(len(inc_upserts), len(result["incidents"]))
        self.assertGreaterEqual(len(inc_upserts), 2)


if __name__ == "__main__":
    unittest.main()
