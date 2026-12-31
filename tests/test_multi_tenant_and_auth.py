"""Pengujian isolasi multi-tenant, ID unik antar perusahaan, dan verifikasi RBAC/JWT server-side."""

from __future__ import annotations

import asyncio
import json
import os
import unittest
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import patch

from backend.api import app
from backend.rules import build_incident_id, scope_run_id
from backend.tools import get_store


def _asgi_request(
    method: str,
    path: str,
    body: bytes = b"",
    content_type: Optional[str] = None,
    authorization: Optional[str] = None,
    query_string: str = "",
) -> Tuple[int, Any]:
    async def _run() -> Tuple[int, bytes, str]:
        headers = [(b"host", b"testserver")]
        if content_type:
            headers.append((b"content-type", content_type.encode("utf-8")))
        if authorization:
            headers.append((b"authorization", authorization.encode("utf-8")))
        headers.append((b"content-length", str(len(body)).encode("utf-8")))

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method.upper(),
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("utf-8"),
            "query_string": query_string.encode("utf-8"),
            "headers": headers,
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }

        sent = False
        done_evt = asyncio.Event()
        status_code = 500
        resp_ctype = ""
        resp_chunks: List[bytes] = []

        async def receive() -> Dict[str, Any]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await done_evt.wait()
            return {"type": "http.disconnect"}

        async def send(message: Dict[str, Any]) -> None:
            nonlocal status_code, resp_ctype
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                for k, v in message.get("headers", []):
                    if k.lower() == b"content-type":
                        resp_ctype = v.decode("utf-8", errors="ignore")
            elif message["type"] == "http.response.body":
                resp_chunks.append(message.get("body", b""))
                if not message.get("more_body", False):
                    done_evt.set()

        await app(scope, receive, send)
        return status_code, b"".join(resp_chunks), resp_ctype

    code, raw, ctype = asyncio.run(_run())
    if "application/json" in ctype:
        return code, json.loads(raw.decode("utf-8"))
    return code, raw.decode("utf-8", errors="replace")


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


def _sample_fraud_invoices(prefix: str) -> List[Dict[str, Any]]:
    return [
        {
            "invoice_id": f"{prefix}-01",
            "vendor_name": f"PT {prefix} Satu",
            "amount": 47_500_000,
            "po_id": f"PO-{prefix}-01",
            "po_amount": 47_500_000,
            "gr_id": f"GR-{prefix}-01",
            "gr_amount": 30_000_000,
            "bank_account": f"BCA ****{prefix[-4:]}",
            "legacy_bank_account": "BCA ****1111",
            "bank_changed_days_ago": 3,
            "vendor_phone": "+62-21-7700-1234",
            "vendor_registered_days": 15,
            "approver_id": "MGR-OPS-01",
            "approved_time": "10:00",
            "email_domain": "vendor-c0.id",
            "official_domain": "vendor-co.id",
        },
        {
            "invoice_id": f"{prefix}-02",
            "vendor_name": f"CV {prefix} Dua",
            "amount": 48_000_000,
            "po_id": f"PO-{prefix}-02",
            "po_amount": 48_000_000,
            "gr_id": f"GR-{prefix}-02",
            "gr_amount": 48_000_000,
            "bank_account": f"BCA ****{prefix[-4:]}",
            "legacy_bank_account": "BRI ****2222",
            "bank_changed_days_ago": 3,
            "vendor_phone": "021-7700-1234",
            "vendor_registered_days": 200,
            "approver_id": "MGR-OPS-01",
            "approved_time": "10:15",
            "email_domain": "dua.id",
            "official_domain": "dua.id",
        },
    ]


class TestMultiTenantAndAuth(unittest.TestCase):
    def setUp(self) -> None:
        self.env_patcher = patch.dict(
            os.environ,
            {
                "GEMINI_API_KEY": "",
                "INVESTIGATOR_API_KEY": "",
                "RESOLVER_API_KEY": "",
                "VERIFIER_API_KEY": "",
                "GROQ_API_KEY": "",
                "CHALLENGER_API_KEY": "",
                "AUDIT_WEBHOOK_URL": "",
                "JELI_DISABLE_SUPABASE": "1",
                "JELI_ENFORCE_AUTH": "0",
            },
            clear=False,
        )
        self.env_patcher.start()

    def tearDown(self) -> None:
        self.env_patcher.stop()

    def test_root_route_serves_index_html(self) -> None:
        status, html = _asgi_request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("Jeli.html", html)

    def test_scoped_ids_prevent_pk_collision_across_tenants(self) -> None:
        self.assertEqual(scope_run_id("COMP-NLD-01", "PR-2026-W52"), "PR-2026-W52")
        self.assertEqual(build_incident_id("COMP-NLD-01", "PR-2026-W52", 1), "INC-2026-01")

        run_a = scope_run_id("COMP-ALPHA-1111", "PR-2026-W53-CUSTOM")
        run_b = scope_run_id("COMP-BETA-2222", "PR-2026-W53-CUSTOM")
        self.assertNotEqual(run_a, run_b)
        self.assertNotEqual(run_a, "PR-2026-W53-CUSTOM")

        inc_a = build_incident_id("COMP-ALPHA-1111", run_a, 1)
        inc_b = build_incident_id("COMP-BETA-2222", run_b, 1)
        self.assertNotEqual(inc_a, inc_b)
        self.assertNotEqual(inc_a, "INC-2026-01")

    def test_two_companies_have_isolated_stores_via_screen_endpoint(self) -> None:
        payload_a = {
            "run_id": "PR-2026-W53-CUSTOM",
            "invoices": _sample_fraud_invoices("ALPH1111"),
            "policy": {"company_id": "COMP-ALPHA-1111", "approval_limit": 50_000_000},
        }
        payload_b = {
            "run_id": "PR-2026-W53-CUSTOM",
            "invoices": _sample_fraud_invoices("BETA2222"),
            "policy": {"company_id": "COMP-BETA-2222", "approval_limit": 50_000_000},
        }

        st_a, res_a = _asgi_request(
            "POST",
            "/api/batches/screen",
            body=json.dumps(payload_a).encode("utf-8"),
            content_type="application/json",
        )
        st_b, res_b = _asgi_request(
            "POST",
            "/api/batches/screen",
            body=json.dumps(payload_b).encode("utf-8"),
            content_type="application/json",
        )

        self.assertEqual(st_a, 200)
        self.assertEqual(st_b, 200)
        self.assertNotEqual(res_a["run_id"], res_b["run_id"])
        self.assertNotEqual(
            res_a["incidents"][0]["incident_id"], res_b["incidents"][0]["incident_id"]
        )

        # Pastikan GET /api/incidents terisolasi per company_id
        list_a_st, list_a = _asgi_request(
            "GET", "/api/incidents", query_string="company_id=COMP-ALPHA-1111"
        )
        list_b_st, list_b = _asgi_request(
            "GET", "/api/incidents", query_string="company_id=COMP-BETA-2222"
        )
        self.assertEqual(list_a_st, 200)
        self.assertEqual(list_b_st, 200)
        self.assertEqual(list_a["count"], 1)
        self.assertEqual(list_b["count"], 1)
        self.assertNotEqual(
            list_a["incidents"][0]["incident_id"],
            list_b["incidents"][0]["incident_id"],
        )
        self.assertEqual(
            get_store("COMP-ALPHA-1111").policy.company_id, "COMP-ALPHA-1111"
        )
        self.assertEqual(
            get_store("COMP-BETA-2222").policy.company_id, "COMP-BETA-2222"
        )

    def test_server_side_jwt_and_rbac_enforcement_on_close_endpoint(self) -> None:
        # Siapkan incident untuk COMP-REAL-7777
        screen_payload = {
            "run_id": "PR-REAL-01",
            "invoices": _sample_fraud_invoices("REAL7777"),
            "policy": {"company_id": "COMP-REAL-7777", "approval_limit": 50_000_000},
        }
        st_s, res_s = _asgi_request(
            "POST",
            "/api/batches/screen",
            body=json.dumps(screen_payload).encode("utf-8"),
            content_type="application/json",
        )
        self.assertEqual(st_s, 200)
        inc_id = res_s["incidents"][0]["incident_id"]

        close_body = json.dumps(
            {
                "closed_by_name": "Staf AP",
                "closed_by_role": "AP_STAFF",
                "gates": {"hold": True, "call": True, "gr": True, "terima": True},
                "policy": {"company_id": "COMP-REAL-7777", "approval_limit": 50_000_000},
            }
        ).encode("utf-8")

        def _fake_supabase(req, timeout=4.5):
            url = req.full_url
            auth = req.headers.get("Authorization", "")
            if "/auth/v1/user" in url:
                if "tok-ap" in auth:
                    return _FakeHttpResponse(200, {"id": "uid-ap", "email": "ap@real.co.id"})
                if "tok-auditor" in auth:
                    return _FakeHttpResponse(200, {"id": "uid-aud", "email": "aud@real.co.id"})
                return _FakeHttpResponse(401, {"msg": "invalid jwt"})
            if "profiles?" in url:
                if "uid-ap" in url:
                    return _FakeHttpResponse(
                        200,
                        [
                            {
                                "id": "uid-ap",
                                "full_name": "Staf AP",
                                "email": "ap@real.co.id",
                                "company_id": "COMP-REAL-7777",
                                "role_code": "AP_STAFF",
                            }
                        ],
                    )
                return _FakeHttpResponse(
                    200,
                    [
                        {
                            "id": "uid-aud",
                            "full_name": "Auditor",
                            "email": "aud@real.co.id",
                            "company_id": "COMP-REAL-7777",
                            "role_code": "INTERNAL_AUDITOR",
                        }
                    ],
                )
            if "company_roles?" in url:
                if "AP_STAFF" in url:
                    return _FakeHttpResponse(
                        200,
                        [{"role_code": "AP_STAFF", "perms": {"upload": 1, "investigate": 1, "close": 0}}],
                    )
                return _FakeHttpResponse(
                    200,
                    [{"role_code": "INTERNAL_AUDITOR", "perms": {"upload": 0, "investigate": 1, "close": 1}}],
                )
            return _FakeHttpResponse(201, [])

        with patch.dict(
            os.environ,
            {
                "SUPABASE_URL": "https://example.supabase.co",
                "SUPABASE_KEY": "sb_publishable_test",
                "JELI_DISABLE_SUPABASE": "",
                "JELI_ENFORCE_AUTH": "1",
            },
            clear=False,
        ), patch("urllib.request.urlopen", side_effect=_fake_supabase):
            # 1. Tanpa Authorization header -> 401
            st_noauth, _ = _asgi_request(
                "POST",
                f"/api/incidents/{inc_id}/close",
                body=close_body,
                content_type="application/json",
            )
            self.assertEqual(st_noauth, 401)

            # 2. Staf AP (close=0) mencoba menutup kasus -> 403 Forbidden
            st_ap, err_ap = _asgi_request(
                "POST",
                f"/api/incidents/{inc_id}/close",
                body=close_body,
                content_type="application/json",
                authorization="Bearer tok-ap",
            )
            self.assertEqual(st_ap, 403)
            self.assertIn("403 Forbidden", err_ap["detail"])

            # 3. Auditor Internal (close=1) menutup kasus -> 200 CLOSED + SHA-256
            st_aud, ok_aud = _asgi_request(
                "POST",
                f"/api/incidents/{inc_id}/close",
                body=close_body,
                content_type="application/json",
                authorization="Bearer tok-auditor",
            )
            self.assertEqual(st_aud, 200)
            self.assertEqual(ok_aud["status"], "CLOSED")
            self.assertEqual(len(ok_aud["verifier"]["sha256_seal"]), 64)


if __name__ == "__main__":
    unittest.main()
