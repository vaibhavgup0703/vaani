"""Run with:  python -m unittest tests.test_dashboard -v

The /calls dashboard: who gets in, and what the page is given. No database needed
(the SQL is tested in test_db.py)."""
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from vaani import dashboard

PASSWORD = "test-only-password"
WHEN = datetime(2026, 12, 11, 6, 0, tzinfo=timezone.utc)
ROW = {"id": "abc123", "direction": "webrtc_test", "started_at": WHEN, "ended_at": None, "shop_name": "Test Shop",
       "phone": "+911111111111", "city": None, "contact_name": None, "extraction": {"disposition": "sample_requested"}}


class DashboardCase(unittest.TestCase):
    password = PASSWORD

    def setUp(self):
        dashboard._sessions.clear()
        dashboard._failures.clear()
        self.list_calls = mock.AsyncMock(return_value=[ROW])
        self.due = mock.AsyncMock(return_value=[ROW])
        self.get_call = mock.AsyncMock(return_value=None)
        for target, name, value in (
            (dashboard, "settings", SimpleNamespace(dashboard_password=self.password, dashboard_tenant="demo_wires")),
            (dashboard.db, "enabled", lambda: True),
            (dashboard.db, "list_calls", self.list_calls),
            (dashboard.db, "price_list_due", self.due),
            (dashboard.db, "get_call", self.get_call),
            (dashboard, "_dnc_numbers", lambda: set()),
            (dashboard, "WRONG_PASSWORD_WAIT_S", 0),
        ):
            p = mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.app = FastAPI()
        self.app.include_router(dashboard.router)
        self.pc = self.client()

    def client(self, host="127.0.0.1", scheme="http"):
        return TestClient(self.app, base_url=f"{scheme}://testserver", client=(host, 5000))

    def login(self, client, password=PASSWORD):
        return client.post("/api/dashboard/login", json={"password": password})


class WhoGetsIn(DashboardCase):
    def test_nothing_without_login(self):
        for path in ("/api/calls", "/api/calls/abc123"):
            self.assertEqual(self.pc.get(path).status_code, 401, path)
        self.list_calls.assert_not_called()
        self.get_call.assert_not_called()

    def test_login_opens_it_and_logout_closes_it(self):
        r = self.login(self.pc)
        self.assertEqual(r.status_code, 200)
        cookie = r.headers["set-cookie"].lower()
        self.assertIn("httponly", cookie)
        self.assertIn("samesite=strict", cookie)
        self.assertEqual(self.pc.get("/api/calls").status_code, 200)

        stolen = dict(self.pc.cookies)
        self.assertEqual(self.pc.post("/api/dashboard/logout").status_code, 200)
        other = self.client()
        other.cookies.update(stolen)                     # an old cookie must be dead on the server too
        self.assertEqual(other.get("/api/calls").status_code, 401)

    def test_wrong_password(self):
        r = self.login(self.pc, "wrong-password-123")
        self.assertEqual(r.status_code, 401)
        self.assertNotIn("set-cookie", r.headers)
        self.assertNotIn("wrong-password-123", r.text)

    def test_guessing_is_blocked_after_a_few_tries(self):
        for _ in range(dashboard.MAX_FAILURES):
            self.assertEqual(self.login(self.pc, "guess").status_code, 401)
        self.assertEqual(self.login(self.pc).status_code, 429)          # even the right one has to wait
        self.assertEqual(self.login(self.client(host="::1")).status_code, 200)   # others are not locked out

    def test_session_expires(self):
        self.login(self.pc)
        for token in dashboard._sessions:
            dashboard._sessions[token] = 0
        self.assertEqual(self.pc.get("/api/calls").status_code, 401)

    def test_other_devices_need_https(self):
        phone = self.client(host="192.168.1.20")
        for r in (phone.get("/calls"), self.login(phone), phone.get("/api/calls")):
            self.assertEqual(r.status_code, 403)
            self.assertIn("--https", r.json()["detail"])
        phone = self.client(host="192.168.1.20", scheme="https")
        r = self.login(phone)
        self.assertEqual(r.status_code, 200)
        self.assertIn("secure", r.headers["set-cookie"].lower())
        self.assertEqual(phone.get("/api/calls").status_code, 200)


class OffWithoutAGoodPassword(DashboardCase):
    password = ""

    def test_no_password_means_off(self):
        r = self.login(self.pc, "")
        self.assertEqual(r.status_code, 503)
        self.assertIn("DASHBOARD_PASSWORD", r.json()["detail"])

    def test_short_password_means_off(self):
        dashboard.settings.dashboard_password = "short"
        self.assertEqual(self.login(self.pc, "short").status_code, 503)


class WhatThePageGets(DashboardCase):
    def setUp(self):
        super().setUp()
        self.login(self.pc)

    def test_list_is_for_the_configured_tenant_only(self):
        r = self.pc.get("/api/calls?tenant_id=another_tenant")
        self.assertEqual(r.json()["calls"][0]["shop_name"], "Test Shop")
        self.assertEqual(self.list_calls.await_args.args[0], "demo_wires")
        self.assertEqual(self.due.await_args.args[0], "demo_wires")

    def test_a_broken_database_is_an_error_not_an_empty_list(self):
        self.list_calls.side_effect = OSError("connection to postgresql://user:secret@host failed")
        r = self.pc.get("/api/calls")
        self.assertEqual(r.status_code, 503)
        self.assertNotIn("secret", r.text)

    def test_database_switched_off(self):
        with mock.patch.object(dashboard.db, "enabled", lambda: False):
            r = self.pc.get("/api/calls")
        self.assertEqual(r.status_code, 503)
        self.assertIn("DATABASE_URL", r.json()["detail"])

    def test_do_not_call_numbers_are_not_in_the_to_send_list(self):
        with mock.patch.object(dashboard, "_dnc_numbers", lambda: {ROW["phone"]}):
            body = self.pc.get("/api/calls").json()
        self.assertEqual(body["to_send"], [])
        self.assertEqual(len(body["calls"]), 1)          # the call itself is still listed

    def test_one_call(self):
        self.assertEqual(self.pc.get("/api/calls/nope").status_code, 404)
        self.get_call.return_value = {
            **ROW, "ended_by": "agent_end_call", "end_reason": None, "config": {"pipeline": "gemini_live"},
            "transcript": None,
            "events": [{"t": 0, "kind": "config"}, {"t": 0.1, "kind": "memory", "calls": 1, "note": "Last call 2 Dec."}]}
        body = self.pc.get("/api/calls/abc123").json()
        self.assertEqual(self.get_call.await_args.args, ("demo_wires", "abc123"))
        self.assertEqual(body["memory"], "Last call 2 Dec.")
        self.assertEqual(body["transcript"], [])          # old test rows have NULL here
        self.assertNotIn("events", body)

    def test_page_is_locked_down(self):
        r = self.pc.get("/calls")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.headers["cache-control"], "no-store")
        self.assertIn("default-src 'none'", r.headers["content-security-policy"])
        self.assertEqual(self.pc.get("/api/calls").headers["cache-control"], "no-store")

    def test_page_never_builds_html_from_call_text(self):
        page = (Path(dashboard.__file__).parent / "dashboard.html").read_text(encoding="utf-8")
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write"):
            self.assertNotIn(bad, page)


class Outcomes(unittest.TestCase):
    def test_every_outcome_has_a_name_on_the_page(self):
        from vaani.postcall import SCHEMA
        page = (Path(dashboard.__file__).parent / "dashboard.html").read_text(encoding="utf-8")
        for outcome in SCHEMA["properties"]["disposition"]["enum"]:
            self.assertIn(f"{outcome}: '", page)


class OnTheTestServer(unittest.TestCase):
    def test_run_webrtc_serves_it(self):
        import run_webrtc
        self.assertEqual(TestClient(run_webrtc.app, client=("127.0.0.1", 5000)).get("/calls").status_code, 200)


if __name__ == "__main__":
    unittest.main()
