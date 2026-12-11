"""Run with:  python -m unittest tests.test_db -v

Part 1 needs no database. Part 2 (RealDatabase) runs only when DATABASE_URL is
set and psycopg is installed; it writes rows for a throwaway tenant
'test_db_tenant' and deletes them again at the end.
"""
import asyncio
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from vaani import db
from vaani.settings import settings
from vaani.tenant import CallState, Lead, Tenant

TEST_TENANT = "test_db_tenant"


def make_tenant() -> Tenant:
    return Tenant(tenant_id=TEST_TENANT, business={"name": "DB Test", "location": "Testpur"},
                  agent={}, phrases={})


def make_call(call_id: str, summary: str, started_at: float, direction: str = "webrtc_test") -> CallState:
    lead = Lead(phone="+911111111111", shop_name="Test Shop", city="Testpur",
                form_answers={"business_type": "dealer"}, gender="male")
    state = CallState(tenant_id=TEST_TENANT, lead=lead, direction=direction,
                      call_id=call_id, started_at=started_at, ended_at=started_at + 60)
    state.events = [{"t": 0.5, "kind": "config", "pipeline": "gemini_live", "live_model": "gemini-3.8-live"}]
    state.transcript = [{"role": "assistant", "content": "नमस्ते सर"}]
    state.extraction = {"summary": summary}
    return state


class WithoutDatabase(unittest.TestCase):
    def test_call_config_is_taken_from_the_config_event(self):
        state = make_call("x", "s", time.time())
        self.assertEqual(db.call_config(state), {"pipeline": "gemini_live", "live_model": "gemini-3.8-live"})

    def test_call_config_is_empty_without_the_event(self):
        state = make_call("x", "s", time.time())
        state.events = []
        self.assertEqual(db.call_config(state), {})

    def test_everything_is_off_without_database_url(self):
        with mock.patch.object(db, "settings", SimpleNamespace(database_url="")):
            self.assertFalse(db.enabled())
            self.assertFalse(asyncio.run(db.save_call(make_tenant(), make_call("x", "s", time.time()))))
            self.assertIsNone(asyncio.run(db.last_call_summary(TEST_TENANT, "+911111111111")))

    def test_unknown_direction_is_not_saved(self):
        with mock.patch.object(db, "settings", SimpleNamespace(database_url="postgresql://unused")):
            state = make_call("x", "s", time.time(), direction="sideways")
            self.assertFalse(asyncio.run(db.save_call(make_tenant(), state)))

    def test_a_dead_database_does_not_raise(self):
        # Port 1 has nothing listening: the save must fail quietly, not crash the call.
        with mock.patch.object(db, "settings", SimpleNamespace(database_url="postgresql://x:y@127.0.0.1:1/none")):
            try:
                import psycopg  # noqa: F401
            except ImportError:
                self.skipTest("psycopg not installed")
            self.assertFalse(asyncio.run(db.save_call(make_tenant(), make_call("x", "s", time.time()))))


def _psycopg_installed() -> bool:
    try:
        import psycopg  # noqa: F401
        return True
    except ImportError:
        return False


@unittest.skipUnless(settings.database_url and _psycopg_installed(), "DATABASE_URL not set or psycopg not installed")
class RealDatabase(unittest.TestCase):
    def tearDown(self):
        with db._connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM calls WHERE tenant_id = %s", (TEST_TENANT,))
            cur.execute("DELETE FROM customers WHERE tenant_id = %s", (TEST_TENANT,))
            cur.execute("DELETE FROM tenants WHERE id = %s", (TEST_TENANT,))

    def test_save_twice_then_read_the_latest_summary(self):
        now = time.time()
        old = make_call("dbtest_old", "Busy, call Monday.", now - 86400)
        new = make_call("dbtest_new", "Wants 16 mm submersible samples.", now)
        self.assertTrue(asyncio.run(db.save_call(make_tenant(), old)))
        self.assertTrue(asyncio.run(db.save_call(make_tenant(), new)))
        self.assertTrue(asyncio.run(db.save_call(make_tenant(), new)))   # saving again changes nothing

        last = asyncio.run(db.last_call_summary(TEST_TENANT, "+911111111111"))
        self.assertEqual(last["summary"], "Wants 16 mm submersible samples.")

        with db._connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM customers WHERE tenant_id = %s", (TEST_TENANT,))
            self.assertEqual(cur.fetchone()[0], 1)      # same phone = same customer
            cur.execute("SELECT count(*), max(config->>'pipeline') FROM calls WHERE tenant_id = %s", (TEST_TENANT,))
            self.assertEqual(cur.fetchone(), (2, "gemini_live"))

    def test_unknown_phone_has_no_summary(self):
        self.assertIsNone(asyncio.run(db.last_call_summary(TEST_TENANT, "+910000000001")))


if __name__ == "__main__":
    unittest.main()
