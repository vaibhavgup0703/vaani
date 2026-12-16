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
            self.assertEqual(asyncio.run(db.customer_history(TEST_TENANT, "+911111111111")), [])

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
            self.assertEqual(asyncio.run(db.customer_history(TEST_TENANT, "+911111111111")), [])
            self.assertFalse(asyncio.run(db.reachable()))

    def test_a_dead_database_does_not_stop_the_server_from_starting(self):
        import tempfile
        from pathlib import Path

        from vaani import store
        state = make_call("x", "s", time.time())
        state.log("db_saved", ok=False)
        with tempfile.TemporaryDirectory() as folder, \
                mock.patch.object(db, "settings", SimpleNamespace(database_url="postgresql://x:y@127.0.0.1:1/none")):
            store.save_call(state, Path(folder))
            self.assertEqual(asyncio.run(db.save_missed_calls(Path(folder))), 0)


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

    def test_customer_history_is_newest_first_limited_and_per_customer(self):
        now = time.time()
        for i in range(4):
            self.assertTrue(asyncio.run(db.save_call(make_tenant(), make_call(f"dbtest_h{i}", f"call {i}", now - 86400 * i))))
        failed = make_call("dbtest_noext", "x", now + 60)
        failed.extraction = None                             # summary failed: nothing to remember
        self.assertTrue(asyncio.run(db.save_call(make_tenant(), failed)))

        rows = asyncio.run(db.customer_history(TEST_TENANT, "+911111111111", limit=3))
        self.assertEqual([r["extraction"]["summary"] for r in rows], ["call 0", "call 1", "call 2"])
        self.assertGreater(rows[0]["started_at"], rows[1]["started_at"])
        self.assertEqual(asyncio.run(db.customer_history(TEST_TENANT, "+910000000001")), [])
        self.assertEqual(asyncio.run(db.customer_history("another_tenant", "+911111111111")), [])

    def save(self, call_id: str, days_ago: float, disposition: str | None, phone: str = "+911111111111", **fields):
        state = make_call(call_id, "s", time.time() - 86400 * days_ago)
        state.lead.phone = phone
        state.extraction = {"disposition": disposition, "summary": "s", **fields} if disposition else None
        self.assertTrue(asyncio.run(db.save_call(make_tenant(), state)))

    def test_dashboard_list_is_newest_first_and_per_tenant(self):
        self.save("dbtest_a", 2, "callback")
        self.save("dbtest_b", 1, None)                       # no summary: still listed
        rows = asyncio.run(db.list_calls(TEST_TENANT))
        self.assertEqual([r["id"] for r in rows], ["dbtest_b", "dbtest_a"])
        self.assertEqual((rows[1]["phone"], rows[1]["shop_name"]), ("+911111111111", "Test Shop"))
        self.assertEqual(rows[1]["extraction"]["disposition"], "callback")
        self.assertEqual(len(asyncio.run(db.list_calls(TEST_TENANT, limit=1))), 1)
        self.assertEqual(asyncio.run(db.list_calls("another_tenant")), [])

    def test_dashboard_one_call_belongs_to_its_tenant(self):
        self.save("dbtest_a", 1, "callback")
        call = asyncio.run(db.get_call(TEST_TENANT, "dbtest_a"))
        self.assertEqual(call["transcript"], [{"role": "assistant", "content": "नमस्ते सर"}])
        self.assertEqual(call["config"]["pipeline"], "gemini_live")
        self.assertIsNone(asyncio.run(db.get_call("another_tenant", "dbtest_a")))
        self.assertIsNone(asyncio.run(db.get_call(TEST_TENANT, "nope")))

    def test_price_list_due(self):
        self.save("dbtest_1a", 5, "sample_requested", "+911111111101")     # asked twice: listed once, latest call
        self.save("dbtest_1b", 3, "sample_requested", "+911111111101")
        self.save("dbtest_1c", 1, "incomplete", "+911111111101")           # a cut call changes nothing
        self.save("dbtest_2a", 5, "sample_requested", "+911111111102")     # said no / do not call later
        self.save("dbtest_2b", 1, "dnc", "+911111111102")
        self.save("dbtest_3a", 5, "not_interested", "+911111111103")       # said no first, asked later
        self.save("dbtest_3b", 2, "sample_requested", "+911111111103")
        self.save("dbtest_4a", 1, "callback", "+911111111104")             # never asked
        self.assertEqual([r["id"] for r in asyncio.run(db.price_list_due(TEST_TENANT))], ["dbtest_3b", "dbtest_1b"])

    def test_calls_missed_while_the_database_was_down_are_added_later(self):
        import tempfile
        from pathlib import Path

        from vaani import store
        now = time.time()
        with tempfile.TemporaryDirectory() as folder:
            def write(call_id, days_ago, saved, shop):
                state = make_call(call_id, "s", now - 86400 * days_ago)
                state.lead.shop_name = shop
                if saved is not None:
                    state.log("db_saved", ok=saved)
                store.save_call(state, Path(folder))
                return state
            write("dbtest_old", 9, None, "Before the database")      # no db_saved event: not ours to import
            write("dbtest_m1", 3, False, "Old name")
            write("dbtest_m2", 2, False, "Old name")
            self.assertTrue(asyncio.run(db.save_call(make_tenant(), write("dbtest_ok", 1, True, "New name"))))
            (Path(folder) / "broken.json").write_text('"db_saved" {', encoding="utf-8")

            with mock.patch.object(Tenant, "load", return_value=make_tenant()):
                self.assertEqual(asyncio.run(db.save_missed_calls(Path(folder))), 2)
                self.assertEqual(asyncio.run(db.save_missed_calls(Path(folder))), 0)     # nothing twice
        rows = asyncio.run(db.list_calls(TEST_TENANT))
        self.assertEqual([r["id"] for r in rows], ["dbtest_ok", "dbtest_m2", "dbtest_m1"])
        self.assertEqual(rows[0]["shop_name"], "New name")           # an older call must not undo newer details
        self.assertEqual(rows[2]["extraction"], {"summary": "s"})

    def test_dashboard_reads_raise_when_the_database_is_down(self):
        # Unlike the call path: the page must say "database down", not show an empty list.
        with mock.patch.object(db, "settings", SimpleNamespace(database_url="postgresql://x:y@127.0.0.1:1/none")):
            import psycopg
            with self.assertRaises(psycopg.OperationalError):
                asyncio.run(db.list_calls(TEST_TENANT))


if __name__ == "__main__":
    unittest.main()
