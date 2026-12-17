"""The public website (run_site.py) and the tenant it runs (tenants/vaani, vaani/demo.py).
Run with:  python -m unittest tests.test_site -v"""
import asyncio
import json
import os
import re
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

import run_site
from vaani import bot, demo, postcall, profiles, prompt
from vaani.settings import LANGUAGES, ROOT, settings
from vaani.tenant import CallState, Lead, Tenant

SDP = "v=0\r\n"


class FakeConnection:
    """Stands in for Pipecat's WebRTC connection: no network, no call."""
    fail = False

    def __init__(self, *_, **__):
        self.sent = []

    async def initialize(self, sdp, type):
        if self.fail:
            raise ValueError("bad sdp")

    def get_answer(self):
        return {"sdp": "a=candidate:1 1 udp 99 10.0.0.5 40000 typ host\r\n", "type": "answer", "pc_id": "x"}


class Site(unittest.TestCase):
    def setUp(self):
        for store in (run_site._live, run_site._results, run_site._by_visitor, run_site._today):
            store.clear()
        self.ran = []

        async def fake_run(call, connection, language):     # a call that stays on the line
            self.ran.append((call, language))

        for target, name, value in (
                (run_site, "_run", fake_run), (FakeConnection, "fail", False),
                ("pipecat.transports.smallwebrtc.connection.SmallWebRTCConnection", None, FakeConnection)):
            p = mock.patch(target, value) if name is None else mock.patch.object(target, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.web = TestClient(run_site.app)                 # no "with": no warm-up in unit tests

    def settings(self, **changed):
        base = {k: getattr(settings, k) for k in ("site_max_calls", "site_calls_per_hour", "site_calls_per_day",
                                                  "site_contact_url", "site_public_ip", "stun_url", "demo_calls_dir")}
        p = mock.patch.object(run_site, "settings", SimpleNamespace(**(base | changed)))
        p.start()
        self.addCleanup(p.stop)

    def call(self, **body):
        return self.web.post("/api/try", json={"sdp": SDP, "language": "hi-IN"} | body)

    # ---- what a stranger can reach
    def test_only_these_addresses_exist(self):
        paths = {r.path for r in run_site.app.routes}
        self.assertEqual(paths, {"/", "/audio", "/api/try", "/api/try/{call}", "/healthz"})
        for private in ("/calls", "/sales", "/api/calls", "/api/offer", "/docs", "/openapi.json"):
            self.assertEqual(self.web.get(private).status_code, 404, private)

    def test_a_visitor_cannot_choose_another_tenant(self):
        self.assertEqual(run_site.TENANT_ID, "vaani")
        self.assertEqual(set(run_site.TryRequest.model_fields), {"sdp", "language"})
        self.assertEqual(self.call(tenant_id="demo_wires").status_code, 200)     # the extra field is ignored
        self.assertEqual(self.ran[0][1], "hi-IN")

    def test_the_site_names_no_real_client(self):
        for f in [*(ROOT / "site").rglob("*.html"), *(ROOT / "site").rglob("*.json"), ROOT / "tenants/vaani/config.json"]:
            self.assertIsNone(re.search(r"private-client-name", f.read_text(encoding="utf-8"), re.I), f.name)

    # ---- limits
    def test_unknown_language_is_refused(self):
        self.assertEqual(self.call(language="xx").status_code, 400)
        self.assertEqual(self.ran, [])

    def test_the_lines_can_be_busy(self):
        self.settings(site_max_calls=2)
        self.assertEqual([self.call().status_code for _ in range(3)], [200, 200, 503])
        run_site._live.pop()                                # one visitor hangs up
        self.assertEqual(self.call().status_code, 200)

    def test_one_visitor_has_an_hourly_limit(self):
        self.settings(site_max_calls=99, site_calls_per_hour=2)
        self.assertEqual([self.call().status_code for _ in range(3)], [200, 200, 429])
        run_site._admit("someone else", time.time())        # does not raise
        run_site._admit("testclient", time.time() + 3601)   # an hour later

    def test_all_visitors_share_a_daily_limit(self):
        self.settings(site_max_calls=99, site_calls_per_hour=99, site_calls_per_day=2)
        self.assertEqual([self.call().status_code for _ in range(3)], [200, 200, 503])

    def test_a_broken_offer_frees_the_line(self):
        FakeConnection.fail = True
        self.assertEqual(self.call().status_code, 400)
        self.assertEqual(run_site._live, set())

    def test_a_huge_offer_is_refused(self):
        self.assertEqual(self.call(sdp="x" * 20_001).status_code, 422)

    # ---- the summary
    def test_only_the_secret_id_opens_a_summary(self):
        call = self.call().json()["call"]
        self.assertGreaterEqual(len(call), 20)
        self.assertEqual(self.web.get(f"/api/try/{call}").json(), {"status": "live", "summary": None, "error": None})
        self.assertEqual(self.web.get("/api/try/guess").status_code, 404)

    # ---- the page
    def test_every_page_has_its_own_nonce_and_no_gaps(self):
        a, b = self.web.get("/"), self.web.get("/")
        nonces = [re.search(r"script-src 'nonce-([^']+)'", r.headers["content-security-policy"])[1] for r in (a, b)]
        self.assertNotEqual(*nonces)
        self.assertIn(f'<script nonce="{nonces[0]}">', a.text)
        self.assertNotIn("__", re.sub(r"[\w]*__proto__", "", a.text))     # no placeholder left
        self.assertIsNone(re.search(r"\sstyle=|\son\w+=", a.text))        # our own policy would block these

    def test_the_language_bar_has_every_language_and_starts_in_english(self):
        page = self.web.get("/").text
        bar = re.search(r"const codes = \[(.*?)\]", page)[1].replace("HOME", "'en-IN'")
        self.assertEqual(set(re.findall(r"'(\w\w-IN)'", bar)), set(LANGUAGES))
        self.assertIn("const HOME = 'en-IN'", page)

    def test_a_setting_cannot_close_the_script_tag(self):
        self.settings(site_contact_url="</script><script>alert(1)</script>")
        self.assertNotIn("</script><script>alert", self.web.get("/").text)

    def samples(self):
        return [s for code in LANGUAGES for s in self.web.get(f"/audio/{code}.json").json()]

    def test_every_language_has_all_three_sample_calls(self):
        for code in LANGUAGES:
            with self.subTest(code):
                calls = self.web.get(f"/audio/{code}.json").json()
                self.assertEqual([c["story"] for c in calls], ["new-shop", "follow-up", "do-not-call"])
                self.assertEqual({c["language"] for c in calls}, {code})

    def test_the_sample_player_has_what_it_animates(self):
        for s in self.samples():
            with self.subTest(s["file"]):
                self.assertAlmostEqual(len(s["levels"]), s["seconds"] * 10, delta=2)     # loudness, ten a second
                self.assertIn(s["kind"], ("order", "sample", "dnc"))
                self.assertEqual(s["transcript"][0]["start"], 0)
                for a, b in zip(s["transcript"], s["transcript"][1:]): self.assertLess(a["end"], b["start"])
                for t in s["transcript"]:
                    self.assertLess(t["start"], t["end"])
                    if s["language"] != "en-IN": self.assertGreater(len(t["en"]), 3)          # English subtitle for every line
                self.assertTrue(any(t.get("event") for t in s["transcript"]))

    def test_motion_can_be_stopped_and_respects_the_system_setting(self):
        page = self.web.get("/").text
        self.assertIn("prefers-reduced-motion", page); self.assertIn('id="motion"', page)

    def test_the_sample_calls_exist(self):
        samples = self.samples()
        self.assertTrue(samples)
        for s in samples:
            self.assertEqual(self.web.get("/audio/" + s["file"]).status_code, 200)
            self.assertTrue(all(t["text"] and t["speaker"] in ("agent", "customer") for t in s["transcript"]))

    # ---- on the server
    def test_public_address_replaces_the_private_one(self):
        self.settings(site_public_ip="203.0.113.7")
        self.assertIn(" 203.0.113.7 40000 typ host", self.call().json()["sdp"])
        self.assertEqual(run_site.with_public_ip("same", ""), "same")

    def test_call_texts_are_deleted_after_30_days(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d, "old.json"), Path(d, "new.json")
            old.write_text("{}"), new.write_text("{}")
            os.utime(old, (time.time() - 31 * 86400,) * 2)
            self.assertEqual(run_site.delete_old_texts(Path(d), time.time()), 1)
            self.assertEqual([f.name for f in Path(d).iterdir()], ["new.json"])


class GeminiRefuses(unittest.IsolatedAsyncioTestCase):
    """16 Dec: with the quota used up the caller heard 213 s of silence, because Pipecat only logged it."""

    async def refuse(self, disconnecting):
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        from vaani import services

        with mock.patch.object(services, "_gemini_key", return_value="test-key"):
            llm = services.build_gemini_live("gemini-3.8-live", "Kore", "local", "hi-IN")
        llm._disconnecting = disconnecting
        with mock.patch.object(GeminiLiveLLMService, "_connection_task_handler",
                               mock.AsyncMock(side_effect=RuntimeError("1011 quota"))), \
                mock.patch.object(llm, "push_error", mock.AsyncMock()) as push_error:
            await llm._connection_task_handler(SimpleNamespace())
        return push_error

    async def test_a_refused_connection_is_reported(self):
        push_error = await self.refuse(disconnecting=False)
        self.assertIn("1011 quota", push_error.call_args.kwargs["error_msg"])

    async def test_our_own_hang_up_is_not_an_error(self):
        (await self.refuse(disconnecting=True)).assert_not_called()


class VaaniTenant(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tenant = Tenant.load("vaani")
        self.state = CallState(tenant_id="vaani", lead=Lead(phone="", language="en-IN"))

    def tools(self, finish=None):
        async def nothing(*_):
            pass
        return {t.name: t for t in demo.build_tools(self.tenant, self.state, finish or nothing)}

    async def use(self, name, **arguments):
        result = mock.AsyncMock()
        await self.tools()[name].handler(SimpleNamespace(arguments=arguments, result_callback=result))
        return result.call_args.args[0]

    def test_profiles(self):
        self.assertIs(profiles.get(self.tenant.profile), demo)
        dealer = Tenant.load("demo_wires")                   # no "profile" in its config: unchanged
        self.assertIs(profiles.get(dealer.profile).compile_system_prompt, prompt.compile_system_prompt)
        self.assertIs(profiles.get(dealer.profile).extract, postcall.extract)
        with self.assertRaises(ValueError):
            profiles.get("nonsense")

    def test_every_language_has_all_its_lines(self):
        keys = set(self.tenant.phrases)
        self.assertEqual(set(self.tenant.phrases_by_language) | {"hi-IN"}, set(LANGUAGES))
        for code, lines in self.tenant.phrases_by_language.items():
            self.assertEqual(set(lines), keys, code)
            self.assertEqual(len(lines["idle_check"]), 2, code)
            self.assertTrue(all(lines.values()), code)

    def test_prompt(self):
        for code in LANGUAGES:
            text = demo.compile_system_prompt(self.tenant, Lead(phone="", language=code))
            self.assertLess(len(text), 6500)                 # resent on every turn
            self.assertIn("Never ask for a name, phone number", text)
            self.assertIn("feminine" if code == "hi-IN" else LANGUAGES[code], text)

    def test_it_has_no_dealer_tools(self):
        self.assertEqual(set(self.tools()), {"show_on_screen", "show_contact_button", "end_call"})

    async def test_cards_reach_only_this_visitors_page(self):
        mine, other = [], []
        with mock.patch.dict(demo.SCREENS, {self.state.call_id: mine.append, "other": other.append}, clear=True):
            self.assertEqual(await self.use("show_on_screen", card="dashboard"), {"ok": True})
            self.assertEqual(await self.use("show_on_screen", card="<script>"), {"ok": False})
        self.assertEqual((mine, other), ([{"type": "card", "card": "dashboard"}], []))

    async def test_the_contact_button_never_claims_that_something_was_sent(self):
        answer = await self.use("show_contact_button", need="clinic reminders")
        self.assertIn("nothing", answer["sent_to_us"])

    async def test_asking_for_vaani_decides_the_outcome(self):
        await self.use("show_contact_button", need="clinic reminders")
        answer = await self.use("end_call", outcome="other")
        self.assertEqual(self.state.end_reason, "wants_onboarding")
        self.assertEqual(answer["say_exactly_then_stop"], self.tenant.phrases["closing_success"])
        with mock.patch.object(postcall, "extract", mock.AsyncMock(return_value={"disposition": "curious", "score": "warm"})):
            record = await demo.extract(self.tenant, self.state)
        self.assertEqual((record["disposition"], record["score"]), ("wants_onboarding", "hot"))

    async def test_a_visitor_has_no_memory_and_no_database_row(self):
        with mock.patch.object(bot.db, "enabled", side_effect=AssertionError("must not ask the database")):
            self.assertEqual(await bot._recall("vaani", ""), (0, None))


if __name__ == "__main__":
    unittest.main()
