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

import httpx
from fastapi.testclient import TestClient
from loguru import logger

import run_site
from vaani import bot, contact, demo, postcall, profiles, prompt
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
                                                  "site_contact_email", "site_contact_telegram", "site_public_ip",
                                                  "stun_url", "demo_calls_dir")}
        p = mock.patch.object(run_site, "settings", SimpleNamespace(**(base | changed)))
        p.start()
        self.addCleanup(p.stop)

    def call(self, **body):
        return self.web.post("/api/try", json={"sdp": SDP, "language": "hi-IN"} | body)

    # ---- what a stranger can reach
    def test_only_these_addresses_exist(self):
        paths = {r.path for r in run_site.app.routes}
        self.assertEqual(paths, {"/", "/audio", "/api/try", "/api/try/{call}", "/api/contact", "/healthz"})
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
        self.settings(site_contact_email="</script><script>alert(1)</script>")
        self.assertNotIn("</script><script>alert", self.web.get("/").text)

    def test_the_contact_form_is_on_the_page_and_no_phone_number_of_ours(self):
        self.settings(site_contact_email="hello@example.com", site_contact_telegram="example_bot")
        page = self.web.get("/").text
        for part in ('id="contactForm"', 'name="business"', 'name="phone"', 'name="email"', 'maxlength="500"',
                     'name="website"', 'id="messageCount"', "fetch('/api/contact'"):
            self.assertIn(part, page)
        config = json.loads(re.search(r"const CONFIG = (.*);\n", page)[1])
        self.assertEqual((config["contactEmail"], config["contactTelegram"]), ("hello@example.com", "example_bot"))
        self.assertNotIn("tel:", page)
        mobiles = set(re.findall(r"(?<!\d)[6-9]\d{4} ?\d{5}(?!\d)", page))
        self.assertEqual(mobiles, {"98765 43210"})          # only the made-up example in the form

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

    def test_the_server_keeps_its_logs_30_days_only(self):
        """The site's log holds visitors' IP addresses (personal data): setup.sh limits how long it is kept,
        but only on a server of its own, never on one that already runs another website."""
        setup = (ROOT / "deploy" / "setup.sh").read_text(encoding="utf-8")
        block = setup[setup.index("journald.conf.d"):]
        self.assertIn("MaxRetentionSec=30day", block)
        self.assertIn("MaxFileSec=1day", block)             # whole files are deleted: one per day keeps it near 30
        self.assertLess(setup.index("serves_only_vaani() {"), setup.index("if serves_only_vaani; then"))
        self.assertLess(setup.index("caddy validate"), setup.index("if serves_only_vaani; then"))  # after our Caddy file

    def test_caddys_sample_page_goes_even_after_an_interrupted_first_install(self):
        """A first run stopped before step 6 left Caddy's sample page; the next run saw Caddy already
        installed and kept it. The sample is recognised by the package's own checksum instead."""
        setup = (ROOT / "deploy" / "setup.sh").read_text(encoding="utf-8")
        self.assertIn("dpkg-query -W -f='${Conffiles}", setup)
        self.assertIn('if [ -z "$HAD_CADDY" ] || caddy_sample; then', setup)
        self.assertNotIn('[ -n "$HAD_CADDY" ] || : > "$MAIN"', setup)

    def test_call_texts_are_deleted_after_30_days(self):
        with tempfile.TemporaryDirectory() as d:
            old, new = Path(d, "old.json"), Path(d, "new.json")
            old.write_text("{}"), new.write_text("{}")
            os.utime(old, (time.time() - 31 * 86400,) * 2)
            self.assertEqual(run_site.delete_old_texts(Path(d), time.time()), 1)
            self.assertEqual([f.name for f in Path(d).iterdir()], ["new.json"])


class Contact(unittest.TestCase):
    """The "Contact us" form: what is kept, what reaches Telegram, and what is refused."""
    GOOD = {"business": "Dental clinic, Indore", "phone": "98765 43210", "email": "a@b.in",
            "message": "Remind patients of appointments"}

    def setUp(self):
        contact._by_visitor.clear()
        contact._today.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "messages.jsonl"
        self.notify = mock.AsyncMock(return_value=True)
        for name, value in (("FILE", self.file), ("notify", self.notify)):
            p = mock.patch.object(contact, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.web = TestClient(run_site.app)

    def send(self, **changed):
        return self.web.post("/api/contact", json=self.GOOD | changed)

    def saved(self):
        return [json.loads(line) for line in self.file.read_text(encoding="utf-8").splitlines()] if self.file.exists() else []

    def test_a_message_is_saved_and_then_sent_to_telegram(self):
        r = self.send()
        self.assertEqual((r.status_code, r.json()), (200, {"ok": True}))
        [item] = self.saved()
        self.assertEqual({k: item[k] for k in self.GOOD}, self.GOOD | {"phone": "+919876543210"})
        self.notify.assert_awaited_once_with(item)

    def test_only_the_phone_and_the_business_are_required(self):
        self.assertEqual(self.send(email="", message="").status_code, 200)

    # ---- kept 90 days on the server, then deleted
    def test_saved_messages_are_deleted_after_90_days(self):
        now = time.time()
        old, recent = contact.entry(self.GOOD, now - 91 * 86400), contact.entry(self.GOOD, now - 89 * 86400)
        for item in (old, recent):
            contact.save(item)
        self.assertEqual(contact.forget_old(now), 1)
        self.assertEqual(self.saved(), [recent])
        self.assertEqual(contact.forget_old(now), 0)          # nothing old left: the file stays as it is
        self.assertEqual(self.saved(), [recent])

    def test_a_line_without_a_readable_date_is_kept_never_lost(self):
        old = json.dumps(contact.entry(self.GOOD, time.time() - 100 * 86400))
        self.file.write_text(f'{{"business": "no date"}}\nnot json\n{old}\n', encoding="utf-8")
        self.assertEqual(contact.forget_old(time.time()), 1)
        self.assertEqual(self.file.read_text(encoding="utf-8"), '{"business": "no date"}\nnot json\n')

    def test_no_messages_yet_is_fine(self):
        self.assertEqual(contact.forget_old(time.time()), 0)
        self.assertFalse(self.file.exists())

    def test_the_hourly_cleanup_also_deletes_old_contact_messages(self):
        class Stop(Exception):
            pass
        forget = mock.Mock(return_value=2)
        with mock.patch.object(contact, "forget_old", forget), \
                mock.patch.object(run_site.asyncio, "sleep", mock.AsyncMock(side_effect=Stop)):
            with self.assertRaises(Stop):
                asyncio.run(run_site._housekeeping())
        forget.assert_called_once()

    def test_each_wrong_field_is_explained_and_nothing_is_kept(self):
        for field, value in (("phone", ""), ("phone", "12345"), ("phone", "+1 415 555 0100"), ("business", "x"),
                             ("business", "b" * 101), ("email", "a@b"), ("message", "m" * 501)):
            r = self.send(**{field: value})
            self.assertEqual(r.status_code, 400, (field, value))
            self.assertEqual(set(r.json()["errors"]), {field}, (field, value))
        self.assertEqual(self.saved(), [])
        self.notify.assert_not_awaited()

    def test_a_bot_that_fills_the_hidden_field_is_told_yes_and_gets_nothing(self):
        self.assertEqual(self.send(website="http://spam.example").json(), {"ok": True})
        self.assertEqual(self.saved(), [])
        self.notify.assert_not_awaited()

    def test_one_visitor_can_send_three_an_hour(self):
        self.assertEqual([self.send().status_code for _ in range(4)], [200, 200, 200, 429])
        self.assertIsNone(contact.admit("someone else", time.time()))
        self.assertIsNone(contact.admit("testclient", time.time() + 3601))      # an hour later

    def test_all_visitors_share_a_daily_limit(self):
        with mock.patch.object(contact, "PER_DAY", 2):
            self.assertEqual([contact.admit(f"visitor {i}", time.time()) for i in range(3)],
                             [None, None, contact.CLOSED_TODAY])

    def test_if_saving_fails_the_visitor_is_told_and_nothing_is_sent(self):
        with mock.patch.object(contact, "save", return_value=False):
            r = self.send()
        self.assertEqual((r.status_code, r.json()["detail"]), (503, contact.NOT_SAVED))
        self.notify.assert_not_awaited()

    def test_a_huge_body_is_refused(self):
        self.assertEqual(self.send(message="m" * 5001).status_code, 422)

    def test_hidden_characters_and_odd_spacing_are_removed(self):
        values, errors = contact.check({"business": " Clinic\x00‮   Indore\n", "phone": "098765-43210",
                                        "message": "Line one\r\n\r\n\r\n\r\nLine\ttwo  "})
        self.assertEqual(errors, {})
        self.assertEqual((values["business"], values["phone"], values["message"]),
                         ("Clinic Indore", "+919876543210", "Line one\n\nLine two"))


class Telegram(unittest.IsolatedAsyncioTestCase):
    TOKEN = "123456:SECRET-token-never-printed"
    ITEM = {"at": "2026-12-18T12:00:00+05:30", "business": "Clinic <b>", "phone": "+919876543210",
            "email": "", "message": "*not bold*"}

    def setUp(self):
        self.logs = []
        sink = logger.add(lambda m: self.logs.append(str(m)), level="DEBUG")
        self.addCleanup(logger.remove, sink)
        p = mock.patch.object(contact, "settings", SimpleNamespace(telegram_bot_token=self.TOKEN, telegram_chat_id="42"))
        p.start()
        self.addCleanup(p.stop)

    REAL_CLIENT = httpx.AsyncClient

    def answer_with(self, handler):
        real = self.REAL_CLIENT                               # not the fake of an earlier call
        p = mock.patch.object(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
        p.start()
        self.addCleanup(p.stop)

    async def test_the_message_goes_as_plain_text(self):
        sent = []
        self.answer_with(lambda request: sent.append(request) or httpx.Response(200, json={"ok": True}))
        self.assertTrue(await contact.notify(self.ITEM))
        body = json.loads(sent[0].content)
        self.assertEqual(body["chat_id"], "42")
        self.assertNotIn("parse_mode", body)                     # what a visitor types cannot format it
        self.assertIn("Clinic <b>", body["text"])
        self.assertIn("*not bold*", body["text"])
        self.assertNotIn("Email:", body["text"])                 # empty fields are left out

    async def test_failures_never_print_the_token(self):
        def unreachable(request):
            raise httpx.ConnectError(f"cannot reach {request.url}", request=request)
        self.answer_with(unreachable)
        self.assertFalse(await contact.notify(self.ITEM))
        self.answer_with(lambda request: httpx.Response(401, json={"ok": False}))
        self.assertFalse(await contact.notify(self.ITEM))
        self.assertTrue(self.logs)
        self.assertFalse([line for line in self.logs if "SECRET" in line])

    async def test_without_a_bot_the_message_stays_in_the_file(self):
        with mock.patch.object(contact, "settings", SimpleNamespace(telegram_bot_token="", telegram_chat_id="")):
            self.assertFalse(await contact.notify(self.ITEM))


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

    async def test_the_contact_card_brings_what_they_need_to_the_form(self):
        mine = []
        with mock.patch.dict(demo.SCREENS, {self.state.call_id: mine.append}, clear=True):
            await self.use("show_contact_button", need="clinic reminders")
        self.assertEqual(mine, [{"type": "contact", "need": "clinic reminders"}])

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
