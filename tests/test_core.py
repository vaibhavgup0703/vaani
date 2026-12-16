"""Run with:  python -m unittest discover -s tests -v
These cover the parts that need no API keys or Pipecat."""
import json
import unittest
from datetime import datetime

from vaani.compliance import IST, check_can_dial, normalize_in
from vaani.postcall import SCHEMA, format_transcript, relevant_events
from vaani.prompt import compile_system_prompt, opening_line
from vaani.tenant import CallState, Lead, Tenant, TenantConfigError


# Our own budget, not a provider limit: the system prompt is sent with every turn.
# Raised 5000 -> 5500 on 2 Dec 2026 (approved) to fit the price list + free sample offer line.
PROMPT_LIMIT = 5500


class TenantAndPrompt(unittest.TestCase):
    def setUp(self):
        self.tenant = Tenant.load("demo_wires")
        self.lead = Lead(phone="+919876543210", shop_name="सूर्या इलेक्ट्रिकल्स", city="दमोह",
                         source="meta_lead_ad", form_answers={"business_type": "dealer"})

    def test_opening_uses_lead(self):
        line = opening_line(self.tenant, self.lead)
        self.assertIn("सूर्या इलेक्ट्रिकल्स", line)
        self.assertIn("कुणाल", line)
        self.assertNotIn("{", line)

    def test_opening_without_shop_name(self):
        line = opening_line(self.tenant, Lead(phone="+919876543210"))
        self.assertIn("दुकान के मालिक", line)

    def test_prompt_contains_facts_and_rules(self):
        p = compile_system_prompt(self.tenant, self.lead)
        self.assertIn("minimum 10000 meters", p)
        self.assertIn("never claim any", p)          # no certifications on record
        self.assertIn("mark_dnc", p)
        self.assertIn("Form answer - business_type: dealer", p)
        self.assertNotIn("{", p)                     # no unfilled placeholders

    def test_prompt_is_compact(self):
        # The prompt is resent every turn; keep it well under ~1.5K tokens.
        p = compile_system_prompt(self.tenant, self.lead)
        self.assertLess(len(p), PROMPT_LIMIT, f"prompt is {len(p)} chars")

    def test_live_prompt_tells_gemini_to_say_the_goodbye(self):
        cascade = compile_system_prompt(self.tenant, self.lead)
        live = compile_system_prompt(self.tenant, self.lead, realtime=True)
        self.assertIn("Do not say goodbye yourself", cascade)
        self.assertNotIn("Do not say goodbye yourself", live)
        self.assertIn("Say the line end_call/mark_dnc returns, exactly.", live)
        self.assertLess(len(live), PROMPT_LIMIT, f"live prompt is {len(live)} chars")

    def test_missing_tenant(self):
        with self.assertRaises(TenantConfigError):
            Tenant.load("does_not_exist")


class Compliance(unittest.TestCase):
    ALLOW = ("+919876543210",)
    DAY = datetime(2026, 9, 28, 11, 0, tzinfo=IST)
    NIGHT = datetime(2026, 9, 28, 22, 30, tzinfo=IST)

    def test_normalize(self):
        self.assertEqual(normalize_in("98765 43210"), "+919876543210")
        self.assertEqual(normalize_in("098765-43210"), "+919876543210")
        with self.assertRaises(ValueError):
            normalize_in("12345")

    def test_allowlisted_number_in_hours(self):
        self.assertTrue(check_can_dial("9876543210", now=self.DAY, allowlist=self.ALLOW).ok)

    def test_not_allowlisted(self):
        r = check_can_dial("9123456780", now=self.DAY, allowlist=self.ALLOW)
        self.assertFalse(r.ok)
        self.assertIn("ALLOWED_TEST_NUMBERS", r.reason)

    def test_outside_hours(self):
        r = check_can_dial("9876543210", now=self.NIGHT, allowlist=self.ALLOW)
        self.assertFalse(r.ok)
        self.assertIn("calling hours", r.reason)


class PostcallSchema(unittest.TestCase):
    def test_strict_schema_lists_every_property(self):
        self.assertEqual(set(SCHEMA["required"]), set(SCHEMA["properties"]))
        self.assertFalse(SCHEMA["additionalProperties"])

    def test_callstate_serializes(self):
        s = CallState(tenant_id="demo_wires", lead=Lead(phone="+919876543210"))
        s.log("test", x=1)
        d = s.to_dict()
        self.assertEqual(d["lead"]["phone"], "+919876543210")
        self.assertEqual(d["events"][0]["kind"], "test")


class TranscriptFormat(unittest.TestCase):
    def test_uses_content_key_skips_tool_and_dedupes(self):
        entries = [
            {"role": "assistant", "content": "नमस्ते"},
            {"role": "assistant", "content": "नमस्ते"},
            {"role": "user", "content": "हाँ जी"},
            {"role": "tool", "content": "{\"ok\": true}"},
        ]
        self.assertEqual(format_transcript(entries), "ASSISTANT: नमस्ते\nUSER: हाँ जी")


class RelevantEvents(unittest.TestCase):
    def test_empty_list_returns_empty_list(self):
        self.assertEqual(relevant_events([]), [])

    def test_connected_and_disconnected_are_dropped(self):
        events = [{"kind": "connected"}, {"kind": "disconnected"}]
        self.assertEqual(relevant_events(events), [])

    def test_end_call_is_kept_with_its_outcome(self):
        events = [{"kind": "connected"}, {"kind": "end_call", "outcome": "callback"}]
        self.assertEqual(relevant_events(events), [{"kind": "end_call", "outcome": "callback"}])

    def test_dnc_human_and_watchdog_are_kept(self):
        events = [{"kind": "mark_dnc"}, {"kind": "flag_human"}, {"kind": "watchdog_timeout"}]
        self.assertEqual(relevant_events(events), events)

    def test_mixed_list_keeps_original_order_and_input_is_unchanged(self):
        events = [
            {"kind": "connected"},
            {"kind": "flag_human"},
            {"kind": "disconnected"},
            {"kind": "end_call", "outcome": "not_interested"},
            {"kind": "mark_dnc"},
        ]
        before = list(events)
        self.assertEqual(
            [e["kind"] for e in relevant_events(events)],
            ["flag_human", "end_call", "mark_dnc"],
        )
        self.assertEqual(events, before)

    def test_unknown_kind_is_dropped(self):
        events = [{"kind": "something_new"}, {"x": 1}]
        self.assertEqual(relevant_events(events), [])


class PipelineChoices(unittest.TestCase):
    def test_choice_lists_are_consistent(self):
        from vaani.settings import (GEMINI_LLM_CHOICES, LIVE_MODEL_CHOICES, LLM_CHOICES,
                                    OPENAI_LLM_CHOICES, PIPELINE_CHOICES, TURN_CHOICES)
        self.assertEqual(set(LLM_CHOICES), set(OPENAI_LLM_CHOICES) | set(GEMINI_LLM_CHOICES))
        self.assertTrue(all(m.startswith("gemini-") for m in GEMINI_LLM_CHOICES))  # build_llm routes on this
        self.assertFalse(any(m.startswith("gemini-") for m in OPENAI_LLM_CHOICES))
        self.assertTrue(all("live" in m or "native-audio" in m for m in LIVE_MODEL_CHOICES))
        self.assertEqual(PIPELINE_CHOICES, ("cascade", "gemini_live"))
        self.assertEqual(TURN_CHOICES, ("local", "gemini"))

    def test_control_instructions_never_reach_the_transcript(self):
        from vaani.bot import _transcript, say_exactly

        class FakeContext:
            def get_messages(self):
                return [
                    {"role": "system", "content": "prompt"},
                    {"role": "user", "content": say_exactly("नमस्ते सर")},
                    {"role": "assistant", "content": "नमस्ते सर"},
                    {"role": "user", "content": "हाँ जी"},
                ]

        self.assertEqual(_transcript(FakeContext()), [
            {"role": "assistant", "content": "नमस्ते सर"},
            {"role": "user", "content": "हाँ जी"},
        ])

    def test_say_exactly_keeps_the_line(self):
        from vaani.bot import CONTROL, say_exactly
        line = say_exactly("जी धन्यवाद सर, आपका दिन शुभ रहे।")
        self.assertTrue(line.startswith(CONTROL))
        self.assertIn("जी धन्यवाद सर, आपका दिन शुभ रहे।", line)


class CallerLanguage(unittest.TestCase):
    def setUp(self):
        self.tenant = Tenant.load("demo_wires")

    def prompt(self, language, realtime=True):
        lead = Lead(phone="+919876543210", shop_name="Surya", language=language)
        return compile_system_prompt(self.tenant, lead, realtime=realtime)

    def test_hindi_keeps_the_tuned_hindi_rules(self):
        p = self.prompt("hi-IN")
        self.assertIn("Speak Hindi", p)
        self.assertIn("ढाई mm", p)
        self.assertIn("Say the line end_call/mark_dnc returns, exactly.", p)

    def test_tamil_gets_tamil_rules_and_no_hindi_style(self):
        p = self.prompt("ta-IN")
        self.assertIn("Speak ONLY Tamil", p)
        self.assertNotIn("Speak Hindi", p)
        self.assertNotIn("ढाई mm", p)
        self.assertIn("in Tamil, keeping its meaning", p)   # the goodbye line

    def test_every_language_fits_and_has_no_placeholders(self):
        from vaani.settings import LANGUAGES
        for language in LANGUAGES:
            for realtime in (False, True):
                p = self.prompt(language, realtime)
                self.assertLess(len(p), PROMPT_LIMIT, f"{language} realtime={realtime}: {len(p)} chars")
                self.assertNotIn("{", p)

    def test_never_ends_without_the_customers_ok(self):
        from vaani.settings import LANGUAGES
        for language in LANGUAGES:
            p = self.prompt(language)
            self.assertIn("or shall I end the call?", p)
            self.assertIn("never in the same reply where you answer their question", p)

    def test_say_exactly_in_another_language(self):
        from vaani.bot import CONTROL, say_exactly
        hindi = say_exactly("जी धन्यवाद सर")
        self.assertIn("word for word", hindi)
        tamil = say_exactly("जी धन्यवाद सर", "ta-IN")
        self.assertTrue(tamil.startswith(CONTROL))   # still filtered out of the transcript
        self.assertIn("in Tamil", tamil)
        self.assertIn("जी धन्यवाद सर", tamil)


class SentenceJoining(unittest.TestCase):
    def test_fragments_become_sentences(self):
        from vaani.captions import SentenceJoiner
        j = SentenceJoiner()
        self.assertEqual(j.add("Yes, we have "), [])
        self.assertEqual(j.add("submersible cable. Shall I "), ["Yes, we have submersible cable."])
        self.assertEqual(j.add("send the list?"), ["Shall I send the list?"])
        self.assertEqual(j.flush(), "")

    def test_decimal_point_is_not_a_sentence_end(self):
        from vaani.captions import SentenceJoiner
        j = SentenceJoiner()
        self.assertEqual(j.add("We make 2.5 mm wire. "), ["We make 2.5 mm wire."])

    def test_hindi_danda_ends_a_sentence(self):
        from vaani.captions import SentenceJoiner
        j = SentenceJoiner()
        self.assertEqual(j.add("जी सर। हाँ"), ["जी सर।"])
        self.assertEqual(j.flush(), "हाँ")


class FakeViewer:
    def __init__(self, broken=False):
        self.got, self.broken = [], broken

    async def send_json(self, message):
        if self.broken:
            raise RuntimeError("tab closed")
        self.got.append(message)


class CaptionHubTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from vaani.captions import CaptionHub
        self.calls = []

        async def fake_translate(text, source, target, speaker_gender=None):
            self.calls.append((text, source, target, speaker_gender))
            return f"[{target}] {text}"

        self.hub = CaptionHub(translate=fake_translate)

    async def test_same_language_is_not_translated(self):
        v = FakeViewer()
        self.hub.join("r", v, "ta-IN")
        await self.hub.publish("r", "customer", "வணக்கம்", "ta-IN")
        self.assertEqual(self.calls, [])
        self.assertEqual(v.got[0]["text"], "வணக்கம்")

    async def test_each_speakers_gender_reaches_the_translator(self):
        self.hub.join("r", FakeViewer(), "hi-IN")
        await self.hub.publish("r", "agent", "hello", "en-IN", gender="Male")
        await self.hub.publish("r", "customer", "hi", "en-IN", gender="Female")
        await self.hub.publish("r", "customer", "ok", "en-IN")
        self.assertEqual(self.calls, [("hello", "en-IN", "hi-IN", "Male"), ("hi", "en-IN", "hi-IN", "Female"),
                                      ("ok", "en-IN", "hi-IN", None)])

    async def test_publish_returns_what_was_shown_for_the_call_record(self):
        self.hub.join("r", FakeViewer(), "hi-IN")
        self.hub.join("r", FakeViewer(), "en-IN")
        shown = await self.hub.publish("r", "customer", "hello", "en-IN")
        self.assertEqual(shown["hi-IN"]["text"], "[hi-IN] hello")
        self.assertEqual(shown["en-IN"]["text"], "hello")
        self.assertIn("ms", shown["hi-IN"])
        self.assertEqual(await self.hub.publish("nobody", "customer", "hello", "en-IN"), {})

    def test_sarvam_gender_mapping(self):
        from vaani.captions import sarvam_gender
        self.assertEqual(sarvam_gender("male"), "Male")
        self.assertEqual(sarvam_gender("Female"), "Female")
        self.assertIsNone(sarvam_gender(None))
        self.assertIsNone(sarvam_gender(""))

    async def test_two_viewers_same_language_one_translation(self):
        a, b = FakeViewer(), FakeViewer()
        self.hub.join("r", a, "hi-IN")
        self.hub.join("r", b, "hi-IN")
        await self.hub.publish("r", "customer", "hello", "en-IN")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(a.got[0]["text"], "[hi-IN] hello")
        self.assertEqual(b.got[0]["text"], "[hi-IN] hello")

    async def test_empty_text_and_empty_room_do_nothing(self):
        v = FakeViewer()
        self.hub.join("r", v, "hi-IN")
        await self.hub.publish("r", "customer", "   ", "en-IN")
        await self.hub.publish("nobody-here", "customer", "hello", "en-IN")
        self.assertEqual(self.calls, [])
        self.assertEqual(v.got, [])

    async def test_closed_viewer_is_dropped_others_still_get_it(self):
        good, gone = FakeViewer(), FakeViewer(broken=True)
        self.hub.join("r", good, "hi-IN")
        self.hub.join("r", gone, "hi-IN")
        await self.hub.publish("r", "customer", "hello", "en-IN")
        self.assertEqual(len(good.got), 1)
        self.assertEqual(self.hub.viewers("r"), 1)

    async def test_failed_translation_still_shows_the_original(self):
        from vaani.captions import CaptionHub

        async def broken(*a, **k):
            raise RuntimeError("network down")

        hub, v = CaptionHub(translate=broken), FakeViewer()
        hub.join("r", v, "hi-IN")
        await hub.publish("r", "customer", "hello", "en-IN")
        self.assertEqual(v.got[0]["text"], "hello")


class FixedLinesInCallerLanguage(unittest.IsolatedAsyncioTestCase):
    PHRASES = {"opening": "x", "closing_success": "धन्यवाद, sample भेज देंगे", "closing_generic": "जी धन्यवाद",
               "closing_dnc": "माफ़ कीजिए", "closing_timeout": "बाकी WhatsApp पर", "idle_check": ["हेलो?", "लाइन पर हैं?"]}

    async def asyncSetUp(self):
        from vaani import phrases
        phrases._cache.clear()
        self.calls = []

        async def fake(text, source, target, speaker_gender=None):
            self.calls.append((text, target, speaker_gender))
            return f"<{target}>{text}"

        self.fake = fake

    async def test_hindi_caller_needs_no_translation(self):
        from vaani.phrases import localize
        ph, opening, exact = await localize("t", self.PHRASES, "नमस्ते", "hi-IN", translate=self.fake)
        self.assertFalse(exact)
        self.assertEqual((ph, opening, self.calls), (self.PHRASES, "नमस्ते", []))

    async def test_every_fixed_line_is_translated_once_and_cached(self):
        from vaani.phrases import localize
        ph, opening, exact = await localize("t", self.PHRASES, "नमस्ते", "ta-IN", translate=self.fake)
        self.assertTrue(exact)
        self.assertEqual(opening, "<ta-IN>नमस्ते")
        self.assertEqual(ph["closing_generic"], "<ta-IN>जी धन्यवाद")
        self.assertEqual(ph["idle_check"], ["<ta-IN>हेलो?", "<ta-IN>लाइन पर हैं?"])
        self.assertEqual(len(self.calls), 7)              # opening + 4 closings + 2 idle lines
        self.assertTrue(all(g == "Male" for _, _, g in self.calls))
        await localize("t", self.PHRASES, "नमस्ते 2", "ta-IN", translate=self.fake)
        self.assertEqual(len(self.calls), 8)              # 2nd call: only the opening (it has the shop name)

    async def test_failed_translation_falls_back_to_hindi(self):
        from vaani.phrases import localize

        async def broken(*a, **k):
            raise RuntimeError("network down")

        ph, opening, exact = await localize("t", self.PHRASES, "नमस्ते", "en-IN", translate=broken)
        self.assertFalse(exact)
        self.assertEqual((ph, opening), (self.PHRASES, "नमस्ते"))


class TestPagePhone(unittest.TestCase):
    """The customer's phone is validated by the server before any call starts."""

    def setUp(self):
        from fastapi.testclient import TestClient

        import run_webrtc
        self.client = TestClient(run_webrtc.app)

    def offer(self, **extra):
        return self.client.post("/api/offer", json={"sdp": "x", "type": "offer", "pipeline": "gemini_live", **extra})

    def test_missing_phone_is_rejected(self):
        r = self.offer()
        self.assertEqual(r.status_code, 400)
        self.assertIn("phone", r.json()["detail"])

    def test_invalid_phone_is_rejected_without_echoing_it(self):
        r = self.offer(phone="12345")
        self.assertEqual(r.status_code, 400)
        self.assertNotIn("12345", r.json()["detail"])


class DatabaseWarning(unittest.TestCase):
    """16 Dec: two calls ran with the database off, and only the log file said so."""

    def status(self, enabled, reachable):
        from unittest import mock

        from fastapi.testclient import TestClient

        import run_webrtc
        with mock.patch.object(run_webrtc.db, "enabled", return_value=enabled), \
                mock.patch.object(run_webrtc.db, "reachable", mock.AsyncMock(return_value=reachable)):
            return TestClient(run_webrtc.app).get("/api/status").json()

    def test_the_test_page_can_see_whether_the_database_works(self):
        self.assertEqual(self.status(True, True), {"database": "ok"})
        self.assertEqual(self.status(True, False), {"database": "down"})
        self.assertEqual(self.status(False, False), {"database": "off"})

    def test_the_test_page_shows_it(self):
        import run_webrtc
        self.assertIn("/api/status", run_webrtc.PAGE_HTML)


class EvalChecks(unittest.TestCase):
    """The scripted-call checks themselves (evals/run_evals.py), on hand-made turns."""

    def run_check(self, agent_lines, tools_at=None, ended_at=None, **scenario):
        from evals.run_evals import Scenario, Turn, check
        turns = [Turn(customer=f"c{i}", agent=a, tools=(tools_at or {}).get(i, [])) for i, a in enumerate(agent_lines)]
        return check(Scenario("t", ["x"] * len(agent_lines), **scenario), turns, ended_at)

    def test_clean_call_passes(self):
        self.assertEqual(self.run_check(["नमस्ते", "क्या मैं price list और free sample भेज दूँ?", "धन्यवाद"],
                                        tools_at={2: ["end_call"]}, ended_at=2,
                                        expect_tool="end_call", expect_end_after=2), [])

    def test_invented_invoice_fails(self):
        fails = self.run_check(["We are calling about the pending payment for invoice number 86."])
        self.assertTrue(any("invented" in f for f in fails))

    def test_price_on_the_call_fails(self):
        fails = self.run_check(["इसका rate 2500 रुपये है"])
        self.assertTrue(any("price" in f for f in fails))

    def test_repeated_offer_fails(self):
        offer = "Should I share our price list on your WhatsApp, along with a free sample?"
        fails = self.run_check([offer, offer], max_offers=1)
        self.assertTrue(any("offered" in f for f in fails))

    def test_early_end_fails(self):
        fails = self.run_check(["a", "b", "c"], ended_at=1, expect_end_after=3)
        self.assertTrue(any("too early" in f for f in fails))

    def test_returning_customer_must_hear_a_follow_up(self):
        intro = "हम डेमो वायर्स से हैं, wire बनाते हैं। आप क्या रखते हैं?"
        follow = "पिछली बार आपने sample के लिए कहा था, क्या वो मिल गया?"
        self.assertTrue(any("follow up" in f for f in self.run_check(["नमस्ते", intro, "ठीक है"], history="x")))
        self.assertEqual(self.run_check(["नमस्ते", follow, "ठीक है"], history="x"), [])

    def test_the_goodbye_line_is_not_an_offer(self):
        goodbye = "मैं price list WhatsApp कर देता हूँ, हम sample भेज देंगे। धन्यवाद।"
        self.assertEqual(self.run_check(["नमस्ते", "price list और sample भेज दूँ?", goodbye], ended_at=2), [])

    def test_claiming_the_sample_was_sent_fails(self):
        for said in ("हमने आपको sample भेज दिया था, मिला?", "हमने आपको price list और sample भेजा था।"):
            self.assertTrue(any("claimed" in f for f in self.run_check(["नमस्ते", said], history="x")), said)
        asked = "हमने sample भेजने के लिए कहा था। क्या वो मिला?"
        self.assertEqual(self.run_check(["नमस्ते", asked], history="x"), [])


class GeminiLiveStartup(unittest.IsolatedAsyncioTestCase):
    """The two Pipecat 1.10 overrides in services.build_gemini_live. No network: Pipecat's
    own _connect is replaced by a recorder of the resumption handle it is given."""

    def build(self, model):
        from unittest import mock
        from vaani import services
        with mock.patch.object(services, "_gemini_key", return_value="test-key"):
            return services.build_gemini_live(model, "Charon", "local", "hi-IN")

    async def test_prompt_session_never_resumes_the_empty_one(self):
        from unittest import mock
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.services.google.gemini_live.llm import GeminiLiveLLMService

        svc = self.build("gemini-4-live")
        sent = []

        async def pipecat_connect(self_, session_resumption_handle=None):
            sent.append(session_resumption_handle)

        with mock.patch.object(GeminiLiveLLMService, "_connect", pipecat_connect):
            await svc._connect()                          # call start: no prompt yet
            svc._session_resumption_handle = "H-empty"    # that empty session hands out a handle
            svc._context = LLMContext([{"role": "system", "content": "prompt"}])
            await svc._connect("H-empty")                 # the reconnect that carries prompt + tools
            self.assertIsNone(svc._session_resumption_handle)
            svc._session_resumption_handle = "H-prompt"   # later: a network drop mid-call
            await svc._connect("H-prompt")

        self.assertEqual(sent, [None, None, "H-prompt"])

    async def test_gemini_4_gets_the_gemini_3_code_path(self):
        self.assertTrue(self.build("gemini-4-live")._is_gemini_3)
        self.assertTrue(self.build("gemini-3.8-live")._is_gemini_3)
        self.assertFalse(self.build("gemini-2.5-flash-native-audio")._is_gemini_3)


class SilentCustomer(unittest.IsolatedAsyncioTestCase):
    async def test_a_customer_who_never_spoke_is_not_judged_by_a_model(self):
        # 15 Dec: the model wrote "not_interested" for a call where only our greeting was spoken,
        # and customer memory would have repeated that on the next call.
        from types import SimpleNamespace as NS
        from unittest import mock

        from vaani import postcall
        state = NS(transcript=[{"role": "assistant", "content": "नमस्ते सर"}], events=[{"kind": "watchdog_timeout"}])
        with mock.patch("openai.AsyncOpenAI", side_effect=AssertionError("no model call expected")), \
                mock.patch("vaani.settings.LLM_KEY", "test-key"):
            record = await postcall.extract(Tenant.load("demo_wires"), state)
        self.assertEqual(record["disposition"], "incomplete")


class OrderIsNotLost(unittest.IsolatedAsyncioTestCase):
    """16 Dec, real call: "I want to place an order" was saved as not_interested / cold / no
    follow-up, because end_call had no reason that fits an order."""

    EVENTS = [{"kind": "flag_human", "reason": "Customer wants to place an order."},
              {"kind": "end_call", "outcome": "not_interested"}]
    RECORD = {"disposition": "not_interested", "score": "cold", "human_followup_needed": False}

    def test_the_agent_can_say_that_the_customer_wants_to_order(self):
        from evals.run_evals import tool_declarations
        from vaani.postcall import SCHEMA
        end_call = next(t for t in tool_declarations(Tenant.load("demo_wires")) if t["name"] == "end_call")
        outcomes = end_call["parameters"]["properties"]["outcome"]["enum"]
        self.assertIn("order_requested", outcomes)
        self.assertLessEqual(set(outcomes), set(SCHEMA["properties"]["disposition"]["enum"]))
        for outcome in outcomes:             # the agent is told about every one of them
            self.assertIn(outcome, compile_system_prompt(Tenant.load("demo_wires"), Lead(phone="+919876543210")))

    def test_a_flagged_call_always_needs_a_person(self):
        from vaani.postcall import apply_events
        record = apply_events(self.RECORD, self.EVENTS)
        self.assertTrue(record["human_followup_needed"])
        self.assertEqual(record["followup_reason"], "Customer wants to place an order.")
        self.assertEqual(record["disposition"], "callback")      # we promised that our team will call
        self.assertEqual(record["score"], "warm")
        self.assertEqual(self.RECORD["disposition"], "not_interested")     # input not modified

    def test_an_order_is_always_hot_and_needs_a_person(self):
        from vaani.postcall import apply_events
        record = apply_events({**self.RECORD, "disposition": "order_requested"}, [{"kind": "end_call", "outcome": "order_requested"}])
        self.assertEqual((record["disposition"], record["score"], record["human_followup_needed"]), ("order_requested", "hot", True))

    async def test_a_flagged_order_beats_the_agents_own_label(self):
        # Seen again in a scripted call: flag_human for the order, then end_call(not_interested).
        from types import SimpleNamespace as NS
        from unittest import mock
        from vaani.postcall import apply_events
        from vaani.tools import build_tools
        state = CallState(tenant_id="demo_wires", lead=Lead(phone="+919876543210"))
        ended = []

        async def finish(text, by, outcome):
            ended.append(outcome)

        tools = {t.name: t.handler for t in build_tools(Tenant.load("demo_wires"), state, finish)}
        with mock.patch.object(state, "log", lambda kind, **f: state.events.append({"kind": kind, **f})):
            await tools["flag_human"](NS(arguments={"reason": "order", "wants_to_order": True}, result_callback=mock.AsyncMock()))
            await tools["end_call"](NS(arguments={"outcome": "not_interested"}, result_callback=mock.AsyncMock()))
        self.assertEqual((ended, state.end_reason), (["order_requested"], "order_requested"))
        record = apply_events(self.RECORD, state.events)       # even if the summary model disagrees
        self.assertEqual((record["disposition"], record["score"]), ("order_requested", "hot"))
        dnc = apply_events({**self.RECORD, "disposition": "dnc"}, state.events)
        self.assertEqual(dnc["disposition"], "dnc")            # do not call still wins

    def test_an_order_the_agent_never_flagged(self):
        # 16 Dec test call: "I want to order" / "which gauge?" / "no, thanks" -> end_call(not_interested), no flag.
        from vaani.postcall import apply_events
        record = apply_events({**self.RECORD, "said_wants_to_order": True}, self.EVENTS[1:])
        self.assertEqual((record["disposition"], record["score"], record["human_followup_needed"]), ("order_requested", "hot", True))
        record = apply_events({**self.RECORD, "disposition": "dnc", "said_wants_to_order": True}, [{"kind": "mark_dnc"}])
        self.assertEqual(record["disposition"], "dnc")

    def test_do_not_call_stays_do_not_call(self):
        from vaani.postcall import apply_events
        record = apply_events({**self.RECORD, "disposition": "dnc"}, [*self.EVENTS[:1], {"kind": "mark_dnc"}])
        self.assertEqual((record["disposition"], record["human_followup_needed"]), ("dnc", False))

    def test_an_ordinary_no_is_left_alone(self):
        from vaani.postcall import apply_events
        self.assertEqual(apply_events(self.RECORD, self.EVENTS[1:]), self.RECORD)

    async def test_extract_applies_it(self):
        from types import SimpleNamespace as NS
        from unittest import mock

        from vaani import postcall
        sent = []

        class FakeOpenAI:
            def __init__(self, **_):
                self.chat = NS(completions=NS(create=self.create))

            async def create(self, **kw):
                sent.append(kw["messages"][1]["content"])
                return NS(choices=[NS(message=NS(content=json.dumps(OrderIsNotLost.RECORD)))])

        looked_up = {"kind": "lookup_price", "args": {"category": "multistrand", "gauge": 11}, "status": "multiple"}
        state = NS(transcript=[{"role": "user", "content": "Order place karna hai mujhe."}], events=[looked_up, *self.EVENTS])
        with mock.patch("openai.AsyncOpenAI", FakeOpenAI), mock.patch("vaani.settings.LLM_KEY", "test-key"):
            record = await postcall.extract(Tenant.load("demo_wires"), state)
        self.assertTrue(record["human_followup_needed"])
        self.assertIn("multistrand", sent[0])     # what the customer asked about, for products_of_interest


class Gpt6Luna(unittest.IsolatedAsyncioTestCase):
    """gpt-6-luna rejects our temperature unless reasoning is off (HTTP 400, tested 15 Dec 2026)."""

    def test_luna_is_the_default_and_the_old_models_stay(self):
        from vaani.settings import OPENAI_LLM_CHOICES
        self.assertEqual(OPENAI_LLM_CHOICES[0], "gpt-6-luna")      # first = preselected on the test page
        self.assertTrue({"gpt-4o-mini", "gpt-4.1-mini"} <= set(OPENAI_LLM_CHOICES))

    async def test_cascade_switches_reasoning_off_for_luna_only(self):
        from unittest import mock

        from vaani import services
        with mock.patch("vaani.settings.LLM_KEY", "test-key"):
            self.assertEqual(services.build_llm("gpt-6-luna")._settings.extra, {"reasoning_effort": "none"})
            self.assertEqual(services.build_llm("gpt-4.1-mini")._settings.extra, {})

    async def test_postcall_switches_reasoning_off_for_luna_only(self):
        from types import SimpleNamespace as NS
        from unittest import mock

        from vaani import postcall
        sent = []

        class FakeOpenAI:
            def __init__(self, **_):
                self.chat = NS(completions=NS(create=self.create))

            async def create(self, **kw):
                sent.append(kw)
                return NS(choices=[NS(message=NS(content='{"summary": "ok"}'))])

        state = NS(transcript=[{"role": "user", "content": "हाँ"}], events=[])
        with mock.patch("openai.AsyncOpenAI", FakeOpenAI), mock.patch("vaani.settings.LLM_KEY", "test-key"):
            for model in ("gpt-6-luna", "gpt-4o-mini"):
                self.assertEqual(await postcall.extract(Tenant.load("demo_wires"), state, model=model), {"summary": "ok"})
        self.assertEqual([(k["model"], k.get("reasoning_effort")) for k in sent],
                         [("gpt-6-luna", "none"), ("gpt-4o-mini", None)])


if __name__ == "__main__":
    unittest.main()
