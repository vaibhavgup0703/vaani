"""Run with:  python -m unittest discover -s tests -v
These cover the parts that need no API keys or Pipecat."""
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

    async def test_agent_is_translated_as_male_customer_without_gender(self):
        self.hub.join("r", FakeViewer(), "hi-IN")
        await self.hub.publish("r", "agent", "hello", "en-IN")
        await self.hub.publish("r", "customer", "hi", "en-IN")
        self.assertEqual(self.calls, [("hello", "en-IN", "hi-IN", "Male"), ("hi", "en-IN", "hi-IN", None)])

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


if __name__ == "__main__":
    unittest.main()
