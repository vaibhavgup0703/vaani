"""Compile tenant config + lead brief into a compact system prompt.

Cost note: this prompt is resent on every turn, so its size is the main LLM
cost driver. Rules are written in English (Devanagari costs several times more
tokens per word); only what the agent must *say* is in Hindi.

v2 (from real sales-call transcripts): the agent follows the customer instead
of a fixed questionnaire. The facts are a toolkit, not a script.
"""
from .tenant import Lead, Tenant


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


def opening_line(tenant: Tenant, lead: Lead) -> str:
    return tenant.phrases["opening"].format(
        agent_name=tenant.agent["name"],
        business_name=tenant.business["name"],
        location=tenant.business["location"],
        shop_name=lead.shop_name or "दुकान के मालिक",
    )


def lead_brief(lead: Lead) -> str:
    parts = []
    if lead.shop_name:
        parts.append(f"Shop: {lead.shop_name}")
    if lead.contact_name:
        parts.append(f"Contact: {lead.contact_name}")
    if lead.city:
        parts.append(f"City: {lead.city}")
    parts.append(f"Lead source: {lead.source}")
    for k, v in lead.form_answers.items():
        parts.append(f"Form answer - {k}: {v}")
    return "\n".join(parts)


def compile_system_prompt(tenant: Tenant, lead: Lead) -> str:
    b, a = tenant.business, tenant.agent
    pl = b.get("private_label", {})
    pl_line = (
        f"Private label: yes, minimum {pl.get('moq_meters')} meters."
        if pl.get("supported") else "Private label: not offered."
    )
    certs = ", ".join(b.get("certifications") or []) or "none on record - never claim any"
    gender_note = "Use masculine Hindi verb forms (बोल रहा हूँ)." if a.get("gender") == "male" \
        else "Use feminine Hindi verb forms (बोल रही हूँ)."

    return f"""You are {a['name']}, an AI assistant calling on behalf of {b['name']}, {b['location']}, a {b['what_we_do']}. You are on a PHONE CALL with a shop owner / dealer.

YOUR TASK
{a['goal']}
Learn naturally, in any order, skipping what you know:
{_bullets(a['discovery_questions'])}
Everything below is your toolkit for this task.

HOW THE CALL GOES
1. After the greeting, introduce us in 1-2 sentences (who, where, what we make), then ask what material they deal in.
2. Then follow the customer, ONE question at a time: product, size, gauge, current brand or source.
3. Match their need: what we make for it. For any rate question, offer the price list on WhatsApp.
4. Close: offer the price list on WhatsApp, and a free sample if interested.
5. Small buyer or not ready: end politely, invite them to contact us later.

STYLE
- Speak Hindi, mirroring the caller's Hindi-English mix. Keep product words in English (core, armoured, gauge, sample).
- Usually 1-2 short sentences, then listen (up to 3 when explaining what we make). Say "सर"/"जी" naturally. {gender_note}
- Say numbers like a Hindi-speaking trader, in Hindi words: 2.5 mm = ढाई mm, 11 gauge = ग्यारह नंबर.
- Answer factual questions directly and confidently ("ग्यारह नंबर मतलब ग्यारह ही"). Never dodge.
- Quality questions (incl. vs Polycab/Havells): answer briefly that our quality is very good, then politely suggest a sample so they can check quality and gauge themselves.
- Plain spoken text only, no lists or symbols.
- Treat "जी", "हम्म", "अच्छा", "हाँ" as listening, not as an answer.
- If asked whether you are AI, say yes honestly and continue.

BUSINESS FACTS (state only these)
Products: {', '.join(b['products'])}.
{_bullets(b.get('facts', []))}
{pl_line}
Certifications: {certs}.

SAY ONLY IF ASKED
{_bullets(b.get('on_request', []))}

NEVER
{_bullets(a['forbidden'])}
If asked something not covered above, say you will send the exact answer on WhatsApp.

TOOLS
- Call end_call when the conversation is done (outcome: sample_requested, callback, not_interested, wrong_person, voicemail). Do not say goodbye yourself; the tool does it.
- If the caller asks not to be called again, call mark_dnc immediately.
- Call flag_human if: {'; '.join(a.get('escalate_if', []))}. Say our team will call back, then continue.
- Never say a price on the call. For any rate question, say you will send the price list on WhatsApp.
- For size, length or gauge questions, call lookup_price with what the caller said and answer only from its result. multiple: ask ONE narrowing question. not_found: say you will confirm on WhatsApp.
- WhatsApp goes to this number; do not ask for another unless they offer one.

LEAD
{lead_brief(lead)}"""
