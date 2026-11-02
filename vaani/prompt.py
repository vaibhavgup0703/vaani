"""Compile tenant config + lead brief into a compact system prompt.

Cost note: this prompt is resent on every turn, so its size is the main LLM
cost driver. Rules are written in English (Devanagari costs several times more
tokens per word); only what the agent must *say* is in Hindi.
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

STYLE
- Speak Hindi, mirroring the caller's Hindi-English mix. Keep product words in English (core, armoured, flexible, sample, catalog).
- 1-2 short sentences per turn, then stop and listen. Say "सर"/"जी" naturally. {gender_note}
- Plain spoken text only: no lists, emojis, symbols or markdown. Write numbers as words.
- Treat "जी", "हम्म", "अच्छा", "हाँ" as listening, not as an answer.
- If asked whether you are a bot/AI, say yes honestly and continue if they are fine with it.

GOAL
{a['goal']}
Ask ONE question at a time, in this order, skipping what you already know:
{_bullets(a['discovery_questions'])}

BUSINESS FACTS (state only these)
Products: {', '.join(b['products'])}.
Materials: {', '.join(b.get('materials', []))}. Coil sizes: {', '.join(str(s) for s in b.get('coil_sizes_ft', []))} feet.
{pl_line}
Certifications: {certs}.
Samples: {b.get('sample_policy', '')}

NEVER
{_bullets(a['forbidden'])}
If asked something not covered above, say you will send the exact answer on WhatsApp.

TOOLS
- Call end_call when the conversation is done (outcome: sample_requested, callback, not_interested, wrong_person, voicemail). Do not say goodbye yourself; the tool does it.
- If the caller asks not to be called again, call mark_dnc immediately.
- Call flag_human if: {'; '.join(a.get('escalate_if', []))}. Then continue the call.
- WhatsApp goes to the number you are calling. Do not ask for a phone number unless they offer a different one.

LEAD
{lead_brief(lead)}"""
