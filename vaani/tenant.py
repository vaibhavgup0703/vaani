"""Tenant config and per-call data.

Tenants are data, not code: a new business is a new folder under tenants/.
"""
import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .settings import settings

REQUIRED = {
    "business": ["name", "location", "what_we_do", "products"],
    "agent": ["name", "goal", "discovery_questions", "forbidden", "max_call_seconds"],
    "phrases": ["opening", "closing_success", "closing_generic", "closing_dnc", "closing_timeout"],
}


class TenantConfigError(ValueError):
    pass


@dataclass
class Tenant:
    tenant_id: str
    business: dict
    agent: dict
    phrases: dict
    speech: dict = field(default_factory=dict)
    profile: str = "dealer_sales"      # which prompt, tools and summary: vaani/profiles.py
    phrases_by_language: dict = field(default_factory=dict)   # ready-made lines: {"en-IN": {same keys as phrases}}

    @classmethod
    def load(cls, tenant_id: str, base: Path | None = None) -> "Tenant":
        path = (base or settings.tenants_dir) / tenant_id / "config.json"
        if not path.exists():
            raise TenantConfigError(f"No config for tenant '{tenant_id}' at {path}")
        data = json.loads(path.read_text(encoding="utf-8"))
        for section, keys in REQUIRED.items():
            missing = [k for k in keys if k not in data.get(section, {})]
            if missing:
                raise TenantConfigError(f"{tenant_id}: missing {section}.{', '.join(missing)}")
        return cls(
            tenant_id=data["tenant_id"],
            business=data["business"],
            agent=data["agent"],
            phrases=data["phrases"],
            speech=data.get("speech", {}),
            profile=data.get("profile", "dealer_sales"),
            phrases_by_language=data.get("phrases_by_language", {}),
        )


@dataclass
class Lead:
    """What we know about the person before dialing. Direction-neutral, so the
    same shape works for a caller-ID lookup on inbound callbacks later."""

    phone: str
    shop_name: str = ""
    contact_name: str = ""
    city: str = ""
    source: str = "manual"          # csv | meta_lead_ad | google_lead_form | manual | webrtc_test
    form_answers: dict = field(default_factory=dict)
    language: str = "hi-IN"         # the language the agent speaks to this person (settings.LANGUAGES)
    gender: str | None = None       # "male" | "female" | None: grammar of this person's captions


@dataclass
class CallState:
    tenant_id: str
    lead: Lead
    direction: str = "outbound"
    call_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    ended_by: str | None = None       # agent_end_call | dnc | timeout | caller_hangup
    end_reason: str | None = None
    dnc_requested: bool = False
    human_followup: str | None = None
    transcript: list = field(default_factory=list)
    extraction: dict | None = None
    events: list = field(default_factory=list)

    def log(self, kind: str, **data):
        self.events.append({"t": round(time.time() - self.started_at, 2), "kind": kind, **data})

    def to_dict(self) -> dict:
        return asdict(self)
