"""Which conversation a tenant runs: its prompt, its tools and its after-call summary.

tenants/<id>/config.json picks one with "profile". Without it a tenant is a "dealer_sales"
tenant, the agent that calls shop owners. A new kind of conversation is a new module with the
same three functions (think of them as one C++ interface with two implementations):

    compile_system_prompt(tenant, lead, realtime, history) -> str
    build_tools(tenant, state, finish, realtime, phrases)  -> list
    extract(tenant, state)                                 -> dict | None
"""
from types import SimpleNamespace

from vaani import demo, postcall, prompt, tools

PROFILES = {
    "dealer_sales": SimpleNamespace(compile_system_prompt=prompt.compile_system_prompt,
                                    build_tools=tools.build_tools, extract=postcall.extract),
    "vaani_demo": demo,
}


def get(name: str):
    if name not in PROFILES:
        raise ValueError(f"unknown profile '{name}', expected one of {tuple(PROFILES)}")
    return PROFILES[name]
