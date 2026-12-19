"""Talk to the agent through your own mic + speakers. No telephony, no browser.

    python run_local.py --shop "सूर्या इलेक्ट्रिकल्स"

Ctrl+C (or the agent calling end_call) ends the call. Then open
data/calls/<id>.json to see the transcript, extraction and events.
"""
import argparse
import asyncio

from vaani.bot import run_call
from vaani.settings import settings
from vaani.tenant import CallState, Lead, Tenant

SAMPLE_RATE = 16000


async def main(tenant_id: str, shop_name: str, city: str) -> None:
    from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams

    tenant = Tenant.load(tenant_id)
    lead = Lead(phone="+910000000000", shop_name=shop_name, city=city, source="local_test")
    state = CallState(tenant_id=tenant_id, lead=lead, direction="local_test")

    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=SAMPLE_RATE,
            audio_out_sample_rate=SAMPLE_RATE,
        )
    )

    print("Headphones on. Speak after the greeting. Ctrl+C to end the call.\n")
    state = await run_call(
        transport, tenant, state, sample_rate=SAMPLE_RATE, telephony=False, has_client_handshake=False
    )

    print(f"\nCall ended: {state.ended_by} ({state.end_reason})")
    print(f"Saved to data/calls/{state.call_id}.json")
    if state.extraction:
        print(f"Extraction: {state.extraction}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tenant", default=settings.default_tenant)
    ap.add_argument("--shop", default="सूर्या इलेक्ट्रिकल्स")
    ap.add_argument("--city", default="दमोह")
    args = ap.parse_args()
    asyncio.run(main(args.tenant, args.shop, args.city))
