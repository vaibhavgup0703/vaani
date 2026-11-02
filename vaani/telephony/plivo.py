"""Plivo telephony: place calls, answer XML, build the websocket transport.

Patterns here are copied from the working bot.py/server.py that were already
in this project folder before the Vaani rebuild (proof they match the
installed pipecat-ai==1.10.0 + plivo==4.63.0), generalized to take a Tenant
and CallState instead of a hardcoded prompt.
"""
from __future__ import annotations

import plivo

from vaani.settings import settings


def place_call(to_e164: str, session_id: str) -> str:
    """Dials `to_e164`. Plivo will fetch /plivo/answer/<session_id> once picked up."""
    client = plivo.RestClient(settings.plivo_auth_id, settings.plivo_auth_token)
    base = f"https://{settings.public_host}"
    resp = client.calls.create(
        from_=settings.plivo_from_number,
        to_=to_e164,
        answer_url=f"{base}/plivo/answer/{session_id}",
        answer_method="POST",
        hangup_url=f"{base}/plivo/hangup/{session_id}",
        hangup_method="POST",
    )
    return getattr(resp, "request_uuid", "")


def answer_xml(session_id: str) -> str:
    """XML Plivo fetches when the callee picks up: open a bidirectional media stream."""
    ws_url = f"wss://{settings.public_host}/ws/{session_id}"
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f'  <Stream bidirectional="true" keepCallAlive="true" '
        f'contentType="audio/x-mulaw;rate=8000">{ws_url}</Stream>\n'
        "</Response>"
    )


async def build_transport(websocket):
    """Parses Plivo's start event off the websocket and returns a ready transport.

    Returns (transport, stream_id, call_id).
    """
    from pipecat.runner.utils import parse_telephony_websocket
    from pipecat.serializers.plivo import PlivoFrameSerializer
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )

    _, call_data = await parse_telephony_websocket(websocket)
    stream_id = call_data["stream_id"]
    call_id = call_data["call_id"]

    serializer = PlivoFrameSerializer(
        stream_id=stream_id,
        call_id=call_id,
        auth_id=settings.plivo_auth_id,
        auth_token=settings.plivo_auth_token,
    )
    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            add_wav_header=False,
            serializer=serializer,
        ),
    )
    return transport, stream_id, call_id
