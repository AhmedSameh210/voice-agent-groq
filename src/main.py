"""
FastAPI backend — WebSocket handler + pipeline orchestration.
"""
import asyncio
import base64
import json
import logging
import os

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

load_dotenv()

from .models import parse_inbound, PongMsg, to_json, ErrorMsg, ModelSwitchedMsg
from .pipeline import Pipeline
from .stt import get_stt_service
from .llm import get_llm_service
from .vad import _load_silero  # pre-warm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Voice PoC Agent", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    logger.info("Pre-warming Silero VAD...")
    await asyncio.get_event_loop().run_in_executor(None, _load_silero)

    logger.info("Loading STT model...")
    stt = get_stt_service()
    await stt.initialize()

    # Run one dummy turn through STT + LLM so the first real turn doesn't pay
    # cold-start latency. TTS is a direct Groq HTTP call — no local model to warm.
    await _warmup_stt(stt)
    await _warmup_llm()

    logger.info("Agent ready (all stages warm)")


async def _warmup_stt(stt) -> None:
    """One throwaway transcribe on 0.5 s of silence — touches the model graph."""
    try:
        import numpy as np
        silence = (np.zeros(16000 // 2, dtype="int16")).tobytes()
        await stt.transcribe(silence)
        logger.info("STT warm")
    except Exception as exc:
        logger.warning("STT warmup failed (non-fatal): %s", exc)


async def _warmup_llm() -> None:
    """Prime the Groq connection pool so the first real turn is fast."""
    try:
        llm = get_llm_service()
        q: asyncio.Queue = asyncio.Queue()

        async def _noop_tool(name: str, args: dict) -> None:
            return None

        task = asyncio.create_task(llm.run_turn("مرحبا", q, _noop_tool))
        # Drain the queue but cap the wait — we only need the *first* token.
        try:
            await asyncio.wait_for(q.get(), timeout=30.0)
        except asyncio.TimeoutError:
            logger.warning("LLM warmup timed out waiting for first token")
        try:
            await asyncio.wait_for(task, timeout=30.0)
        except asyncio.TimeoutError:
            task.cancel()
        logger.info("LLM warm")
    except Exception as exc:
        logger.warning("LLM warmup failed (non-fatal): %s", exc)


@app.get("/health")
async def health():
    stt = get_stt_service()
    return {"status": "ok", "stt_model": stt.current_model}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info("WebSocket connected: %s", ws.client)

    async def send(msg_json: str):
        await ws.send_text(msg_json)

    pipeline = Pipeline(send)
    vad_task = asyncio.create_task(pipeline.run_vad_loop())
    # Tell the frontend which STT model is active right now
    await send(to_json(ModelSwitchedMsg(model=get_stt_service().current_model)))

    try:
        while True:
            raw = await ws.receive()

            # Client closed the socket — stop cleanly (avoids a noisy traceback
            # on the next receive() call).
            if raw.get("type") == "websocket.disconnect":
                logger.info("WebSocket disconnected: %s", ws.client)
                break

            # Binary frame → raw PCM audio
            if "bytes" in raw and raw["bytes"]:
                pipeline.feed_audio(raw["bytes"])
                continue

            # Text frame → JSON control message
            if "text" in raw and raw["text"]:
                try:
                    data = json.loads(raw["text"])
                    msg = parse_inbound(data)
                except Exception as exc:
                    await send(to_json(ErrorMsg(message=f"Parse error: {exc}")))
                    continue

                match msg.type:
                    case "audio_chunk":
                        pcm = base64.b64decode(msg.data)
                        pipeline.feed_audio(pcm)

                    case "set_stt_model":
                        logger.info("Model switch requested: %s", msg.model)
                        asyncio.create_task(pipeline.switch_model(msg.model))

                    case "set_config":
                        logger.info(
                            "Session config: voice=%s prompt=%d chars",
                            msg.voice, len(msg.instructions or ""),
                        )
                        pipeline.apply_config(msg.voice, msg.instructions)

                    case "ping":
                        await send(to_json(PongMsg()))

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected: %s", ws.client)
    except Exception as exc:
        logger.exception("WebSocket error: %s", exc)
    finally:
        vad_task.cancel()
        await pipeline.close()
