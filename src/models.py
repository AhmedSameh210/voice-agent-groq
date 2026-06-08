"""
Pydantic schemas for WebSocket messages (browser ↔ backend).
"""
from typing import Any, Literal, Optional
from pydantic import BaseModel


# ── Browser → Backend ─────────────────────────────────────────────────────────

class AudioChunkMsg(BaseModel):
    type: Literal["audio_chunk"]
    data: str  # base64-encoded 16-bit PCM, 16kHz mono


class SetSTTModelMsg(BaseModel):
    type: Literal["set_stt_model"]
    model: str  # "whisper-large-v3-turbo" | "voxtral-realtime"


class PingMsg(BaseModel):
    type: Literal["ping"]


class SetConfigMsg(BaseModel):
    """Per-session overrides chosen by the user before the call (Groq mode):
    TTS voice and the full LLM system prompt (bot name already substituted)."""
    type: Literal["set_config"]
    voice: Optional[str] = None
    instructions: Optional[str] = None


InboundMessage = AudioChunkMsg | SetSTTModelMsg | PingMsg | SetConfigMsg


# ── Backend → Browser ─────────────────────────────────────────────────────────

class VadStartMsg(BaseModel):
    type: Literal["vad_start"] = "vad_start"


class VadEndMsg(BaseModel):
    type: Literal["vad_end"] = "vad_end"


class TranscriptMsg(BaseModel):
    type: Literal["transcript"] = "transcript"
    text: str
    stt_ms: int
    model: str


class LLMTokenMsg(BaseModel):
    type: Literal["llm_token"] = "llm_token"
    token: str


class LLMDoneMsg(BaseModel):
    type: Literal["llm_done"] = "llm_done"
    full_text: str
    llm_ms: int


class TTSStartMsg(BaseModel):
    type: Literal["tts_start"] = "tts_start"


class AudioChunkOutMsg(BaseModel):
    type: Literal["audio_chunk"] = "audio_chunk"
    data: str  # base64 PCM
    first_chunk_ms: Optional[int] = None  # set only on first chunk


class TTSDoneMsg(BaseModel):
    type: Literal["tts_done"] = "tts_done"
    total_ms: int  # T-04


class ToolCallMsg(BaseModel):
    """Tells the client to execute a UI action (navigate / fill / submit)."""
    type: Literal["tool_call"] = "tool_call"
    name: str
    args: dict


class BargeInMsg(BaseModel):
    type: Literal["barge_in"] = "barge_in"


class FlushMsg(BaseModel):
    """Tells the client to immediately drop any queued/playing audio."""
    type: Literal["flush"] = "flush"


class ModelSwitchedMsg(BaseModel):
    type: Literal["model_switched"] = "model_switched"
    model: str


class PongMsg(BaseModel):
    type: Literal["pong"] = "pong"


class ErrorMsg(BaseModel):
    type: Literal["error"] = "error"
    message: str


# ── Serialisation helper ──────────────────────────────────────────────────────

def to_json(msg: BaseModel) -> str:
    return msg.model_dump_json(exclude_none=True)


def parse_inbound(raw: dict) -> InboundMessage:
    msg_type = raw.get("type")
    if msg_type == "audio_chunk":
        return AudioChunkMsg(**raw)
    if msg_type == "set_stt_model":
        return SetSTTModelMsg(**raw)
    if msg_type == "ping":
        return PingMsg(**raw)
    if msg_type == "set_config":
        return SetConfigMsg(**raw)
    raise ValueError(f"Unknown inbound message type: {msg_type!r}")
