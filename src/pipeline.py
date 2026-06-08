"""
Pipeline orchestrator: VAD → STT → (LLM ⇉ TTS sentence-by-sentence) per turn.

One Pipeline instance exists per WebSocket session. It owns a VADProcessor,
drives the full turn sequence, and sends typed messages back to the caller
via the `send` callback.

Key behavior:
  * LLM tokens are streamed to the UI immediately for visual feedback.
  * As tokens arrive they are buffered into phrases; each completed phrase is
    dispatched to TTS *while* the LLM is still generating the rest. This
    overlaps two of the slowest stages and cuts first-audio latency by ~700 ms.
  * The very first phrase is intentionally short (first punctuation OR
    FIRST_PHRASE_MAX_CHARS, whichever comes first) so the user hears speech as
    quickly as possible.
  * On barge-in the backend cancels the turn, sends an explicit `flush`
    message, and drains any TTS chunks still in the queue.
"""
import asyncio
import base64
import logging
import os
import re
import time
from typing import Callable, Awaitable, Optional

import io
import wave
import struct

import httpx

from .models import (
    VadStartMsg, VadEndMsg, TranscriptMsg,
    LLMTokenMsg, LLMDoneMsg,
    TTSStartMsg, AudioChunkOutMsg, TTSDoneMsg,
    ToolCallMsg, BargeInMsg, FlushMsg, ModelSwitchedMsg, ErrorMsg,
    to_json,
)
from .timers import TurnTimers
from .vad import VADProcessor, VADEvent
from .stt import get_stt_service
from .llm import get_llm_service, ConversationHistory, strip_non_arabic

logger = logging.getLogger(__name__)

# Direct Groq TTS — bypasses tts_server to cut one HTTP hop
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_TTS_ENDPOINT = "https://api.groq.com/openai/v1/audio/speech"
GROQ_TTS_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-arabic-saudi")
GROQ_TTS_VOICE = os.getenv("GROQ_VOICE", "lulwa")
TTS_CHUNK_SIZE = int(os.getenv("TTS_CHUNK_SIZE", "4096"))

# Sentence-streaming knobs. With XTTS-v2 (which streams natively within one
# inference), larger phrases sound smoother than many tiny ones; the first
# phrase still ships fast because we cap it.
FIRST_PHRASE_MIN_CHARS = int(os.getenv("FIRST_PHRASE_MIN_CHARS", "40"))
FIRST_PHRASE_MAX_CHARS = int(os.getenv("FIRST_PHRASE_MAX_CHARS", "300"))

# Barge-in lets the user interrupt the bot mid-speech. Re-enabled with two
# guards so the bot's own voice (bleeding through the speaker → mic) doesn't
# fire a false barge-in:
#   1. Grace period — no barge-in within the first BARGE_IN_GRACE_MS of TTS.
#   2. Sustained-speech — after SPEECH_START, wait BARGE_IN_CONFIRM_MS and
#      only barge in if VAD is still in speech (filters single-frame blips).
_BARGE_IN_ENABLED = os.getenv("BARGE_IN_ENABLED", "true").lower() in (
    "1", "true", "yes",
)
_BARGE_IN_GRACE_MS = int(os.getenv("BARGE_IN_GRACE_MS", "0"))
_BARGE_IN_CONFIRM_MS = int(os.getenv("BARGE_IN_CONFIRM_MS", "80"))
# Minimum ms of continuous speech required to count as a real barge-in.
# Noise bursts (street, door, cough) are typically <300ms.
# Real user speech is >400ms. Reject anything shorter.
_BARGE_IN_MIN_SPEECH_MS = int(os.getenv("BARGE_IN_MIN_SPEECH_MS", "500"))
# Hard sentence terminators only (no comma) — comma fragments are still long.
HARD_TERMINATORS = ".!؟?\n"
SENTENCE_BREAKERS = HARD_TERMINATORS + "،,;:"

# Qwen2.5 occasionally leaks Chinese / Latin / emoji into Arabic output despite
# the system prompt. F5-TTS chokes on non-Arabic glyphs, so strip anything that
# isn't Arabic, digits, common punctuation, or whitespace before TTS.
# Arabic Unicode blocks: 0600-06FF, 0750-077F, 08A0-08FF, FB50-FDFF, FE70-FEFF.
_ARABIC_SAFE_RE = re.compile(
    "[^"
    "؀-ۿ"
    "ݐ-ݿ"
    "ࢠ-ࣿ"
    "ﭐ-﷿"
    "ﹰ-﻿"
    r"\s.,!?؟،;:\-"
    "]+"
)

# Western digit → Arabic word (masculine form, used in most contexts)
_DIGIT_WORDS_AR = {
    "0": "صفر", "1": "واحد", "2": "اثنان", "3": "ثلاثة", "4": "أربعة",
    "5": "خمسة", "6": "ستة", "7": "سبعة", "8": "ثمانية", "9": "تسعة",
}

_NUMBER_RE = re.compile(r"\d+")


def _number_to_arabic_words(n: int) -> str:
    """Convert an integer to spoken Arabic words (handles 0-9999)."""
    if n == 0:
        return "صفر"
    parts = []
    thousands = n // 1000
    remainder = n % 1000
    hundreds = remainder // 100
    remainder = remainder % 100
    tens = remainder // 10
    ones = remainder % 10

    _ones = ["", "واحد", "اثنان", "ثلاثة", "أربعة", "خمسة", "ستة", "سبعة", "ثمانية", "تسعة",
             "عشرة", "أحد عشر", "اثنا عشر", "ثلاثة عشر", "أربعة عشر", "خمسة عشر",
             "ستة عشر", "سبعة عشر", "ثمانية عشر", "تسعة عشر"]
    _tens = ["", "عشرة", "عشرون", "ثلاثون", "أربعون", "خمسون", "ستون", "سبعون", "ثمانون", "تسعون"]
    _hundreds = ["", "مئة", "مئتان", "ثلاثمئة", "أربعمئة", "خمسمئة", "ستمئة", "سبعمئة", "ثمانمئة", "تسعمئة"]

    if thousands:
        if thousands == 1:
            parts.append("ألف")
        elif thousands == 2:
            parts.append("ألفان")
        elif thousands <= 10:
            parts.append(_ones[thousands] + " آلاف")
        else:
            parts.append(_ones[thousands] + " ألف")

    if hundreds:
        parts.append(_hundreds[hundreds])

    sub = tens * 10 + ones
    if sub > 0:
        if sub <= 19:
            parts.append(_ones[sub])
        else:
            if ones:
                parts.append(_ones[ones] + " و" + _tens[tens])
            else:
                parts.append(_tens[tens])

    return " ".join(parts) if parts else "صفر"


def _expand_numbers(text: str) -> str:
    """Replace Western/Arabic-Indic digit sequences with spoken Arabic words."""
    def replace_match(m: re.Match) -> str:
        return _number_to_arabic_words(int(m.group()))
    return _NUMBER_RE.sub(replace_match, text)


def _sanitize_for_tts(text: str) -> str:
    """Normalize text for Arabic TTS: expand numbers, drop non-Arabic glyphs."""
    text = _expand_numbers(text)
    cleaned = _ARABIC_SAFE_RE.sub("", text)
    return re.sub(r"\s+", " ", cleaned).strip()


# Required fields per service — MUST stay in sync with the frontend
# `required: true` flags in voice-agent-frontend/src/data/services.js and the
# `*`-marked fields in the LLM system prompt. Used to validate submit_form so
# the agent gets real feedback ("still missing X") instead of a blind success.
REQUIRED_FIELDS: dict[str, list[str]] = {
    "passports": ["full_name", "national_id", "birth_date", "nationality",
                  "request_type", "phone", "address"],
    "national_id": ["full_name", "national_id", "birth_date", "request_type",
                    "phone", "address"],
    "appointments": ["full_name", "national_id", "service_type", "preferred_date",
                     "preferred_time", "branch", "phone"],
    "driving_license": ["full_name", "national_id", "license_number",
                        "license_expiry", "license_type", "phone", "address"],
    "travel": ["full_name", "national_id", "passport_number", "destination",
               "travel_date", "travel_purpose", "phone"],
    "document_delivery": ["full_name", "national_id", "document_type",
                          "delivery_address", "city", "district", "phone"],
    "missing_documents": ["full_name", "national_id", "document_type",
                          "loss_date", "loss_location", "loss_description", "phone"],
    "authorizations": ["authorizer_name", "authorizer_id", "authorized_name",
                       "authorized_id", "authorization_type", "start_date",
                       "end_date", "phone"],
}

# Arabic labels so the agent can ask for missing fields naturally.
FIELD_LABELS_AR: dict[str, str] = {
    "full_name": "الاسم الكامل", "national_id": "رقم الهوية الوطنية",
    "birth_date": "تاريخ الميلاد", "nationality": "الجنسية",
    "request_type": "نوع الطلب", "phone": "رقم الجوال", "address": "العنوان",
    "service_type": "نوع الخدمة", "preferred_date": "التاريخ المطلوب",
    "preferred_time": "الوقت المفضل", "branch": "الفرع",
    "license_number": "رقم رخصة القيادة", "license_expiry": "تاريخ انتهاء الرخصة",
    "license_type": "نوع الرخصة", "passport_number": "رقم جواز السفر",
    "destination": "دولة الوجهة", "travel_date": "تاريخ السفر",
    "travel_purpose": "الغرض من السفر", "document_type": "نوع الوثيقة",
    "delivery_address": "عنوان التوصيل", "city": "المدينة", "district": "الحي",
    "loss_date": "تاريخ الفقدان", "loss_location": "مكان الفقدان",
    "loss_description": "تفاصيل واقعة الفقدان", "authorizer_name": "اسم المفوِّض",
    "authorizer_id": "رقم هوية المفوِّض", "authorized_name": "اسم المفوَّض",
    "authorized_id": "رقم هوية المفوَّض", "authorization_type": "نوع التفويض",
    "start_date": "تاريخ بدء التفويض", "end_date": "تاريخ انتهاء التفويض",
}


SendFn = Callable[[str], Awaitable[None]]


class Pipeline:
    """Manages one browser session's full voice pipeline."""

    def __init__(self, send: SendFn):
        self._send = send
        self._vad = VADProcessor()
        self._stt = get_stt_service()
        self._llm = get_llm_service()
        self._history = ConversationHistory()   # per-session multi-turn context
        self._tts_voice = GROQ_TTS_VOICE        # per-session voice (override via set_config)
        self._current_service: Optional[str] = None  # set by navigate_to_service
        self._filled_fields: set[str] = set()         # field_names filled this form
        self._processing = False    # True while STT/LLM/TTS turn is in flight
        self._tts_playing = False   # True while audio chunks are being sent
        self._tts_started_ts: float = 0.0  # perf_counter() when TTS started; 0 if not playing
        self._barge_in_event = asyncio.Event()
        self._turn_task: asyncio.Task | None = None
        self._speech_start_ts: float = 0.0   # perf_counter when VAD SPEECH_START fired
        # Direct Groq TTS client (bypasses tts_server)
        self._groq_tts_client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=5.0, read=60.0, write=10.0, pool=5.0),
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
        )

    # ── Public interface ──────────────────────────────────────────────────────

    def apply_config(self, voice: str | None, instructions: str | None) -> None:
        """Apply per-session overrides sent by the client before the call.
        Empty/blank values keep the env defaults."""
        if voice and voice.strip():
            self._tts_voice = voice.strip()
        if instructions and instructions.strip():
            self._history.system_prompt = instructions
        logger.info("Applied session config: voice=%s", self._tts_voice)

    def feed_audio(self, pcm_bytes: bytes) -> None:
        """Push raw PCM bytes into the VAD. Call from the WebSocket receiver.

        While TTS is playing we drop incoming mic frames so the bot's own voice
        (leaking back through the speaker → mic) doesn't trigger a false
        barge-in that flushes the audio the user is supposed to hear. Set
        BARGE_IN_ENABLED=true to restore the old behavior.
        """
        if self._tts_playing and not _BARGE_IN_ENABLED:
            return
        self._vad.feed_chunk(pcm_bytes)

    async def run_vad_loop(self) -> None:
        """Continuously drains VAD events and triggers pipeline turns."""
        while True:
            event = await self._vad.next_event()

            if event is VADEvent.SPEECH_START:
                self._speech_start_ts = time.perf_counter()
                # Notify frontend for UI indicator only — do NOT flush audio yet.
                # We wait for SPEECH_END to confirm it's real speech (>= min ms),
                # otherwise a noise burst would stop the bot's audio immediately.
                await self._send(to_json(VadStartMsg()))

            elif isinstance(event, tuple) and event[0] is VADEvent.SPEECH_END:
                _, audio_bytes = event
                await self._send(to_json(VadEndMsg()))

                # ── Barge-in: user finished speaking, cancel agent turn ────────
                if self._processing and _BARGE_IN_ENABLED:
                    elapsed_ms = (time.perf_counter() - self._tts_started_ts) * 1000 if self._tts_started_ts else 9999
                    speech_ms = (time.perf_counter() - self._speech_start_ts) * 1000 if self._speech_start_ts else 0
                    if speech_ms < _BARGE_IN_MIN_SPEECH_MS:
                        logger.info("Barge-in ignored: speech too short (%.0fms < %dms) — likely noise",
                                    speech_ms, _BARGE_IN_MIN_SPEECH_MS)
                        continue
                    if elapsed_ms >= _BARGE_IN_GRACE_MS:
                        # Confirmed real speech — now tell frontend to flush audio
                        await self._send(to_json(BargeInMsg()))
                        await self._send(to_json(FlushMsg()))
                        self._barge_in_event.set()
                        if self._turn_task and not self._turn_task.done():
                            self._turn_task.cancel()
                            try:
                                await self._turn_task
                            except (asyncio.CancelledError, Exception):
                                pass
                        logger.info("Barge-in SPEECH_END: cancelled turn, starting new")
                        self._barge_in_event.clear()
                        self._processing = False
                        self._tts_playing = False
                        self._tts_started_ts = 0.0
                        self._turn_task = asyncio.create_task(self._run_turn(audio_bytes))
                        continue
                    else:
                        logger.info("Barge-in ignored: only %.0fms into turn (grace=%dms)",
                                    elapsed_ms, _BARGE_IN_GRACE_MS)
                        continue

                # ── Normal turn (agent idle) ───────────────────────────────────
                if not self._processing:
                    self._barge_in_event.clear()
                    self._turn_task = asyncio.create_task(self._run_turn(audio_bytes))

    async def switch_model(self, model_name: str) -> None:
        """Hot-swap the STT model and confirm via WebSocket."""
        try:
            await self._stt.switch_model(model_name)
            await self._send(to_json(ModelSwitchedMsg(model=self._stt.current_model)))
        except Exception as exc:
            await self._send(to_json(ErrorMsg(message=f"Model switch failed: {exc}")))


    async def close(self) -> None:
        if self._turn_task and not self._turn_task.done():
            self._turn_task.cancel()
            try:
                await self._turn_task
            except (asyncio.CancelledError, Exception):
                pass
        await self._groq_tts_client.aclose()

    # ── Tool calls ──────────────────────────────────────────────────────────────

    async def _emit_tool_call(self, name: str, args: dict) -> Optional[dict]:
        """Handle an LLM tool call: track form state, validate submit_form, and
        forward valid calls to the browser so it can drive the UI.

        Returns the tool result fed back to the model. For submit_form with
        missing required fields we return the list of what's still needed (and do
        NOT forward the submit), so the agent asks for them instead of falsely
        telling the user the form was submitted.
        """
        if name == "navigate_to_service":
            service_id = (args.get("service_id") or "").strip()
            if service_id != self._current_service:
                self._current_service = service_id
                self._filled_fields.clear()
            await self._send(to_json(ToolCallMsg(name=name, args=args)))
            return {"success": True}

        if name == "fill_form_field":
            field_name = (args.get("field_name") or "").strip()
            value = str(args.get("value") or "").strip()
            if field_name and value:
                self._filled_fields.add(field_name)
            await self._send(to_json(ToolCallMsg(name=name, args=args)))
            return {"success": True}

        if name == "submit_form":
            required = REQUIRED_FIELDS.get(self._current_service or "", [])
            if not self._current_service:
                return {"success": False,
                        "message": "لم يتم اختيار خدمة بعد. اطلب من المستخدم تحديد الخدمة أولاً."}
            missing = [f for f in required if f not in self._filled_fields]
            if missing:
                labels = [FIELD_LABELS_AR.get(f, f) for f in missing]
                logger.info("submit_form blocked: missing %s", missing)
                return {
                    "success": False,
                    "missing_fields": missing,
                    "message": ("لا يمكن الإرسال بعد. الحقول المطلوبة الناقصة: "
                                + "، ".join(labels)
                                + ". اسأل المستخدم عنها واحداً تلو الآخر ثم استدعِ submit_form مرة أخرى."),
                }
            # All required fields collected — forward the real submit.
            await self._send(to_json(ToolCallMsg(name=name, args=args)))
            return {"success": True}

        # Unknown tool — forward as-is.
        await self._send(to_json(ToolCallMsg(name=name, args=args)))
        return {"success": True}

    # ── Turn execution ────────────────────────────────────────────────────────

    async def _run_turn(self, audio_bytes: bytes) -> None:
        self._processing = True
        timers = TurnTimers()
        tts_task: Optional[asyncio.Task] = None
        sentence_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        try:
            # ── T-01: STT ────────────────────────────────────────────────────
            stt_result = await self._stt.transcribe(audio_bytes)
            timers.mark_stt_done()

            if not stt_result.text.strip():
                logger.info("Empty STT result — skipping turn")
                await self._send(to_json(TTSDoneMsg(total_ms=0)))
                return

            await self._send(to_json(TranscriptMsg(
                text=stt_result.text,
                stt_ms=timers.t01_stt_ms or stt_result.duration_ms,
                model=stt_result.model_used,
            )))

            # ── T-02: LLM (collect full response) ────────────────────────────
            timers.mark_llm_start()

            token_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
            llm_task = asyncio.create_task(
                self._llm.run_turn(
                    stt_result.text, token_queue, self._emit_tool_call, self._history
                )
            )

            raw_parts: list[str] = []
            first_sentence: str = ""
            first_sent = False
            buffer = ""
            # Sentence-end punctuation for Arabic
            _SENT_END = re.compile(r"[.؟!،\n]")

            while True:
                token = await token_queue.get()
                if token is None:
                    break
                timers.mark_llm_first_token()
                raw_parts.append(token)
                display_token = strip_non_arabic(token)
                if display_token:
                    await self._send(to_json(LLMTokenMsg(token=display_token)))
                # Detect first sentence boundary to fire TTS early
                # Require at least 25 chars so we don't fire on "طيب،" or "زين،"
                if not first_sent:
                    buffer += token
                    if len(buffer.strip()) >= 25 and _SENT_END.search(buffer):
                        # Split at the LAST punctuation — prevents mid-word cuts
                        # when the LLM emits a token that straddles a boundary.
                        last_punct = max(
                            (buffer.rfind(ch) for ch in ".؟!،\n" if ch in buffer),
                            default=-1,
                        )
                        split_at = last_punct + 1 if last_punct >= 0 else len(buffer)
                        first_sentence = strip_non_arabic(buffer[:split_at])
                        first_sent = True

            llm_result = await llm_task
            # Join raw tokens first (preserves inter-word spaces), then clean once
            full_text = strip_non_arabic("".join(raw_parts))

            await self._send(to_json(LLMDoneMsg(
                full_text=full_text,
                llm_ms=timers.t02_llm_ms or llm_result.duration_ms,
            )))

            # ── T-03/T-04: TTS — single call with full response ──────────────
            # One TTS call avoids the audible gap that hybrid (2-call) splitting
            # creates between the first sentence and the remainder.
            self._barge_in_event.clear()
            self._tts_playing = True
            self._tts_started_ts = time.perf_counter()
            await self._send(to_json(TTSStartMsg()))
            timers.mark_tts_start()

            if full_text and not self._barge_in_event.is_set():
                if first_sent and first_sentence and first_sentence != full_text:
                    remainder = full_text[len(first_sentence):].strip()
                    # Prefetch sentence 2 concurrently while sentence 1 streams —
                    # eliminates the silence gap between the two TTS calls.
                    prefetch: asyncio.Task | None = None
                    if remainder:
                        prefetch = asyncio.create_task(
                            self._fetch_tts_pcm(_sanitize_for_tts(remainder))
                        )
                    await self._stream_tts_sentence(first_sentence, timers)
                    if remainder and not self._barge_in_event.is_set():
                        pcm2 = await prefetch if prefetch else None
                        if pcm2:
                            await self._stream_pcm(pcm2, timers)
                        else:
                            await self._stream_tts_sentence(remainder, timers)
                    elif prefetch:
                        prefetch.cancel()
                else:
                    await self._stream_tts_sentence(full_text, timers)

            tts_task = None
            self._tts_playing = False
            await self._send(to_json(TTSDoneMsg(total_ms=timers.t04_total_ms or 0)))

        except asyncio.CancelledError:
            # barge_in_event is already set by the caller; _stream_tts_sentence
            # checks it on every chunk so it will stop naturally.
            raise
        except Exception as exc:
            logger.exception("Pipeline turn error: %s", exc)
            await self._send(to_json(ErrorMsg(message=str(exc))))
        finally:
            self._processing = False
            self._tts_playing = False
            self._tts_started_ts = 0.0

    # ── TTS streaming ─────────────────────────────────────────────────────────

    async def _tts_consumer(
        self,
        sentence_queue: asyncio.Queue,
        timers: TurnTimers,
    ) -> None:
        """Pull sentences off the queue; stream TTS audio for each in order."""
        while True:
            sentence = await sentence_queue.get()
            if sentence is None:
                return
            if self._barge_in_event.is_set():
                # Drain remaining sentences without synthesising them
                continue
            cleaned = _sanitize_for_tts(sentence)
            if not cleaned:
                logger.info("Skipping TTS for empty/non-Arabic phrase: %r", sentence[:40])
                continue
            try:
                await self._stream_tts_sentence(cleaned, timers)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                # One bad sentence shouldn't kill the rest of the turn
                logger.warning("TTS sentence failed (%r): %s", sentence[:40], exc)

    async def _fetch_tts_pcm(self, text: str) -> Optional[bytes]:
        """Fetch TTS from Groq and return raw PCM bytes. Returns None on error."""
        if not text or self._barge_in_event.is_set():
            return None
        try:
            resp = await self._groq_tts_client.post(GROQ_TTS_ENDPOINT, json={
                "model": GROQ_TTS_MODEL,
                "voice": self._tts_voice,
                "input": text,
                "response_format": "wav",
            })
            resp.raise_for_status()
            wav_bytes = resp.content
            try:
                with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                    return wf.readframes(wf.getnframes())
            except Exception:
                return wav_bytes
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("TTS prefetch failed: %s", exc)
            return None

    async def _stream_pcm(self, pcm: bytes, timers: TurnTimers) -> None:
        """Stream raw PCM bytes to the browser in chunks."""
        if not pcm or self._barge_in_event.is_set():
            return
        if timers.tts_first_chunk_ts is None:
            timers.mark_tts_first_chunk()
        for i in range(0, len(pcm), TTS_CHUNK_SIZE):
            if self._barge_in_event.is_set():
                logger.info("TTS stream cancelled mid-sentence due to barge-in")
                return
            chunk = pcm[i:i + TTS_CHUNK_SIZE]
            first_chunk_ms = timers.t03_tts_ms if i == 0 else None
            await self._send(to_json(AudioChunkOutMsg(
                data=base64.b64encode(chunk).decode(),
                first_chunk_ms=first_chunk_ms,
            )))

    async def _stream_tts_sentence(self, text: str, timers: TurnTimers) -> None:
        """Fetch and stream a single TTS sentence."""
        if self._barge_in_event.is_set():
            return
        pcm = await self._fetch_tts_pcm(_sanitize_for_tts(text))
        if pcm:
            await self._stream_pcm(pcm, timers)



# ── Phrase / sentence splitting helpers ──────────────────────────────────────

def _extract_first_phrase(buffer: str) -> tuple[str, str]:
    """
    Pull the *shortest reasonable* first phrase off the buffer so audio reaches
    the user's ear as fast as possible. Priority:
      1. Hard terminator (.!؟?\n) within the buffer → emit up to and including it.
      2. First whitespace after FIRST_PHRASE_MIN_CHARS → emit one short word.
      3. Buffer reached FIRST_PHRASE_MAX_CHARS without a space → emit it all.
      4. Otherwise wait.
    """
    for i, ch in enumerate(buffer):
        if ch in HARD_TERMINATORS:
            return buffer[: i + 1].strip(), buffer[i + 1 :]
    if len(buffer) >= FIRST_PHRASE_MIN_CHARS:
        sp = buffer.find(" ", FIRST_PHRASE_MIN_CHARS)
        if sp > 0:
            return buffer[:sp].strip(), buffer[sp + 1 :]
    if len(buffer) >= FIRST_PHRASE_MAX_CHARS:
        return buffer.strip(), ""
    return "", buffer


def _extract_sentence(buffer: str) -> tuple[Optional[str], str]:
    """Pull one complete sentence off the buffer; None if no terminator yet."""
    for i, ch in enumerate(buffer):
        if ch in SENTENCE_BREAKERS:
            return buffer[: i + 1].strip(), buffer[i + 1 :]
    return None, buffer
