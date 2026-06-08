"""
Silero VAD wrapper — server-side voice activity detection.

Consumes 16-bit PCM frames at 16kHz mono streamed from the browser.
Emits speech_start / speech_end events with the accumulated audio segment.
"""
import asyncio
import collections
import logging
import os
import time
from enum import Enum, auto
from typing import AsyncIterator, Callable, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

# ── Configuration (from env) ──────────────────────────────────────────────────

SAMPLE_RATE = 16000
FRAME_DURATION_MS = 32          # Silero expects 32ms frames at 16kHz
FRAME_SAMPLES = int(SAMPLE_RATE * FRAME_DURATION_MS / 1000)  # 512 samples

VAD_THRESHOLD_START = float(os.getenv("VAD_THRESHOLD", "0.85"))
VAD_THRESHOLD_END = float(os.getenv("VAD_THRESHOLD_END", "0.55"))
VAD_MIN_SILENCE_MS = int(os.getenv("VAD_MIN_SILENCE_MS", "600"))
VAD_SPEECH_PAD_MS = int(os.getenv("VAD_SPEECH_PAD_MS", "100"))

_SILENCE_FRAMES = int(VAD_MIN_SILENCE_MS / FRAME_DURATION_MS)
_PAD_FRAMES = int(VAD_SPEECH_PAD_MS / FRAME_DURATION_MS)


# ── VAD event types ───────────────────────────────────────────────────────────

class VADEvent(Enum):
    SPEECH_START = auto()
    SPEECH_END = auto()


# ── Model loader (singleton) ──────────────────────────────────────────────────

_vad_model = None
_vad_utils = None


def _load_silero():
    global _vad_model, _vad_utils
    if _vad_model is None:
        logger.info("Loading Silero VAD from torch.hub...")
        _vad_model, _vad_utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
            trust_repo=True,
        )
        _vad_model.eval()
        logger.info("Silero VAD loaded")
    return _vad_model, _vad_utils


# ── Per-session VAD state machine ─────────────────────────────────────────────

class VADProcessor:
    """
    Stateful VAD processor for one WebSocket session.
    Call feed_chunk() with each incoming PCM byte-string.
    Async-iterate events via events().
    """

    def __init__(self):
        self._model, _ = _load_silero()
        self._model.reset_states()          # clear shared model state for this session

        self._buffer = bytearray()          # incoming bytes not yet processed
        self._speech_frames: list[np.ndarray] = []   # frames inside current utterance
        self._pre_roll: collections.deque = collections.deque(maxlen=_PAD_FRAMES)
        self._silence_count = 0
        self._in_speech = False
        self._speech_start_time: Optional[float] = None

        self._event_queue: asyncio.Queue = asyncio.Queue()

    def feed_chunk(self, pcm_bytes: bytes) -> None:
        """Ingest raw PCM bytes. Internally frames and runs VAD. Thread-safe-ish."""
        self._buffer.extend(pcm_bytes)

        # process complete frames
        frame_bytes = FRAME_SAMPLES * 2  # 16-bit = 2 bytes/sample
        while len(self._buffer) >= frame_bytes:
            frame_raw = bytes(self._buffer[:frame_bytes])
            del self._buffer[:frame_bytes]
            self._process_frame(frame_raw)

    def _process_frame(self, frame_raw: bytes) -> None:
        frame_int16 = np.frombuffer(frame_raw, dtype=np.int16)
        frame_f32 = frame_int16.astype(np.float32) / 32768.0
        tensor = torch.from_numpy(frame_f32).unsqueeze(0)  # (1, 512)

        with torch.no_grad():
            prob = self._model(tensor, SAMPLE_RATE)
        speech_prob = prob.item()

        if not self._in_speech:
            self._pre_roll.append(frame_f32)
            if speech_prob >= VAD_THRESHOLD_START:
                self._in_speech = True
                self._speech_start_time = time.perf_counter()
                self._silence_count = 0
                # include pre-roll frames
                self._speech_frames = list(self._pre_roll)
                self._event_queue.put_nowait(VADEvent.SPEECH_START)
        else:
            self._speech_frames.append(frame_f32)
            if speech_prob < VAD_THRESHOLD_END:
                self._silence_count += 1
                if self._silence_count >= _SILENCE_FRAMES:
                    self._in_speech = False
                    audio_np = np.concatenate(self._speech_frames)
                    # trim trailing silence back to pad
                    keep = max(0, len(self._speech_frames) - (self._silence_count - _PAD_FRAMES))
                    audio_np = np.concatenate(self._speech_frames[:keep])
                    audio_bytes = (audio_np * 32768).astype(np.int16).tobytes()
                    self._speech_frames = []
                    self._pre_roll.clear()
                    self._silence_count = 0
                    self._event_queue.put_nowait((VADEvent.SPEECH_END, audio_bytes))
            else:
                self._silence_count = 0

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    async def next_event(self):
        """Wait for and return the next VAD event."""
        return await self._event_queue.get()

    def has_event(self) -> bool:
        return not self._event_queue.empty()

    def get_event_nowait(self):
        """Non-blocking. Returns None if no event pending."""
        try:
            return self._event_queue.get_nowait()
        except asyncio.QueueEmpty:
            return None

    def reset_state(self):
        """Reset hidden states and buffers — call after model switch or barge-in."""
        self._model.reset_states()
        self._buffer = bytearray()
        self._speech_frames = []
        self._pre_roll.clear()
        self._silence_count = 0
        self._in_speech = False
        # drain pending events so callers see a clean slate
        while not self._event_queue.empty():
            try:
                self._event_queue.get_nowait()
            except Exception:
                break
