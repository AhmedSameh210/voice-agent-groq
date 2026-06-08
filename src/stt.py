"""
STT service — supports Whisper (faster-whisper), Groq Whisper API, and Voxtral Realtime.
Active model selected by STT_MODEL env var at startup; switchable at runtime.
"""
import io
import os
import time
import asyncio
import logging
import struct
import wave
from dataclasses import dataclass
from typing import Optional

import httpx
import numpy as np
try:
    import noisereduce as nr
    _NOISEREDUCE_AVAILABLE = True
except ImportError:
    _NOISEREDUCE_AVAILABLE = False

logger = logging.getLogger(__name__)

# ── Configuration ────────────────────────────────────────────────────────────

STT_MODEL_ENV = os.getenv("STT_MODEL", "groq-whisper")
STT_MODEL_DIR = os.getenv("STT_MODEL_DIR", "./models/whisper-large-v3-turbo")
STT_MODEL_ALT = os.getenv("STT_MODEL_ALT", "voxtral-realtime")
STT_MODEL_ALT_DIR = os.getenv("STT_MODEL_ALT_DIR", "./models/voxtral-realtime")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_STT_MODEL = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")

WHISPER_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
WHISPER_LANGUAGE = "ar"

# Khaliji-biased decoding prompt — primes Whisper toward Saudi Gulf vocabulary
# rather than Modern Standard Arabic. Words: "what", "how are you", "good",
# "I want", "I don't know", "God willing", "yes", "no".
WHISPER_INITIAL_PROMPT = os.getenv(
    "WHISPER_INITIAL_PROMPT",
    "وش، كيفك، زين، أبي، ما أدري، إن شاء الله، أيوه، لا.",
)

# Domain prompt for the Groq STT path — primes Whisper toward the exact service
# names so a spoken service word ("هوية" / "جوازات") isn't misheard as something
# else, which would send the agent to the wrong screen. Env-overridable.
GROQ_STT_PROMPT = os.getenv(
    "GROQ_STT_PROMPT",
    "مصلحة الجوازات. الخدمات: جوازات، جواز سفر، هوية وطنية، بطاقة هوية، "
    "حجز موعد، رخصة قيادة، تصريح سفر، توصيل وثائق، بلاغ فقدان، تفويض. "
    "رقم الهوية الوطنية، الاسم الكامل، تاريخ الميلاد، رقم الجوال.",
)

# Domain-specific STT corrections — Whisper confuses acoustically similar Arabic
# words (e.g. ص vs س). Applied after every transcription, zero latency cost.
_STT_CORRECTIONS: list[tuple[str, str]] = [
    ("جواز صفر", "جواز سفر"),
    ("جواس صفر", "جواز سفر"),
    ("جواز سفار", "جواز سفر"),
    ("جوازات صفر", "جوازات سفر"),
    ("الجواز صفر", "جواز سفر"),
    ("الجواز الصفر", "جواز السفر"),
]


def _apply_stt_corrections(text: str) -> str:
    for wrong, correct in _STT_CORRECTIONS:
        text = text.replace(wrong, correct)
    return text

# Map config names → internal identifiers
_WHISPER_IDS = {"whisper-large-v3-turbo", "whisper"}
_GROQ_WHISPER_IDS = {"groq-whisper", "groq-whisper-large-v3-turbo"}
_VOXTRAL_IDS = {"voxtral-realtime", "voxtral"}


# ── Result type ──────────────────────────────────────────────────────────────

@dataclass
class STTResult:
    text: str
    language: str
    duration_ms: int
    model_used: str

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "language": self.language,
            "duration_ms": self.duration_ms,
            "model_used": self.model_used,
        }


# ── Whisper backend ──────────────────────────────────────────────────────────

class WhisperBackend:
    """faster-whisper wrapper for Arabic STT."""

    MODEL_NAME = "whisper-large-v3-turbo"

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._model = None

    def load(self):
        from faster_whisper import WhisperModel

        device = "cuda" if _cuda_available() else "cpu"
        # T4 (Turing) handles plain float16 better than int8_float16.
        # Override via WHISPER_COMPUTE_TYPE for L4/A100/H100 etc.
        default_compute = "float16" if device == "cuda" else "int8"
        compute_type = os.getenv("WHISPER_COMPUTE_TYPE", default_compute)

        logger.info(
            "Loading Whisper from %s on %s (%s)", self.model_dir, device, compute_type
        )
        self._model = WhisperModel(
            self.model_dir,
            device=device,
            compute_type=compute_type,
            local_files_only=True,
        )
        logger.info("Whisper loaded")

    def unload(self):
        self._model = None
        _maybe_empty_cuda_cache()
        logger.info("Whisper unloaded")

    def transcribe(self, audio_bytes: bytes) -> STTResult:
        if self._model is None:
            raise RuntimeError("Whisper model not loaded")

        audio_np = _pcm_bytes_to_float32(audio_bytes)
        amplitude = float(np.abs(audio_np).mean())
        # Skip true silence to avoid Whisper hallucination on zero-energy audio
        if amplitude < 0.02:
            logger.info("STT skip: silent audio (amp=%.6f, dur=%.2fs)",
                        amplitude, len(audio_np) / 16000.0)
            return STTResult(text="", language="ar", duration_ms=1, model_used=self.MODEL_NAME)

        # Boost quiet mic signals — browser mic often sends 5–15% amplitude.
        # Clamp to [-1, 1] to avoid distortion on loud audio.
        gain = float(os.getenv("WHISPER_GAIN", "2.0"))
        if gain != 1.0:
            audio_np = np.clip(audio_np * gain, -1.0, 1.0)

        # Pad audio to at least 1s — Whisper struggles with very short clips
        min_samples = 16000
        if len(audio_np) < min_samples:
            audio_np = np.pad(audio_np, (0, min_samples - len(audio_np)))

        t0 = time.perf_counter()

        segments, info = self._model.transcribe(
            audio_np,
            language=WHISPER_LANGUAGE,
            beam_size=WHISPER_BEAM_SIZE,
            vad_filter=False,
            no_speech_threshold=0.60,
            condition_on_previous_text=False,
            initial_prompt=None,  # removed: causes hallucinations on short clips
        )
        seg_list = list(segments)
        text = " ".join(s.text.strip() for s in seg_list).strip()
        duration_ms = int((time.perf_counter() - t0) * 1000)
        logger.info(
            "STT done: amp=%.4f dur=%.2fs segs=%d no_speech_prob=%.2f text=%r",
            amplitude, len(audio_np) / 16000.0, len(seg_list),
            getattr(seg_list[0], "no_speech_prob", -1) if seg_list else -1,
            text[:80],
        )

        return STTResult(
            text=text,
            language="ar",
            duration_ms=duration_ms,
            model_used=self.MODEL_NAME,
        )


# ── Groq Whisper backend ─────────────────────────────────────────────────────

class GroqWhisperBackend:
    """Groq-hosted Whisper API — no local GPU needed, very low latency."""

    MODEL_NAME = "groq-whisper"

    def __init__(self):
        self._client = httpx.Client(
            base_url="https://api.groq.com/openai/v1",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            timeout=httpx.Timeout(connect=5.0, read=30.0, write=10.0, pool=5.0),
        )

    def load(self):
        logger.info("Groq Whisper backend ready (model: %s)", GROQ_STT_MODEL)

    def unload(self):
        self._client.close()
        logger.info("Groq Whisper backend closed")

    def transcribe(self, audio_bytes: bytes) -> STTResult:
        """Send PCM bytes to Groq Whisper API as a WAV file."""
        audio_np = _pcm_bytes_to_float32(audio_bytes)
        amplitude = float(np.abs(audio_np).mean())
        duration_s = len(audio_np) / 16000.0

        if amplitude < 0.02:
            logger.info("STT skip: silent audio (amp=%.6f)", amplitude)
            return STTResult(text="", language="ar", duration_ms=1, model_used=self.MODEL_NAME)

        # Whisper hallucinates on clips shorter than ~0.8s — skip them
        if duration_s < 0.8:
            logger.info("STT skip: audio too short (%.2fs) — likely noise", duration_s)
            return STTResult(text="", language="ar", duration_ms=1, model_used=self.MODEL_NAME)

        # Denoise: remove background noise before sending to Whisper.
        # stationary=False handles non-stationary street/environment noise better.
        # prop_decrease=0.95 is aggressive — reduces most noise energy.
        if _NOISEREDUCE_AVAILABLE:
            try:
                audio_np = nr.reduce_noise(
                    y=audio_np,
                    sr=16000,
                    stationary=False,
                    prop_decrease=0.95,
                    n_fft=512,
                    time_constant_s=0.5,
                )
            except Exception as e:
                logger.warning("Denoiser failed (non-fatal): %s", e)

        # Convert PCM float32 → WAV bytes for the API
        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)   # 16-bit
            wf.setframerate(16000)
            pcm_int16 = (audio_np * 32767).clip(-32768, 32767).astype("int16")
            wf.writeframes(pcm_int16.tobytes())
        wav_bytes = wav_buf.getvalue()

        t0 = time.perf_counter()
        response = self._client.post(
            "/audio/transcriptions",
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data={
                "model": GROQ_STT_MODEL,
                "language": "ar",
                "response_format": "json",
                "temperature": 0,
                "prompt": GROQ_STT_PROMPT,
            },
        )
        response.raise_for_status()
        text = _apply_stt_corrections(response.json().get("text", "").strip())
        duration_ms = int((time.perf_counter() - t0) * 1000)

        logger.info("Groq STT done: amp=%.4f dur=%dms text=%r", amplitude, duration_ms, text[:80])
        return STTResult(
            text=text,
            language="ar",
            duration_ms=duration_ms,
            model_used=self.MODEL_NAME,
        )


# ── Voxtral backend ──────────────────────────────────────────────────────────

class VoxtralBackend:
    """Voxtral Realtime wrapper using HuggingFace transformers."""

    MODEL_NAME = "voxtral-realtime"

    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self._pipe = None

    def load(self):
        if not os.path.isdir(self.model_dir) or not os.listdir(self.model_dir):
            raise RuntimeError(
                f"Voxtral model directory not found or empty: {self.model_dir}. "
                "Run scripts/setup.sh to download models."
            )

        from transformers import pipeline as hf_pipeline
        import torch

        device = 0 if _cuda_available() else -1
        logger.info("Loading Voxtral from %s on device %s", self.model_dir, device)

        try:
            self._pipe = hf_pipeline(
                "automatic-speech-recognition",
                model=self.model_dir,
                device=device,
                dtype=torch.float16 if device >= 0 else torch.float32,
            )
        except (RuntimeError, torch.cuda.OutOfMemoryError):
            logger.warning("Voxtral GPU load failed, retrying on CPU")
            if device >= 0:
                _maybe_empty_cuda_cache()
            self._pipe = hf_pipeline(
                "automatic-speech-recognition",
                model=self.model_dir,
                device=-1,
                dtype=torch.float32,
            )
        logger.info("Voxtral loaded")

    def unload(self):
        self._pipe = None
        _maybe_empty_cuda_cache()
        logger.info("Voxtral unloaded")

    def transcribe(self, audio_bytes: bytes) -> STTResult:
        if self._pipe is None:
            raise RuntimeError("Voxtral model not loaded")

        audio_np = _pcm_bytes_to_float32(audio_bytes)
        t0 = time.perf_counter()

        try:
            result = self._pipe(
                {"raw": audio_np, "sampling_rate": 16000},
                generate_kwargs={"num_beams": 1, "max_new_tokens": 256},
            )
            text = result["text"].strip() if isinstance(result, dict) else ""
        except RuntimeError:
            text = ""
        duration_ms = int((time.perf_counter() - t0) * 1000)

        return STTResult(
            text=text,
            language="ar",
            duration_ms=duration_ms,
            model_used=self.MODEL_NAME,
        )


# ── STT Service (switchable) ─────────────────────────────────────────────────

class STTService:
    """
    Manages the active STT backend.  Thread-safe model switching via asyncio lock.
    """

    def __init__(self):
        self._lock = asyncio.Lock()
        self._backend: Optional[WhisperBackend | VoxtralBackend] = None
        self._current_model: str = ""

    async def initialize(self, model_name: Optional[str] = None):
        """Load the model specified by model_name (or STT_MODEL env var)."""
        name = model_name or STT_MODEL_ENV
        async with self._lock:
            await asyncio.get_event_loop().run_in_executor(None, self._load_model, name)

    def _load_model(self, model_name: str):
        """Blocking: unload current backend, load new one. No-op if same model already active."""
        normalized = model_name.lower()
        if (normalized in _WHISPER_IDS and self._current_model == WhisperBackend.MODEL_NAME) or \
           (normalized in _GROQ_WHISPER_IDS and self._current_model == GroqWhisperBackend.MODEL_NAME) or \
           (normalized in _VOXTRAL_IDS and self._current_model == VoxtralBackend.MODEL_NAME):
            logger.info("STT model '%s' already active — skipping reload", self._current_model)
            return

        if self._backend is not None:
            logger.info("Unloading current STT backend: %s", self._current_model)
            self._backend.unload()
            self._backend = None

        if normalized in _GROQ_WHISPER_IDS:
            backend = GroqWhisperBackend()
            backend.load()
            self._backend = backend
            self._current_model = GroqWhisperBackend.MODEL_NAME

        elif normalized in _WHISPER_IDS:
            backend = WhisperBackend(STT_MODEL_DIR)
            backend.load()
            self._backend = backend
            self._current_model = WhisperBackend.MODEL_NAME

        elif normalized in _VOXTRAL_IDS:
            backend = VoxtralBackend(STT_MODEL_ALT_DIR)
            backend.load()
            self._backend = backend
            self._current_model = VoxtralBackend.MODEL_NAME

        else:
            raise ValueError(f"Unknown STT model: {model_name!r}")

        logger.info("STT backend switched to: %s", self._current_model)

    async def switch_model(self, model_name: str):
        """Switch to a different STT model (called from WebSocket handler)."""
        async with self._lock:
            await asyncio.get_event_loop().run_in_executor(
                None, self._load_model, model_name
            )

    async def transcribe(self, audio_bytes: bytes) -> STTResult:
        """Transcribe PCM audio bytes. Returns STTResult with T-01 timer."""
        async with self._lock:
            if self._backend is None:
                raise RuntimeError("STT service not initialized")
            return await asyncio.get_event_loop().run_in_executor(
                None, self._backend.transcribe, audio_bytes
            )

    @property
    def current_model(self) -> str:
        return self._current_model


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pcm_bytes_to_float32(audio_bytes: bytes) -> np.ndarray:
    """Convert 16-bit PCM bytes (16kHz, mono) to float32 numpy array."""
    audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)
    return audio_int16.astype(np.float32) / 32768.0


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _maybe_empty_cuda_cache():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# ── Module-level singleton ────────────────────────────────────────────────────

_stt_service: Optional[STTService] = None


def get_stt_service() -> STTService:
    global _stt_service
    if _stt_service is None:
        _stt_service = STTService()
    return _stt_service
