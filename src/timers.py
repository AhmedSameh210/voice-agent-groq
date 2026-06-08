"""
T-01 through T-04 elapsed time measurement helpers.

T-01  STT elapsed:       end of user speech → transcript received by UI
T-02  LLM elapsed:       transcript sent to LLM → first token received
T-03  TTS elapsed:       LLM response sent to TTS → first audio byte received by browser
T-04  Total round-trip:  end of user speech → first audio byte received by browser
"""
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TurnTimers:
    """Holds all timestamps for one conversation turn."""
    speech_end_ts: float = field(default_factory=time.perf_counter)  # T-01/T-04 start
    stt_done_ts: Optional[float] = None
    llm_start_ts: Optional[float] = None
    llm_first_token_ts: Optional[float] = None
    tts_start_ts: Optional[float] = None
    tts_first_chunk_ts: Optional[float] = None

    # ── mark helpers ──────────────────────────────────────────────────────────

    def mark_stt_done(self):
        self.stt_done_ts = time.perf_counter()

    def mark_llm_start(self):
        self.llm_start_ts = time.perf_counter()

    def mark_llm_first_token(self):
        if self.llm_first_token_ts is None:
            self.llm_first_token_ts = time.perf_counter()

    def mark_tts_start(self):
        self.tts_start_ts = time.perf_counter()

    def mark_tts_first_chunk(self):
        if self.tts_first_chunk_ts is None:
            self.tts_first_chunk_ts = time.perf_counter()

    # ── derived durations (ms) ────────────────────────────────────────────────

    @property
    def t01_stt_ms(self) -> Optional[int]:
        """T-01: end of speech → transcript available."""
        if self.stt_done_ts is not None:
            return int((self.stt_done_ts - self.speech_end_ts) * 1000)
        return None

    @property
    def t02_llm_ms(self) -> Optional[int]:
        """T-02: transcript sent → first LLM token."""
        if self.llm_start_ts is not None and self.llm_first_token_ts is not None:
            return int((self.llm_first_token_ts - self.llm_start_ts) * 1000)
        return None

    @property
    def t03_tts_ms(self) -> Optional[int]:
        """T-03: LLM response sent to TTS → first audio byte."""
        if self.tts_start_ts is not None and self.tts_first_chunk_ts is not None:
            return int((self.tts_first_chunk_ts - self.tts_start_ts) * 1000)
        return None

    @property
    def t04_total_ms(self) -> Optional[int]:
        """T-04: end of speech → first audio byte."""
        if self.tts_first_chunk_ts is not None:
            return int((self.tts_first_chunk_ts - self.speech_end_ts) * 1000)
        return None
