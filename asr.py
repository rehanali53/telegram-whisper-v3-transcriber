"""
asr.py
------
Local Whisper (faster-whisper) transcription on GPU.

The model is loaded ONCE at module import time so the Telegram bot process
pays the warm-up cost only on startup, not on every voice message.

Environment variables (loaded by bot.py before this module is imported):
  WHISPER_MODEL_NAME  – default "medium"  (any Whisper model size string)
  WHISPER_DEVICE      – default "cuda"    (set to "cpu" to force CPU)
  WHISPER_COMPUTE     – default "float16" for GPU, "int8" for CPU fallback
"""

from __future__ import annotations

import logging
import os

import torch
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration from environment (bot.py loads .env before importing asr)
# ---------------------------------------------------------------------------
_MODEL_NAME: str = os.getenv("WHISPER_MODEL_NAME", "medium")

# Detect CUDA availability; allow override via env var.
_cuda_available: bool = torch.cuda.is_available()
_DEVICE: str = os.getenv("WHISPER_DEVICE", "cuda" if _cuda_available else "cpu")
_COMPUTE_TYPE: str = os.getenv(
    "WHISPER_COMPUTE",
    "float16" if _DEVICE == "cuda" else "int8",
)

logger.info(
    "Loading faster-whisper model '%s' on device='%s', compute_type='%s'",
    _MODEL_NAME,
    _DEVICE,
    _COMPUTE_TYPE,
)

print(f"[asr] CUDA available : {_cuda_available}")
if _cuda_available:
    print(f"[asr] GPU            : {torch.cuda.get_device_name(0)}")
    print(f"[asr] VRAM total     : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
else:
    print("[asr] GPU            : not available – running on CPU")
print(f"[asr] Device selected: {_DEVICE}")
print(f"[asr] Compute type   : {_COMPUTE_TYPE}")
print(f"[asr] Model name     : {_MODEL_NAME}")
print("[asr] Loading Whisper model weights...")

# ---------------------------------------------------------------------------
# Module-level singleton – loaded once at startup
# ---------------------------------------------------------------------------
_whisper_model: WhisperModel = WhisperModel(
    _MODEL_NAME,
    device=_DEVICE,
    compute_type=_COMPUTE_TYPE,
    # download_root can be set to a local cache dir if desired
    # download_root="/models/whisper",
)

print(f"[asr] ✓ Whisper '{_MODEL_NAME}' loaded on {_DEVICE.upper()}.")
logger.info("faster-whisper model ready.")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def transcribe_audio(path: str, language: str = "fi") -> str:
    """Transcribe an audio file with the loaded Whisper model.

    Parameters
    ----------
    path:
        Absolute or relative path to the audio file (WAV, MP3, OGG, …).
        For best results, pass a 16 kHz mono WAV file.
    language:
        BCP-47 language code.  Defaults to Finnish ("fi").

    Returns
    -------
    str
        Full transcript as a single string (segments joined with spaces).
    """
    segments, info = _whisper_model.transcribe(
        path,
        language=language,
        beam_size=5,
        # VAD filter removes silence – reduces hallucinations on short pauses.
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 500},
    )

    logger.info(
        "Detected language '%s' (prob=%.2f)",
        info.language,
        info.language_probability,
    )

    transcript = " ".join(segment.text.strip() for segment in segments).strip()
    logger.debug("Transcript: %s", transcript)
    return transcript
