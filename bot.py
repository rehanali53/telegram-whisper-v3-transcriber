"""
bot.py
------
Async Telegram bot (python-telegram-bot v20+).

Flow for a voice message:
  1.  Download OGG/OPUS file from Telegram.
  2.  Convert OGG/OPUS → WAV 16 kHz mono via ffmpeg subprocess.
  3.  Transcribe with local Whisper medium on GPU  (asr.py).
  4.  Reply to the user with the raw transcript text.

Run:
    python bot.py
"""

from __future__ import annotations

import logging
import os
import subprocess
import tempfile
from pathlib import Path

from dotenv import load_dotenv

# Load .env BEFORE importing asr so WHISPER_MODEL_NAME etc. are available.
load_dotenv()

# This import triggers Whisper model loading at startup – intentional warm-up.
print("[startup] Loading Whisper model... (this may take a moment on first run)")
from asr import transcribe_audio  # noqa: E402  (must be after load_dotenv)
print("[startup] ✓ Whisper model ready.")

from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s | %(levelname)-8s | %(name)s – %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# UI strings
# ---------------------------------------------------------------------------

_MSG_START = (
    "Hi! 👋 Send me a voice message and I'll transcribe it with Whisper. 🎙️"
)

_MSG_PROCESSING = "Transcribing... ⏳"

_MSG_ERROR = "⚠️ Something went wrong. Please try again."

_MSG_EMPTY = "😕 Couldn't make out any speech. Please try again."


# ---------------------------------------------------------------------------
# Audio conversion helper
# ---------------------------------------------------------------------------

def _convert_ogg_to_wav(src: str, dst: str) -> None:
    """Convert any audio format → WAV 16 kHz mono using ffmpeg.

    Raises
    ------
    RuntimeError
        If ffmpeg exits with a non-zero code.
    """
    cmd = [
        "ffmpeg",
        "-y",           # overwrite output without asking
        "-i", src,      # input (OGG/OPUS from Telegram)
        "-ar", "16000", # 16 kHz sample rate (Whisper requirement)
        "-ac", "1",     # mono
        "-f", "wav",
        dst,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed (code {result.returncode}):\n"
            + result.stderr.decode(errors="replace")
        )


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    print(f"[/start] user_id={update.message.from_user.id} username={update.message.from_user.username}")
    await update.message.reply_text(_MSG_START)


async def handle_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Download voice → WAV → Whisper → reply with transcript."""
    message = update.message
    logger.info(
        "Voice message from user_id=%s username=%s",
        message.from_user.id,
        message.from_user.username,
    )

    status_msg = await message.reply_text(_MSG_PROCESSING)

    with tempfile.TemporaryDirectory() as tmpdir:
        ogg_path = str(Path(tmpdir) / "voice.ogg")
        wav_path = str(Path(tmpdir) / "voice.wav")

        try:
            # 1. Download from Telegram
            print(f"[1/4] Downloading voice file from Telegram (user_id={message.from_user.id})...")
            voice_file = await context.bot.get_file(message.voice.file_id)
            await voice_file.download_to_drive(ogg_path)
            print(f"      ✓ Downloaded OGG to: {ogg_path}")

            # 2. Convert to WAV 16 kHz mono
            print("[2/4] Converting OGG/OPUS → WAV 16 kHz mono via ffmpeg...")
            _convert_ogg_to_wav(ogg_path, wav_path)
            print(f"      ✓ Converted to WAV: {wav_path}")

            # 3. Transcribe with local Whisper medium
            print("[3/4] Running Whisper medium transcription (language=fi)...")
            transcript = transcribe_audio(wav_path, language="fi")
            print(f"      ✓ Transcript received: {transcript!r}")

            await status_msg.delete()

            if not transcript.strip():
                print("      ⚠ Transcript is empty – notifying user.")
                await message.reply_text(_MSG_EMPTY)
                return

            # 4. Send transcript back to the user
            print("[4/4] Sending transcript back to the user...")
            await message.reply_text(f"📝 *Transcript:*\n{transcript}", parse_mode="Markdown")
            print("      ✓ Done.\n")

        except Exception as exc:
            print(f"      ✗ ERROR: {exc}")
            logger.exception("Error processing voice: %s", exc)
            try:
                await status_msg.delete()
            except Exception:
                pass
            await message.reply_text(_MSG_ERROR)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    token: str | None = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise EnvironmentError(
            "TELEGRAM_BOT_TOKEN not set. Add it to your .env file."
        )

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(MessageHandler(filters.VOICE, handle_voice))

    print("[startup] ✓ Bot is running and polling for messages. Press Ctrl+C to stop.")
    logger.info("Bot started (polling)…")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
