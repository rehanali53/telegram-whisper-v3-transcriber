# Telegram Voice Transcription Bot

Simple Python Telegram bot that transcribes voice messages using local Whisper (`faster-whisper`) and replies with the transcript.

## Features
- Receives Telegram voice messages
- Converts OGG/OPUS to WAV with `ffmpeg`
- Transcribes audio with local Whisper model
- Sends transcript back to the user

## Project Files
- `bot.py`: Telegram bot entrypoint and message handlers
- `asr.py`: Whisper model loading and transcription function
- `chain.py`: Optional structured bookkeeping parser chain (OpenAI)
- `schema.py`: Pydantic schema for transaction output
- `.env.example`: Environment variable template
- `requirements.txt`: Python dependencies

## Requirements
- Python 3.11+
- `ffmpeg` installed and available in PATH
- CUDA-compatible GPU is optional (recommended for faster transcription)

## Setup
1. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Install PyTorch for your CUDA version (example CUDA 12.4):
   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu124
   ```
4. Create `.env` from template:
   ```bash
   copy .env.example .env
   ```
5. Edit `.env` and set your real values:
   - `TELEGRAM_BOT_TOKEN`
   - Optional Whisper/OpenAI settings

## Run
```bash
python bot.py
```

## Security Notes
- Never commit `.env`, API keys, or bot tokens.
- Rotate any token that has been exposed.
- Keep `.env.example` with placeholder values only.

## License
Add your preferred license file (for example, MIT).
