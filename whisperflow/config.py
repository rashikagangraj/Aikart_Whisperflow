import os
from dotenv import load_dotenv

# Load local environment variables from .env
load_dotenv()


def get_int(name: str, default: int) -> int:
    """read an int env var, falling back to default on missing/invalid"""
    try:
        return int(os.environ[name])
    except (KeyError, ValueError):
        return default


def get_float(name: str, default: float) -> float:
    """read a float env var, falling back to default on missing/invalid"""
    try:
        return float(os.environ[name])
    except (KeyError, ValueError):
        return default


# audio capture/playback
SAMPLE_RATE = get_int("WF_SAMPLE_RATE", 16000)
CHUNK_SIZE = get_int("WF_CHUNK_SIZE", 1024)
SILENCE_THRESHOLD = get_int("WF_SILENCE_THRESHOLD", 300)

# model / transcription fine-tuning
DEFAULT_MODEL = os.environ.get("WF_MODEL", "tiny.en.pt")
DEFAULT_LANGUAGE = os.environ.get("WF_LANGUAGE", "en")
DEFAULT_TEMPERATURE = get_float("WF_TEMPERATURE", 0.0)
DEFAULT_LOGPROB_THRESHOLD = get_float("WF_LOGPROB_THRESHOLD", -0.5)
DEFAULT_INITIAL_PROMPT = os.environ.get("WF_INITIAL_PROMPT") or None
DEFAULT_MAX_CYCLES = get_int("WF_MAX_CYCLES", 1)
TRANSCRIBE_TIMEOUT = get_float("WF_TRANSCRIBE_TIMEOUT", 30.0)
MAX_WINDOW_CHUNKS = get_int("WF_MAX_WINDOW_CHUNKS", 1000)

# server limits / auth / keys
MAX_UPLOAD_BYTES = get_int("WF_MAX_UPLOAD_BYTES", 25 * 1024 * 1024)
MAX_SESSIONS = get_int("WF_MAX_SESSIONS", 128)
API_KEY = os.environ.get("WF_API_KEY") or None
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY") or None
