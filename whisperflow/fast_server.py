""" fast api declaration """

import os
import time
import asyncio
import logging
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI,
    WebSocket,
    Form,
    File,
    UploadFile,
    Header,
    Depends,
    HTTPException,
)
from fastapi.responses import FileResponse
from starlette.websockets import WebSocketDisconnect
import anyio

from whisperflow import __version__, config
import whisperflow.streaming as st
import whisperflow.transcriber as ts
import whisperflow.meeting_nlp as meeting_nlp
import whisperflow.google_calendar as google_calendar
from pydantic import BaseModel

LOG = logging.getLogger(__name__)
INSIGHT_TIMEOUT = 10.0  # seconds timeout guard for Gemini / NLP extraction
SILENCE_TRIGGER_SECONDS = 3.0  # trigger insights after 3s of silence

# Track live transcripts across sessions for stop/silence triggers
sessions = {}
session_transcripts = {}


class MeetingAnalysisRequest(BaseModel):
    text: str
    meeting_title: Optional[str] = "aiKart Meeting"


class StopMeetingRequest(BaseModel):
    session_id: Optional[str] = None
    transcript: Optional[str] = None


class CalendarSyncRequest(BaseModel):
    calendar_events: List[dict]
    timezone: Optional[str] = "Asia/Kolkata"


import whisperflow.langgraph_workflow as lg_workflow

async def extract_insights(transcript: str, audio_bytes: Optional[bytes] = None) -> dict:
    """Extract meeting intelligence insights via LangGraph workflow state machine"""
    if not transcript or not transcript.strip():
        return {}
    LOG.info("extract_insights() CALLED with %d chars via LangGraph", len(transcript))
    return await anyio.to_thread.run_sync(
        lg_workflow.run_meeting_intelligence_workflow,
        transcript,
        None,
        audio_bytes
    )


async def call_insights_safe(ws: WebSocket, transcript: str):
    """Safely call meeting intelligence with a strict 10s timeout guard and structured response"""
    if not transcript or not transcript.strip():
        return
    try:
        insights = await asyncio.wait_for(
            extract_insights(transcript),
            timeout=INSIGHT_TIMEOUT
        )
        if ws.client_state.name != "DISCONNECTED":
            await ws.send_json({
                "type": "insights_ready",
                "data": insights
            })
    except asyncio.TimeoutError:
        LOG.warning("Insight extraction timed out (>%ss)", INSIGHT_TIMEOUT)
        if ws.client_state.name != "DISCONNECTED":
            await ws.send_json({
                "type": "insights_error",
                "error": "Gemini took too long — retry"
            })
    except Exception as e:
        LOG.exception("Insight extraction failed")
        if ws.client_state.name != "DISCONNECTED":
            await ws.send_json({
                "type": "insights_error",
                "error": str(e)
            })


async def stop_all_sessions():
    """stop and drop every active session (used on shutdown)"""
    for session in list(sessions.values()):
        await session.stop()
    sessions.clear()
    session_transcripts.clear()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """preload the default model on startup and drain sessions on shutdown"""
    ts.get_model()
    yield
    await stop_all_sessions()


app = FastAPI(lifespan=lifespan)


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    """reject the request when an API key is configured but not matched"""
    if config.API_KEY and x_api_key != config.API_KEY:
        raise HTTPException(status_code=401, detail="invalid or missing api key")


from fastapi.staticfiles import StaticFiles

static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

extension_dir = os.path.join(os.path.dirname(__file__), "..", "extension")
if os.path.isdir(extension_dir):
    app.mount("/extension", StaticFiles(directory=extension_dir), name="extension")


@app.get("/")
def index():
    """interactive frontend interface"""
    static_file = os.path.join(os.path.dirname(__file__), "static", "index.html")
    return FileResponse(static_file)


@app.post("/analyze/meeting", response_model=dict)
def analyze_meeting(req: MeetingAnalysisRequest):
    """extract action items, projects, events, deadlines and reminders from transcript"""
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Transcript cannot be empty")
    LOG.info("extract_insights() CALLED with %d chars", len(req.text))
    return meeting_nlp.analyze_meeting_transcript(req.text)


@app.post("/stop-meeting", response_model=dict)
async def stop_meeting_endpoint(req: StopMeetingRequest):
    """
    Trigger 2: Stop button clicked -> POST /stop-meeting -> fire extract_insights()
    """
    transcript = req.transcript or ""
    if not transcript and req.session_id:
        transcript = session_transcripts.get(req.session_id, "")
    
    # Fallback to latest active session transcript if none provided
    if not transcript and session_transcripts:
        transcript = list(session_transcripts.values())[-1]

    if not transcript.strip():
        return {
            "status": "error",
            "message": "No transcript available to extract insights"
        }

    try:
        insights = await asyncio.wait_for(
            extract_insights(transcript),
            timeout=INSIGHT_TIMEOUT
        )
        return {
            "status": "success",
            "type": "insights_ready",
            "data": insights
        }
    except asyncio.TimeoutError:
        return {
            "status": "error",
            "type": "insights_error",
            "error": "Gemini took too long — retry"
        }
    except Exception as e:
        return {
            "status": "error",
            "type": "insights_error",
            "error": str(e)
        }


@app.post("/calendar/sync", response_model=dict)
def sync_google_calendar(req: CalendarSyncRequest):
    """push extracted meeting calendar events to Google Calendar"""
    return google_calendar.push_to_calendar(req.calendar_events, timezone=req.timezone)


@app.get("/tests/resources/{file_name}")
def test_resource(file_name: str):
    """serve test audio resources for browser demo"""
    res_path = os.path.normpath(
        os.path.join(os.path.dirname(__file__), "..", "tests", "resources", file_name)
    )
    if os.path.isfile(res_path):
        return FileResponse(res_path)
    raise HTTPException(status_code=404, detail="resource not found")


@app.get("/models", response_model=dict)
def models_list():
    """list all available and loaded models"""
    return {
        "available_models": ts.list_available_models(),
        "loaded_models": list(ts.models.keys()),
        "default_model": config.DEFAULT_MODEL,
    }


@app.get("/config", response_model=dict)
def get_runtime_config():
    """retrieve fine-tuning and server runtime configuration"""
    return {
        "default_model": config.DEFAULT_MODEL,
        "language": config.DEFAULT_LANGUAGE,
        "temperature": config.DEFAULT_TEMPERATURE,
        "logprob_threshold": config.DEFAULT_LOGPROB_THRESHOLD,
        "initial_prompt": config.DEFAULT_INITIAL_PROMPT,
        "max_cycles": config.DEFAULT_MAX_CYCLES,
        "silence_threshold": config.SILENCE_THRESHOLD,
        "sample_rate": config.SAMPLE_RATE,
        "chunk_size": config.CHUNK_SIZE,
    }


@app.get("/health", response_model=str)
def health():
    """liveness probe"""
    return f"Whisper Flow V{__version__}"


@app.get("/ready", response_model=dict)
def ready():
    """readiness probe reporting model and session state"""
    return {
        "status": "ok",
        "version": __version__,
        "model_loaded": bool(ts.models),
        "active_sessions": len(sessions),
    }


@app.post("/transcribe_pcm_chunk", response_model=dict)
def transcribe_pcm_chunk(
    model_name: str = Form(...),
    files: List[UploadFile] = File(...),
    language: Optional[str] = Form(None),
    temperature: Optional[float] = Form(None),
    log_prob: Optional[float] = Form(None),
    initial_prompt: Optional[str] = Form(None),
    _: None = Depends(require_api_key),
):
    """transcribe a single uploaded pcm chunk with fine-tuned parameters"""
    content = files[0].file.read()
    if len(content) > config.MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="payload too large")
    try:
        model = ts.get_model(model_name)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return ts.transcribe_pcm_chunks(
        model,
        [content],
        lang=language,
        temperature=temperature,
        log_prob=log_prob,
        initial_prompt=initial_prompt,
    )


@app.websocket("/ws/meeting")
async def meeting_websocket(ws: WebSocket):
    """
    Dedicated meeting transcription and auto-insight WebSocket.
    Auto-triggers extract_insights():
    1. On WebSocket disconnect
    2. On 3 seconds of audio silence
    3. On stop command
    """
    await ws.accept()
    meeting_transcript = ""
    session_id = f"meeting-{id(ws)}"
    session_transcripts[session_id] = ""

    default_model = ts.get_model(config.DEFAULT_MODEL)
    last_audio_time = time.time()
    last_insight_len = 0

    async def silence_monitor():
        nonlocal last_audio_time, last_insight_len, meeting_transcript
        while True:
            await asyncio.sleep(1.0)
            if ws.client_state.name == "DISCONNECTED":
                break
            # Check for 3 seconds of silence with new transcript text
            if time.time() - last_audio_time >= SILENCE_TRIGGER_SECONDS:
                clean_text = meeting_transcript.strip()
                if clean_text and len(clean_text) > last_insight_len + 15:
                    last_insight_len = len(clean_text)
                    LOG.info("Auto-trigger: 3s silence detected with %d chars transcript", len(clean_text))
                    await call_insights_safe(ws, clean_text)

    monitor_task = asyncio.create_task(silence_monitor())

    try:
        while True:
            chunk = await ws.receive_bytes()
            if not chunk:
                continue

            last_audio_time = time.time()

            # Transcribe chunk asynchronously
            res = await ts.transcribe_pcm_chunks_async(
                default_model,
                [chunk],
                lang=config.DEFAULT_LANGUAGE,
                temperature=config.DEFAULT_TEMPERATURE
            )
            text = (res.get("text") or "").strip()
            if text:
                meeting_transcript += " " + text
                session_transcripts[session_id] = meeting_transcript
                await ws.send_json({
                    "type": "transcript_chunk",
                    "text": text
                })

    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception as e:
        LOG.warning("Meeting WebSocket stream ended: %s", e)
    finally:
        monitor_task.cancel()
        session_transcripts.pop(session_id, None)
        # Trigger 1: WebSocket disconnects -> auto-fire extract_insights
        await call_insights_safe(ws, meeting_transcript)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """websocket streaming transcription endpoint supporting dynamic tuning and auto-insights"""
    if config.API_KEY and websocket.headers.get("x-api-key") != config.API_KEY:
        await websocket.close(code=1008)
        return
    if len(sessions) >= config.MAX_SESSIONS:
        await websocket.close(code=1013)
        return

    qp = websocket.query_params
    model_name = qp.get("model") or config.DEFAULT_MODEL
    try:
        model = ts.get_model(model_name)
    except ValueError:
        model = ts.get_model()

    lang = qp.get("language") or config.DEFAULT_LANGUAGE
    initial_prompt = qp.get("initial_prompt") or config.DEFAULT_INITIAL_PROMPT
    try:
        temperature = (
            float(qp.get("temperature"))
            if "temperature" in qp
            else config.DEFAULT_TEMPERATURE
        )
    except (ValueError, TypeError):
        temperature = config.DEFAULT_TEMPERATURE

    try:
        log_prob = (
            float(qp.get("log_prob"))
            if "log_prob" in qp
            else config.DEFAULT_LOGPROB_THRESHOLD
        )
    except (ValueError, TypeError):
        log_prob = config.DEFAULT_LOGPROB_THRESHOLD

    try:
        max_cycles = (
            int(qp.get("max_cycles"))
            if "max_cycles" in qp
            else config.DEFAULT_MAX_CYCLES
        )
    except (ValueError, TypeError):
        max_cycles = config.DEFAULT_MAX_CYCLES

    session = None
    accumulated_finals = []
    session_id = None
    last_audio_time = time.time()
    last_silence_insight_len = 0

    async def transcribe_async(chunks: list):
        return await ts.transcribe_pcm_chunks_async(
            model,
            chunks,
            lang=lang,
            temperature=temperature,
            log_prob=log_prob,
            initial_prompt=initial_prompt,
        )

    async def send_back_async(data: dict):
        if not data.get("is_partial"):
            text = (data.get("data") or {}).get("text", "").strip()
            if text:
                accumulated_finals.append(text)
                if session_id:
                    session_transcripts[session_id] = " ".join(accumulated_finals)
        await websocket.send_json(data)

    async def silence_checker():
        nonlocal last_audio_time, last_silence_insight_len, accumulated_finals
        while True:
            await asyncio.sleep(1.0)
            if websocket.client_state.name == "DISCONNECTED":
                break
            # Trigger 3: 3 seconds of silence with new text
            if time.time() - last_audio_time >= SILENCE_TRIGGER_SECONDS:
                full_t = " ".join(accumulated_finals).strip()
                if full_t and len(full_t) > last_silence_insight_len + 15:
                    last_silence_insight_len = len(full_t)
                    LOG.info("Auto-trigger: 3s silence detected on /ws (%d chars)", len(full_t))
                    await call_insights_safe(websocket, full_t)

    silence_task = asyncio.create_task(silence_checker())

    try:
        await websocket.accept()
        session = st.TranscribeSession(
            transcribe_async, send_back_async, max_cycles=max_cycles
        )
        session_id = session.id
        sessions[session.id] = session
        session_transcripts[session.id] = ""

        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                last_audio_time = time.time()
                session.add_chunk(message["bytes"])
            elif "text" in message and message["text"]:
                pass
    except (WebSocketDisconnect, RuntimeError):
        pass
    except Exception:  # pylint: disable=broad-exception-caught  # pragma: no cover
        LOG.exception("websocket error")
        try:
            if websocket.client_state.name != "DISCONNECTED":
                await websocket.close()
        except Exception:
            pass
    finally:
        silence_task.cancel()
        if session:
            await session.stop()
            sessions.pop(session.id, None)
        if session_id:
            session_transcripts.pop(session_id, None)
        # Trigger 1: WebSocket disconnects -> auto-fire extract_insights
        full_text = " ".join(accumulated_finals)
        await call_insights_safe(websocket, full_text)
