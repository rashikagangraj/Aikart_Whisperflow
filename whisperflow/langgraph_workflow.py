"""
LangGraph Unified Audio Intelligence & Meeting Workflow Engine.
Integrates AssemblyAI (transcription, summarization, sentiment analysis, chapters, entities, topics)
orchestrated as a state machine graph with automated fallback to local Whisper + NLP.
"""

import os
import logging
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, END

LOG = logging.getLogger(__name__)

# Try importing AssemblyAI
try:
    import assemblyai as aai
    ASSEMBLYAI_AVAILABLE = True
except ImportError:
    ASSEMBLYAI_AVAILABLE = False


class MeetingGraphState(TypedDict):
    audio_path: Optional[str]
    audio_bytes: Optional[bytes]
    transcript_text: str
    summary: str
    key_decisions: List[str]
    action_items: List[Dict[str, Any]]
    blockers: List[str]
    blockers_and_risks: List[str]
    timeline: Dict[str, Any]
    sentiment: str
    sentiment_analysis: List[Dict[str, Any]]
    chapters: List[Dict[str, Any]]
    entities: List[Dict[str, Any]]
    topics: List[str]
    projects: List[str]
    events: List[Dict[str, Any]]
    meetings: List[Dict[str, Any]]
    deadlines: List[Dict[str, Any]]
    reminders: List[Dict[str, Any]]
    calendar_events: List[Dict[str, Any]]
    next_steps: List[str]
    engine_used: str
    errors: List[str]


def transcribe_and_extract_node(state: MeetingGraphState) -> MeetingGraphState:
    """
    Node 1: Transcribe + Extract via AssemblyAI unified API call.
    If ASSEMBLYAI_API_KEY is not set or audio is not provided, routes to local NLP.
    """
    api_key = os.environ.get("ASSEMBLYAI_API_KEY")
    audio_path = state.get("audio_path")
    audio_bytes = state.get("audio_bytes")
    
    if ASSEMBLYAI_AVAILABLE and api_key and (audio_path or audio_bytes):
        try:
            aai.settings.api_key = api_key
            config = aai.TranscriptionConfig(
                sentiment_analysis=True,
                auto_chapters=True,
                entity_detection=True,
                summarization=True,
                summary_model=aai.SummarizationModel.informative,
                summary_type=aai.SummarizationType.bullets,
                iab_categories=True
            )

            # Transcribe from file path or bytes buffer
            target_source = audio_path
            temp_path = None
            if not target_source and audio_bytes:
                temp_path = f"temp_assembly_{os.getpid()}.wav"
                with open(temp_path, "wb") as f:
                    f.write(audio_bytes)
                target_source = temp_path

            transcriber = aai.Transcriber()
            transcript = transcriber.transcribe(target_source, config)

            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except Exception:
                    pass

            if transcript.error:
                raise RuntimeError(transcript.error)

            # Extract unified fields
            state["transcript_text"] = transcript.text or ""
            state["summary"] = transcript.summary or ""
            state["engine_used"] = "assemblyai"

            # Parse chapters
            chapters = []
            if transcript.chapters:
                for ch in transcript.chapters:
                    chapters.append({
                        "gist": ch.gist,
                        "headline": ch.headline,
                        "summary": ch.summary,
                        "start": ch.start,
                        "end": ch.end
                    })
            state["chapters"] = chapters

            # Parse sentiments
            sentiments = []
            if transcript.sentiment_analysis:
                for s in transcript.sentiment_analysis:
                    sentiments.append({
                        "text": s.text,
                        "sentiment": s.sentiment.value if hasattr(s.sentiment, 'value') else str(s.sentiment),
                        "confidence": getattr(s, "confidence", 1.0)
                    })
            state["sentiment_analysis"] = sentiments
            state["sentiment"] = "Positive" if any(s.get("sentiment") == "POSITIVE" for s in sentiments[:3]) else "Focused and goal-oriented"

            # Parse entities
            entities = []
            if transcript.entities:
                for e in transcript.entities:
                    entities.append({
                        "text": e.text,
                        "entity_type": e.entity_type.value if hasattr(e.entity_type, 'value') else str(e.entity_type)
                    })
            state["entities"] = entities

            # Parse topics / IAB categories
            topics = []
            if transcript.iab_categories:
                for cat in transcript.iab_categories:
                    topics.append(cat.label)
            state["topics"] = topics

            return state

        except Exception as e:
            LOG.warning(f"AssemblyAI transcription error: {e}. Falling back to local NLP.")
            state["errors"].append(f"AssemblyAI: {e}")

    # Fallback to local meeting_nlp extraction
    from whisperflow.meeting_nlp import analyze_meeting_transcript
    local_data = analyze_meeting_transcript(state.get("transcript_text", ""))
    state["summary"] = local_data.get("summary", "")
    state["key_decisions"] = local_data.get("key_decisions", [])
    state["action_items"] = local_data.get("action_items", [])
    state["blockers"] = local_data.get("blockers", [])
    state["blockers_and_risks"] = local_data.get("blockers_and_risks", [])
    state["timeline"] = local_data.get("timeline", {})
    state["sentiment"] = local_data.get("sentiment", "Neutral")
    state["next_steps"] = local_data.get("next_steps", [])
    state["projects"] = local_data.get("projects", [])
    state["events"] = local_data.get("events", [])
    state["meetings"] = local_data.get("meetings", [])
    state["deadlines"] = local_data.get("deadlines", [])
    state["reminders"] = local_data.get("reminders", [])
    state["calendar_events"] = local_data.get("calendar_events", [])
    state["engine_used"] = "local_whisper_nlp"

    return state


def action_item_enricher_node(state: MeetingGraphState) -> MeetingGraphState:
    """
    Node 2: Enrich action items and tasks using entity detection and chapters.
    """
    if state.get("engine_used") == "assemblyai" and not state.get("action_items"):
        from whisperflow.meeting_nlp import analyze_meeting_transcript
        nlp_extra = analyze_meeting_transcript(state.get("transcript_text", ""))
        state["action_items"] = nlp_extra.get("action_items", [])
        state["key_decisions"] = nlp_extra.get("key_decisions", [])
        state["timeline"] = nlp_extra.get("timeline", {})
        state["calendar_events"] = nlp_extra.get("calendar_events", [])
        state["reminders"] = nlp_extra.get("reminders", [])
        state["deadlines"] = nlp_extra.get("deadlines", [])
        state["next_steps"] = nlp_extra.get("next_steps", [])

    return state


def build_meeting_intelligence_graph():
    """Build and compile the LangGraph workflow state machine."""
    workflow = StateGraph(MeetingGraphState)

    workflow.add_node("transcribe_and_extract", transcribe_and_extract_node)
    workflow.add_node("enrich_action_items", action_item_enricher_node)

    workflow.set_entry_point("transcribe_and_extract")
    workflow.add_edge("transcribe_and_extract", "enrich_action_items")
    workflow.add_edge("enrich_action_items", END)

    return workflow.compile()


# Compiled LangGraph Workflow singleton
meeting_graph = build_meeting_intelligence_graph()


def run_meeting_intelligence_workflow(
    transcript_text: str = "",
    audio_path: Optional[str] = None,
    audio_bytes: Optional[bytes] = None
) -> Dict[str, Any]:
    """Execute the compiled LangGraph workflow with input audio or transcript."""
    initial_state: MeetingGraphState = {
        "audio_path": audio_path,
        "audio_bytes": audio_bytes,
        "transcript_text": transcript_text,
        "summary": "",
        "key_decisions": [],
        "action_items": [],
        "blockers": [],
        "blockers_and_risks": [],
        "timeline": {},
        "sentiment": "Neutral",
        "sentiment_analysis": [],
        "chapters": [],
        "entities": [],
        "topics": [],
        "projects": [],
        "events": [],
        "meetings": [],
        "deadlines": [],
        "reminders": [],
        "calendar_events": [],
        "next_steps": [],
        "engine_used": "unknown",
        "errors": []
    }

    result = meeting_graph.invoke(initial_state)
    return result
