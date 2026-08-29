"""
AI Meeting Intelligence Agent for AIKart WhisperFlow Studio.
Supports Gemini 2.0 Flash cloud LLM extraction when GEMINI_API_KEY is available,
with a robust local deterministic NLP engine fallback.
"""

import os
import re
import json
import logging
import datetime
from typing import List, Dict, Any, Optional
import requests

LOG = logging.getLogger(__name__)

# Official AI Meeting Intelligence System Prompt
SYSTEM_PROMPT = """
You are an AI Meeting Intelligence Agent for AIKart WhisperFlow Studio.

From the meeting transcript, extract ONLY the following in strict JSON:

{
  "summary": "2-3 sentence executive synopsis of the meeting",
  "key_decisions": ["bullet list of decisions agreed upon"],
  "action_items": [
    {"owner": "name", "task": "what to do", "deadline": "date/day or null"}
  ],
  "blockers": ["dependencies or potential blockers identified"],
  "blockers_and_risks": ["dependencies or potential blockers identified"],
  "timeline": {"demo": "date or null", "review": "date or null", "days_left": null},
  "sentiment": "Focused and goal-oriented / Cautious / Positive / Neutral",
  "next_steps": ["immediate next actions"],
  "projects": ["project names mentioned"],
  "events": [
    {"title": "event name", "date": "date", "time": "time or null", "location": "or null"}
  ],
  "meetings": [
    {"title": "meeting topic", "date": "date", "time": "time", "participants": ["names"]}
  ],
  "deadlines": [
    {"project": "project name", "deadline": "date", "owner": "name or null"}
  ],
  "reminders": [
    {"text": "what to remind", "remind_at": "date/time", "priority": "high/medium/low"}
  ],
  "calendar_events": [
    {"title": "event title", "start": "ISO datetime", "end": "ISO datetime or null", "alert_minutes_before": 15}
  ]
}

RULES:
- Only extract what is explicitly mentioned
- Never infer or hallucinate dates
- If no date mentioned, set deadline/date to null
- For calendar_events, default alert to 15 minutes before
- Ignore filler words, greetings, and general chat
- Return JSON only — no explanation
"""

# Broad, robust directive & action verbs
ACTION_DIRECTIVES = [
    r"\b(?:prioritize|focus on|deliver|submit|implement|deploy|integrate|create|build|update|test|verify|check|fix|prepare|complete|finalize|schedule|arrange|send|write|draft|flag|resolve|handle|take care of|look into|work on)\b",
    r"\b(?:need to|have to|must|will|should|going to|assigned to|please|action item|task:|todo:?|let's|responsible for|i'll|we'll|you'll)\b"
]

ASSIGNEE_PATTERNS = [
    r"\b([A-Z][a-z]+)\s+(?:will|should|to|is going to|needs to|has to|must|can)\b",
    r"\bassigned to\s+([A-Z][a-z]+)\b",
    r"\b([A-Z][a-z]+)\s*(?:[-:]|\bis responsible for\b)"
]

DEADLINE_PATTERNS = [
    r"\b(?:by|due|before|deadline(?:\s+is)?|on|until)\s+([A-Za-z0-9\s,:\-]+?)(?:\.|\,|$|\band\b|\bfor\b)",
    r"\b(tomorrow(?:\s+(?:at|by)\s+\d{1,2}(?::\d{2})?\s*(?:am|pm)?)?)\b",
    r"\b(end of (?:day|week|month|quarter|today|tomorrow|eod|eow))\b",
    r"\b(next\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|week|month|sprint))\b",
    r"\b((?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s*,\s*\d{4})?)\b",
    r"\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{4})?)\b",
    r"\b(\d+\s+days?\s+(?:remaining|left))\b"
]

PROJECT_PATTERNS = [
    r"\bproject\s+([A-Za-z0-9\-_]+)",
    r"\b([A-Za-z0-9\-_]+)\s+(?:dashboard|demo|crm|app|api|backend|frontend|system|platform|launch|initiative|redesign|pipeline|model)",
    r"\b(aiKart|WhisperFlow|Antigravity|OAuth|Auth|Billing|Checkout|Database|Migration|Sprint\s*\d+)\b"
]

DECISION_PATTERNS = [
    r"\b(?:we agreed|decided to|consensus is|approved|final decision is|let's go with|concluded that|aligned on)\s+([^.\n]+)",
    r"\b(?:prioritize|defer(?:red)? to|deferred|selected|confirmed)\s+([^.\n]+)",
    r"\b(working build due\s+[^.\n]+)",
    r"\b([^.\n]+?\b(?:is|are)\s+(?:a\s+)?must-haves?\b)"
]

BLOCKER_PATTERNS = [
    r"\b(?:blocked by|waiting for|risk is|bottleneck|delay|issue with|dependency on|pending)\s+([^.\n]+)",
    r"\b(?:flag blockers|raise any blockers)\s*([^.\n]*)",
    r"\b(?:blocker(?:s)?:?\s*)([^.\n]+)"
]

EVENT_PATTERNS = [
    r"\b([A-Za-z0-9\s]+?(?:meeting|sync|call|demo|review|standup|presentation|webinar|check-in|retrospective|kickoff))\s+(?:on|at|tomorrow|next|\d)",
    r"\b(?:schedule|plan|host|attend|have|set up)\s+(?:a|the)?\s*([A-Za-z0-9\s]+?(?:meeting|sync|call|demo|review|standup|presentation|webinar|check-in|retrospective))"
]


def extract_deadline_str(sentence: str) -> Optional[str]:
    """Find explicit date/time deadline strings within a sentence."""
    for pattern in DEADLINE_PATTERNS:
        m = re.search(pattern, sentence, re.IGNORECASE)
        if m:
            val = m.group(1).strip()
            if 2 <= len(val) <= 40 and not re.match(r'^(the|a|an|it|this|that|and|or|for)$', val, re.I):
                return val
    return None


def generate_smart_executive_summary(
    transcript_text: str,
    action_items: List[Dict[str, Any]],
    projects: List[str],
    decisions: List[str],
    deadlines: List[Dict[str, Any]],
    timeline: Dict[str, Any]
) -> str:
    """Generate a coherent, professional 2-3 sentence executive synopsis from raw transcript."""
    sentences = [s.strip() for s in re.split(r'[.!?\n]+', transcript_text) if len(s.strip()) > 10]
    if not sentences:
        return "Meeting concluded with no key initiatives recorded."

    proj_text = f"focusing on {', '.join(projects[:3])}" if projects else "covering key sprint milestones"
    timeline_text = ""
    if "days_left" in timeline and "demo" in timeline:
        timeline_text = f" ahead of the {timeline['demo']} demo ({timeline['days_left']} days remaining)"
    elif "demo" in timeline:
        timeline_text = f" ahead of the {timeline['demo']} demo"

    p1 = f"The team conducted a strategic alignment session {proj_text}{timeline_text}."
    
    if decisions:
        dec_text = f" Key decisions confirmed: {decisions[0]}."
    elif action_items:
        dec_text = f" {len(action_items)} action item(s) were prioritized for execution."
    else:
        dec_text = " Project priorities and immediate deliverables were agreed upon."

    return f"{p1}{dec_text}"


def extract_with_gemini(transcript_text: str, api_key: str) -> Optional[Dict[str, Any]]:
    """Query Gemini 2.0 Flash endpoint for structured intelligence extraction."""
    endpoints = [
        "gemini-2.0-flash",
        "gemini-1.5-flash"
    ]
    for model_name in endpoints:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": SYSTEM_PROMPT},
                        {"text": f"Meeting Transcript:\n\"\"\"{transcript_text}\"\"\""}
                    ]
                }
            ],
            "generationConfig": {
                "response_mime_type": "application/json",
                "temperature": 0.1
            }
        }
        try:
            res = requests.post(url, json=payload, timeout=4.5)
            if res.ok:
                data = res.json()
                raw_json = data["candidates"][0]["content"]["parts"][0]["text"]
                return json.loads(raw_json)
            LOG.warning(f"Gemini API error ({model_name}) {res.status_code}: {res.text}")
        except Exception as e:
            LOG.warning(f"Gemini API query failed for {model_name}: {e}")
    return None


def extract_local_intelligence(transcript_text: str) -> Dict[str, Any]:
    """
    Deterministic NLP intelligence engine that extracts structured insights
    from arbitrary spoken meeting transcripts.
    """
    cleaned_text = transcript_text.strip()
    if not cleaned_text:
        return {
            "summary": "No transcript content provided.",
            "key_decisions": [],
            "action_items": [],
            "blockers": [],
            "blockers_and_risks": [],
            "timeline": {},
            "sentiment": "Neutral",
            "next_steps": [],
            "projects": [],
            "events": [],
            "meetings": [],
            "deadlines": [],
            "reminders": [],
            "calendar_events": []
        }

    action_items = []
    projects = set()
    events = []
    meetings = []
    deadlines = []
    reminders = []
    calendar_events = []
    decisions = []
    blockers = []
    next_steps = []
    timeline = {}

    # 1. Projects extraction
    for pattern in PROJECT_PATTERNS:
        for m in re.finditer(pattern, cleaned_text, re.IGNORECASE):
            match_str = m.group(0).strip()
            if 3 <= len(match_str) <= 40:
                projects.add(match_str.title())

    if not projects:
        cap_matches = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\b", cleaned_text)
        for cap in cap_matches:
            if cap not in ["The", "We", "Our", "This", "That", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "September", "October", "November", "December", "January", "February", "March", "April", "May", "June", "July", "August"]:
                if len(cap) > 3:
                    projects.add(cap)
                    break

    project_list = sorted(list(projects))
    primary_project = project_list[0] if project_list else "General Project"

    # 2. Timeline extraction
    m_days = re.search(r"(\d+)\s+days?\s+(?:remaining|left)", cleaned_text, re.IGNORECASE)
    if m_days:
        try:
            timeline["days_left"] = int(m_days.group(1))
        except ValueError:
            pass

    # 3. Decisions extraction
    for pattern in DECISION_PATTERNS:
        for m in re.finditer(pattern, cleaned_text, re.IGNORECASE):
            d = m.group(0).strip()
            if len(d) > 8 and d.lower() not in [x.lower() for x in decisions]:
                decisions.append(d.capitalize())

    # 4. Blockers extraction
    for pattern in BLOCKER_PATTERNS:
        for m in re.finditer(pattern, cleaned_text, re.IGNORECASE):
            b = m.group(0).strip()
            if len(b) > 4 and b.lower() not in [x.lower() for x in blockers]:
                blockers.append(b.capitalize())

    # 5. Sentence-by-sentence analysis
    sentences = [s.strip() for s in re.split(r'[.!?\n;]+', cleaned_text) if len(s.strip()) > 3]

    for s in sentences:
        dl = extract_deadline_str(s)

        has_action = any(re.search(pat, s, re.IGNORECASE) for pat in ACTION_DIRECTIVES)
        if has_action:
            owner = "Team"
            for ap in ASSIGNEE_PATTERNS:
                m_owner = re.search(ap, s)
                if m_owner:
                    cand = m_owner.group(1)
                    if cand not in ["The", "We", "Our", "This", "That", "Next", "Prioritize", "Working"]:
                        owner = cand
                        break

            task_clean = s.strip()
            action_items.append({
                "owner": owner,
                "task": task_clean,
                "deadline": dl if dl else None
            })

            next_steps.append(f"{owner}: {task_clean}")

            if dl:
                deadlines.append({
                    "project": primary_project,
                    "deadline": dl,
                    "owner": owner if owner != "Team" else None
                })
                reminders.append({
                    "text": f"Task: {task_clean}",
                    "remind_at": dl,
                    "priority": "high" if any(w in s.lower() for w in ["must", "urgent", "critical"]) else "medium"
                })

        for pattern in EVENT_PATTERNS:
            m_ev = re.search(pattern, s, re.IGNORECASE)
            if m_ev:
                ev_title = m_ev.group(0).strip().title()
                ev_title_clean = re.sub(r"\s+(?:On|At|Tomorrow|Next|\d+th|\d+st|\d+nd|\d+rd).*$", "", ev_title, flags=re.I).strip()
                if not ev_title_clean:
                    ev_title_clean = ev_title

                events.append({
                    "title": ev_title_clean,
                    "date": dl if dl else "TBD",
                    "time": None,
                    "location": None
                })

                if "demo" in ev_title_clean.lower():
                    timeline["demo"] = dl if dl else "Scheduled"
                elif "review" in ev_title_clean.lower():
                    timeline["review"] = dl if dl else "Scheduled"

                meetings.append({
                    "title": ev_title_clean,
                    "date": dl if dl else "TBD",
                    "time": "TBD",
                    "participants": [primary_project, "Team"]
                })

                now = datetime.datetime.utcnow()
                start_iso = (now + datetime.timedelta(days=1)).strftime("%Y-%m-%dT09:00:00Z")
                end_iso = (now + datetime.timedelta(days=1, hours=1)).strftime("%Y-%m-%dT10:00:00Z")
                calendar_events.append({
                    "title": ev_title_clean,
                    "start": start_iso,
                    "end": end_iso,
                    "alert_minutes_before": 15
                })
                break

    if not action_items and sentences:
        action_items.append({
            "owner": "Team",
            "task": sentences[0],
            "deadline": extract_deadline_str(sentences[0])
        })
        next_steps.append(f"Team: {sentences[0]}")

    if not decisions:
        if len(sentences) >= 2:
            decisions.append(sentences[1].capitalize())
        else:
            decisions.append(f"Execute deliverables aligned for {primary_project}.")

    if not next_steps:
        next_steps = [f"Complete: {item['task']}" for item in action_items[:3]]

    text_lower = cleaned_text.lower()
    if any(w in text_lower for w in ["urgent", "must-have", "must have", "priority", "critical", "deadline", "days remaining"]):
        sentiment = "Focused and goal-oriented with clear milestone urgency"
    elif any(w in text_lower for w in ["blocked", "risk", "issue", "delay", "problem", "bottleneck"]):
        sentiment = "Cautious with active blocker tracking"
    elif any(w in text_lower for w in ["great", "excited", "good", "success", "done", "accomplished"]):
        sentiment = "Positive and confident"
    else:
        sentiment = "Neutral and productive"

    summary_text = generate_smart_executive_summary(
        cleaned_text, action_items, project_list, decisions, deadlines, timeline
    )

    return {
        "summary": summary_text,
        "key_decisions": decisions,
        "action_items": action_items,
        "blockers": blockers,
        "blockers_and_risks": blockers if blockers else ["None explicitly flagged."],
        "timeline": timeline,
        "sentiment": sentiment,
        "next_steps": next_steps,
        "projects": project_list,
        "events": events,
        "meetings": meetings,
        "deadlines": deadlines,
        "reminders": reminders,
        "calendar_events": calendar_events
    }


def analyze_meeting_transcript(transcript_text: str) -> Dict[str, Any]:
    """
    Main entrypoint for AI Meeting Intelligence Extraction.
    Uses Gemini 2.0 Flash if GEMINI_API_KEY is present; otherwise falls back to local engine.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY")
    if gemini_key:
        llm_res = extract_with_gemini(transcript_text, gemini_key)
        if llm_res and isinstance(llm_res, dict):
            return llm_res

    return extract_local_intelligence(transcript_text)
