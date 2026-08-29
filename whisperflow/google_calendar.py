"""
Google Calendar Sync Module for aiKart WhisperFlow Studio.
Pushes extracted meeting events and reminders directly into Google Calendar.
"""

import os
import logging
import datetime
from typing import List, Dict, Any

LOG = logging.getLogger(__name__)

# Default timezone for calendar sync
DEFAULT_TIMEZONE = os.environ.get("WF_TIMEZONE", "Asia/Kolkata")
TOKEN_FILE = os.environ.get("GOOGLE_TOKEN_FILE", "token.json")


def push_to_calendar(calendar_events: List[Dict[str, Any]], token_path: str = TOKEN_FILE, timezone: str = DEFAULT_TIMEZONE) -> Dict[str, Any]:
    """
    Push a list of calendar events into the user's primary Google Calendar.
    
    Args:
        calendar_events: List of dicts matching the schema:
            [{"title": str, "start": ISO datetime, "end": ISO datetime or null, "alert_minutes_before": 15}]
        token_path: Path to authorized user token.json credentials file.
        timezone: Target timezone for event (default: Asia/Kolkata).
        
    Returns:
        Dict with status, created_events list, or error details.
    """
    if not os.path.exists(token_path):
        return {
            "status": "error",
            "message": f"Google Calendar credentials '{token_path}' not found. Please provide a valid token.json to enable direct Google Calendar sync.",
            "synced_count": 0,
            "created_events": []
        }

    try:
        from google.oauth2.credentials import Credentials
        from googleapiclient.discovery import build
    except ImportError:
        return {
            "status": "error",
            "message": "Google API client packages missing. Run: pip install google-api-python-client google-auth-oauthlib",
            "synced_count": 0,
            "created_events": []
        }

    try:
        creds = Credentials.from_authorized_user_file(token_path)
        service = build("calendar", "v3", credentials=creds)

        created_events = []
        for event in calendar_events:
            alert_mins = event.get("alert_minutes_before", 15)
            body = {
                "summary": event.get("title", "aiKart Meeting Action Item"),
                "start": {"dateTime": event["start"], "timeZone": timezone},
                "end": {"dateTime": event.get("end") or event["start"], "timeZone": timezone},
                "reminders": {
                    "useDefault": False,
                    "overrides": [
                        {"method": "popup", "minutes": alert_mins},
                        {"method": "email", "minutes": alert_mins}
                    ]
                }
            }
            res = service.events().insert(calendarId="primary", body=body).execute()
            created_events.append({
                "id": res.get("id"),
                "summary": res.get("summary"),
                "htmlLink": res.get("htmlLink")
            })

        return {
            "status": "success",
            "message": f"Successfully synchronized {len(created_events)} event(s) to Google Calendar.",
            "synced_count": len(created_events),
            "created_events": created_events
        }

    except Exception as e:
        LOG.exception("Google Calendar sync failed")
        return {
            "status": "error",
            "message": str(e),
            "synced_count": 0,
            "created_events": []
        }
