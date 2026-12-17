"""Compatibility re-export of canonical RecorderService."""

from echosight.services.recorder_service import RecorderService, SessionSummary, list_recent_sessions

__all__ = ["RecorderService", "SessionSummary", "list_recent_sessions"]
