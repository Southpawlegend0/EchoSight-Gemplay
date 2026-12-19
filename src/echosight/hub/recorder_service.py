"""Compatibility re-export of canonical RecorderService."""

from echosight.services.recorder_service import (
    BucketStats,
    DatasetStats,
    RecorderService,
    ReorganizeResult,
    SessionSummary,
    format_duration,
    list_recent_sessions,
    reorganize_sessions,
    summarize_sessions,
)

__all__ = [
    "BucketStats",
    "DatasetStats",
    "RecorderService",
    "ReorganizeResult",
    "SessionSummary",
    "format_duration",
    "list_recent_sessions",
    "reorganize_sessions",
    "summarize_sessions",
]
