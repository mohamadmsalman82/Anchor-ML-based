"""
Feature engineering utilities for Anchor telemetry.

Transforms raw session telemetry JSON into normalized feature vectors suitable
for the productivity classifier, LSTM forecaster, and anomaly detector.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Dict, Iterable, List, Tuple

import numpy as np

DOMAIN_CATEGORIES: Dict[str, str] = {
    # Coding / productivity
    "github.com": "coding",
    "gitlab.com": "coding",
    "bitbucket.org": "coding",
    "stackoverflow.com": "coding",
    "stackexchange.com": "coding",
    "notion.so": "productivity_tools",
    "linear.app": "productivity_tools",
    "asana.com": "productivity_tools",
    "jira.com": "productivity_tools",
    "docs.google.com": "productivity_tools",
    "calendar.google.com": "productivity_tools",
    "slack.com": "productivity_tools",
    # Social / entertainment / news
    "twitter.com": "social_media",
    "x.com": "social_media",
    "facebook.com": "social_media",
    "instagram.com": "social_media",
    "tiktok.com": "social_media",
    "youtube.com": "entertainment",
    "netflix.com": "entertainment",
    "hulu.com": "entertainment",
    "nytimes.com": "news",
    "cnn.com": "news",
    "bbc.com": "news",
    "medium.com": "learning",
    "coursera.org": "learning",
    "edx.org": "learning",
}

ALL_CATEGORIES = [
    "coding",
    "social_media",
    "news",
    "learning",
    "entertainment",
    "productivity_tools",
    "other",
]

LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _normalize(value: float, min_val: float, max_val: float) -> float:
    if max_val == min_val:
        return 0.0
    return float(np.clip((value - min_val) / (max_val - min_val), 0.0, 1.0))


def _encode_category(domain: str) -> Tuple[int, float]:
    category = DOMAIN_CATEGORIES.get(domain, "other")
    idx = ALL_CATEGORIES.index(category)
    return idx, idx / (len(ALL_CATEGORIES) - 1)


def _extract_temporal_features(first_ts: float) -> Tuple[int, int, bool]:
    dt = datetime.fromtimestamp(first_ts)
    return dt.hour, dt.weekday(), dt.weekday() >= 5


def extract_features(session_json: Dict) -> Dict[str, float]:
    """
    Extract normalized feature dict from a single telemetry session.

    Args:
        session_json: Telemetry session payload from the Chrome extension.

    Returns:
        Dictionary with normalized features ready for model input.
    """
    segments: List[Dict] = session_json.get("segments", [])
    if not segments:
        LOGGER.warning("Empty segments for session %s", session_json.get("sessionId"))
        return {
            "category_index_norm": 0.0,
            "hour_of_day_norm": 0.0,
            "day_of_week_norm": 0.0,
            "session_duration_norm": 0.0,
            "tab_switch_rate_norm": 0.0,
            "idle_rate_norm": 0.0,
            "domain_diversity_norm": 0.0,
            "previous_7day_avg_productivity": 0.5,
        }

    total_duration = sum(seg.get("duration_seconds", 0) for seg in segments)
    total_duration = max(total_duration, 1)  # avoid divide-by-zero

    domains = [seg.get("domain", "") for seg in segments]
    unique_domains = len(set(domains))
    tab_switches = sum(1 for i in range(1, len(domains)) if domains[i] != domains[i - 1])

    idle_duration = sum(seg.get("duration_seconds", 0) for seg in segments if seg.get("isIdle", False))

    first_ts = segments[0].get("timestamp", 0)
    hour_of_day, day_of_week, _ = _extract_temporal_features(first_ts)

    category_idx, category_norm = _encode_category(domains[0] if domains else "")

    session_duration_minutes = total_duration / 60.0
    tab_switch_rate = tab_switches / max(session_duration_minutes, 1e-3)
    idle_rate = idle_duration / total_duration
    avg_segment_duration = (total_duration / len(segments)) if segments else 0.0
    time_of_day_variance = float(np.var([_extract_temporal_features(seg.get("timestamp", 0))[0] for seg in segments]))

    previous_7day_avg_productivity = float(
        session_json.get("previous7DayAvgProductivity")
        or session_json.get("previous_7day_avg_productivity")
        or 0.5
    )

    features = {
        "category_index_norm": category_norm,
        "hour_of_day_norm": _normalize(hour_of_day, 0, 23),
        "day_of_week_norm": _normalize(day_of_week, 0, 6),
        "session_duration_norm": _normalize(session_duration_minutes, 5, 180),
        "tab_switch_rate_norm": _normalize(tab_switch_rate, 0.1, 5.0),
        "idle_rate_norm": _normalize(idle_rate, 0.0, 0.8),
        "domain_diversity_norm": _normalize(unique_domains, 1, 20),
        "previous_7day_avg_productivity": float(np.clip(previous_7day_avg_productivity, 0.0, 1.0)),
        # Auxiliary metrics reused by anomaly detector
        "avg_segment_duration_norm": _normalize(avg_segment_duration, 1.0, 60.0),
        "time_of_day_variance_norm": _normalize(time_of_day_variance, 0.5, 12.0),
    }
    return features


def batch_extract(sessions_list: Iterable[Dict]) -> np.ndarray:
    """
    Batch-process a list of session JSON objects into a feature matrix.

    Args:
        sessions_list: Iterable of session telemetry dicts.

    Returns:
        Numpy array of shape [N, 8] containing the core classifier features.
    """
    features = [extract_features(session) for session in sessions_list]
    matrix = np.stack(
        [
            [
                row["category_index_norm"],
                row["hour_of_day_norm"],
                row["day_of_week_norm"],
                row["session_duration_norm"],
                row["tab_switch_rate_norm"],
                row["idle_rate_norm"],
                row["domain_diversity_norm"],
                row["previous_7day_avg_productivity"],
            ]
            for row in features
        ],
        axis=0,
    )
    return matrix.astype(np.float32)

