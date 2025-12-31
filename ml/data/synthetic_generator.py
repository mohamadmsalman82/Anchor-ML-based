"""
Synthetic data generator for Anchor ML models.

Generates 10,000 labeled browsing sessions with correlated features and
realistic label rules. Saves the dataset to ml/data/labeled_sessions.csv and
prints summary statistics.
"""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

# Reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)


LOGGER = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


OUTPUT_PATH = Path(__file__).resolve().parent / "labeled_sessions.csv"
N_SAMPLES = 10_000

CATEGORIES: List[str] = [
    "coding",
    "social_media",
    "news",
    "learning",
    "entertainment",
    "productivity_tools",
]


def _sample_domain_category() -> str:
    """Sample a domain category with a slight tilt toward productivity work."""
    # probabilities sum to 1.0
    probs = np.array([0.22, 0.18, 0.12, 0.16, 0.14, 0.18])
    return str(np.random.choice(CATEGORIES, p=probs))


def _bounded_normal(mean: float, std: float, min_val: float, max_val: float) -> float:
    """Sample from a normal distribution and clamp to [min_val, max_val]."""
    return float(np.clip(np.random.normal(mean, std), min_val, max_val))


def _generate_session() -> Dict[str, float | int | str]:
    """Generate a single synthetic session with correlated features."""
    category = _sample_domain_category()

    # Temporal attributes
    hour_of_day = int(np.random.choice(range(24), p=_hour_distribution(category)))
    day_of_week = int(np.random.randint(0, 7))

    # Behavior correlated with category
    base_duration = {
        "coding": (90, 30),
        "social_media": (25, 10),
        "news": (30, 12),
        "learning": (70, 25),
        "entertainment": (80, 35),
        "productivity_tools": (60, 20),
    }.get(category, (45, 20))
    session_duration_minutes = _bounded_normal(base_duration[0], base_duration[1], 5, 180)

    tab_switch_rate = _bounded_normal(
        {
            "coding": 0.9,
            "social_media": 3.2,
            "news": 2.4,
            "learning": 1.4,
            "entertainment": 2.0,
            "productivity_tools": 1.1,
        }.get(category, 1.8),
        0.5,
        0.1,
        5.0,
    )

    idle_rate = float(
        np.clip(
            np.random.normal(
                {
                    "coding": 0.1,
                    "social_media": 0.2,
                    "news": 0.15,
                    "learning": 0.18,
                    "entertainment": 0.25,
                    "productivity_tools": 0.12,
                }.get(category, 0.18),
                0.08,
            ),
            0.0,
            0.8,
        )
    )

    domain_diversity = int(
        np.clip(
            np.random.normal(
                {
                    "coding": 4,
                    "social_media": 10,
                    "news": 12,
                    "learning": 6,
                    "entertainment": 8,
                    "productivity_tools": 5,
                }.get(category, 7),
                3,
            ),
            1,
            20,
        )
    )

    previous_7day_avg_productivity = float(np.clip(np.random.beta(5, 3), 0.0, 1.0))

    # Additional behavioral statistics for anomaly detector
    session_duration_variance = float(
        _bounded_normal(session_duration_minutes * 0.1, session_duration_minutes * 0.05, 0.5, 60.0)
    )
    avg_segment_duration = float(
        _bounded_normal(session_duration_minutes / np.clip(domain_diversity, 1, None), 5, 1.0, 60.0)
    )
    time_of_day_variance = float(_bounded_normal(4.0 if hour_of_day in range(8, 18) else 2.0, 1.5, 0.5, 12.0))

    label_probability = _label_probability(
        category=category,
        idle_rate=idle_rate,
        tab_switch_rate=tab_switch_rate,
        hour_of_day=hour_of_day,
        domain_diversity=domain_diversity,
        previous_avg=previous_7day_avg_productivity,
    )
    is_productive = int(np.random.rand() < label_probability)

    return {
        "domain_category": category,
        "hour_of_day": hour_of_day,
        "day_of_week": day_of_week,
        "session_duration_minutes": session_duration_minutes,
        "tab_switch_rate": tab_switch_rate,
        "idle_rate": idle_rate,
        "domain_diversity": domain_diversity,
        "previous_7day_avg_productivity": previous_7day_avg_productivity,
        "session_duration_variance": session_duration_variance,
        "avg_segment_duration": avg_segment_duration,
        "time_of_day_variance": time_of_day_variance,
        "is_productive": is_productive,
    }


def _hour_distribution(category: str) -> np.ndarray:
    """Heuristic distribution favoring work hours for productive categories."""
    base = np.array(
        [0.03, 0.02, 0.02, 0.02, 0.02, 0.03, 0.04, 0.06, 0.07, 0.07, 0.06, 0.05,
         0.05, 0.05, 0.05, 0.05, 0.06, 0.06, 0.05, 0.03, 0.02, 0.02, 0.02, 0.02]
    )
    if category in {"coding", "productivity_tools"}:
        base[:7] *= 0.6
        base[8:18] *= 1.2
    elif category in {"entertainment", "social_media"}:
        base[18:] *= 1.3
        base[:9] *= 0.7
    base = base / base.sum()
    return base


def _label_probability(
    category: str,
    idle_rate: float,
    tab_switch_rate: float,
    hour_of_day: int,
    domain_diversity: int,
    previous_avg: float,
) -> float:
    """Compute probability of session being productive using heuristic rules."""
    prob = 0.5

    # Rule-based adjustments
    if category == "coding" and idle_rate < 0.15 and tab_switch_rate < 1.5:
        prob = 0.9
    if category == "social_media" and tab_switch_rate > 2.5:
        prob = 0.2
    if category == "learning" and 0.1 <= idle_rate <= 0.3:
        prob = 0.85
    if category == "entertainment" and 18 <= hour_of_day <= 23:
        prob = 0.3
    if category == "news" and domain_diversity > 10:
        prob = 0.25

    # Smooth adjustments using continuous features
    prob += 0.15 * (previous_avg - 0.5)
    prob -= 0.12 * idle_rate
    prob -= 0.05 * (tab_switch_rate - 1.0)

    return float(np.clip(prob, 0.01, 0.99))


def _apply_label_noise(df: pd.DataFrame, low: float = 0.1, high: float = 0.15) -> pd.DataFrame:
    """Randomly flip 10-15% of labels to simulate ambiguity."""
    noise_rate = float(np.random.uniform(low, high))
    n_noisy = int(len(df) * noise_rate)
    noisy_indices = np.random.choice(df.index, size=n_noisy, replace=False)
    df.loc[noisy_indices, "is_productive"] = 1 - df.loc[noisy_indices, "is_productive"]
    LOGGER.info("Applied label noise to %d samples (rate=%.2f%%)", n_noisy, noise_rate * 100)
    return df


def generate_dataset(n_samples: int = N_SAMPLES) -> pd.DataFrame:
    """Generate synthetic dataset."""
    sessions = [_generate_session() for _ in range(n_samples)]
    df = pd.DataFrame(sessions)
    df = _apply_label_noise(df)
    return df


def _print_statistics(df: pd.DataFrame) -> None:
    """Print helpful distribution statistics to stdout."""
    LOGGER.info("Dataset size: %d", len(df))
    LOGGER.info("Label distribution:\n%s", df["is_productive"].value_counts(normalize=True).rename("proportion"))
    LOGGER.info("Category distribution:\n%s", df["domain_category"].value_counts(normalize=True).rename("proportion"))
    LOGGER.info(
        "Feature means:\n%s",
        df[
            [
                "session_duration_minutes",
                "tab_switch_rate",
                "idle_rate",
                "domain_diversity",
                "previous_7day_avg_productivity",
            ]
        ].mean(),
    )


def main() -> None:
    """Generate and persist the synthetic dataset."""
    df = generate_dataset()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index=False)
    LOGGER.info("Saved dataset to %s", OUTPUT_PATH)
    _print_statistics(df)


if __name__ == "__main__":
    main()

