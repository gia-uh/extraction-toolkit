"""Small calibration helpers for entity and relation scores."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Pair = tuple[float, bool]


def pairs_from_rows(rows: Iterable[tuple[float, bool]]) -> list[Pair]:
    return [(float(score), bool(label)) for score, label in rows]


def brier_score(pairs: Sequence[Pair]) -> float:
    if not pairs:
        return 0.0
    return sum((score - (1.0 if label else 0.0)) ** 2 for score, label in pairs) / len(pairs)


def expected_calibration_error(pairs: Sequence[Pair], n_bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    if not pairs:
        return 0.0
    bins: list[list[Pair]] = [[] for _ in range(max(1, n_bins))]
    for score, label in pairs:
        index = min(len(bins) - 1, max(0, int(score * len(bins))))
        bins[index].append((score, label))
    total = len(pairs)
    error = 0.0
    for bucket in bins:
        if not bucket:
            continue
        confidence = sum(score for score, _ in bucket) / len(bucket)
        accuracy = sum(1 for _, label in bucket if label) / len(bucket)
        error += (len(bucket) / total) * abs(confidence - accuracy)
    return error


def threshold_sweep(
    pairs: Sequence[Pair],
    thresholds: Sequence[float] = (0.5, 0.6, 0.7, 0.8, 0.9),
) -> list[dict[str, float]]:
    """Precision/recall at each threshold (positive = true entity/relation)."""
    results: list[dict[str, float]] = []
    for threshold in thresholds:
        predicted = [(score, label) for score, label in pairs if score >= threshold]
        true_positive = sum(1 for _, label in predicted if label)
        false_positive = len(predicted) - true_positive
        positives = sum(1 for _, label in pairs if label)
        results.append(
            {
                "threshold": float(threshold),
                "predicted": float(len(predicted)),
                "precision": true_positive / len(predicted) if predicted else 0.0,
                "recall": true_positive / positives if positives else 0.0,
                "false_positive": float(false_positive),
            }
        )
    return results


__all__ = [
    "Pair",
    "brier_score",
    "expected_calibration_error",
    "pairs_from_rows",
    "threshold_sweep",
]
