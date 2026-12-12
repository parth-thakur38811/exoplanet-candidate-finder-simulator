"""Optional PyTorch CNN for transit-shape triage and baseline ranking."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

MODEL_PATH = Path("models/vetting_cnn.pt")
PHASE_BINS = 201


class VettingCNN(nn.Module):
    """Small 1D CNN that scores phase-folded transit curves."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, padding=3),
            nn.BatchNorm1d(16),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveMaxPool1d(12),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 12, 48),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(48, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(-1)


def phase_fold_vector(time_values: np.ndarray, flux_values: np.ndarray, period: float, epoch: float, bins: int = PHASE_BINS) -> np.ndarray:
    """Fold a candidate at transit epoch and return a robustly scaled vector."""
    t = np.asarray(time_values, dtype=float)
    y = np.asarray(flux_values, dtype=float)
    valid = np.isfinite(t) & np.isfinite(y)
    t, y = t[valid], y[valid]
    if period <= 0 or len(t) < 20:
        return np.zeros(bins, dtype=np.float32)
    phase = ((t - epoch + period / 2.0) % period) / period - 0.5
    edges = np.linspace(-0.5, 0.5, bins + 1)
    values = np.full(bins, np.nan, dtype=float)
    indices = np.clip(np.digitize(phase, edges) - 1, 0, bins - 1)
    for index in np.unique(indices):
        values[index] = np.nanmedian(y[indices == index])
    known = np.isfinite(values)
    if known.sum() < 2:
        values[:] = np.nanmedian(y)
    else:
        values = np.interp(np.arange(bins), np.flatnonzero(known), values[known])
    center = np.nanmedian(values)
    scale = 1.4826 * np.nanmedian(np.abs(values - center))
    if not np.isfinite(scale) or scale < 1e-7:
        scale = max(float(np.nanstd(values)), 1e-6)
    return np.clip((values - center) / scale, -8, 8).astype(np.float32)


def load_trained_model(model_path: str | Path = MODEL_PATH):
    """Load local model weights, or return None when no trained model exists."""
    path = Path(model_path)
    if not path.exists():
        return None
    model = VettingCNN()
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except Exception:
        return None


def score_candidates(candidates: list[dict], time_values: np.ndarray, flux_values: np.ndarray, model=None) -> tuple[list[dict], str]:
    """Attach CNN training-set resemblance scores or baseline ranking scores."""
    scored = [dict(candidate) for candidate in candidates]
    if model is None:
        for candidate in scored:
            candidate["model_score"] = None
            candidate["status"] = _baseline_status(candidate["score"])
            candidate["explanation"] = _explain(candidate, baseline=True)
        return scored, "Baseline BLS ranking"

    vectors = [
        phase_fold_vector(time_values, flux_values, row["period_days"], row["epoch_bkjd"])
        for row in scored
    ]
    with torch.no_grad():
        logits = model(torch.from_numpy(np.stack(vectors)[:, None, :]))
        # This transformed model output is not calibrated as the probability
        # that any signal is a planet.
        model_scores = torch.sigmoid(logits).cpu().numpy()
    for candidate, score in zip(scored, model_scores):
        candidate["model_score"] = float(score)
        candidate["score"] = float(score * 100.0)
        candidate["status"] = _model_status(float(score))
        candidate["explanation"] = _explain(candidate, baseline=False)
    scored.sort(key=lambda row: row["score"], reverse=True)
    return scored, "Trained CNN resemblance score"


def _baseline_status(score: float) -> str:
    if score >= 70:
        return "Candidate-like · high BLS rank"
    if score < 30:
        return "False-positive-like · low BLS rank"
    return "Needs review"


def _model_status(score: float) -> str:
    if score >= 0.70:
        return "Candidate-like · resembles positive training examples"
    if score < 0.30:
        return "False-positive-like · resembles negative training examples"
    return "Needs review · ambiguous model score"


def _explain(candidate: dict, baseline: bool) -> str:
    reasons = []
    if candidate["observed_events_estimate"] >= 3:
        reasons.append("the data span covers several expected repeats")
    else:
        reasons.append("few repeats fit within the available observations")
    if candidate["snr"] >= 7:
        reasons.append("the dip stands out above the local scatter")
    elif candidate["snr"] < 3:
        reasons.append("the dip is weak relative to the local scatter")
    else:
        reasons.append("the dip has moderate signal-to-noise")
    if baseline:
        reasons.append("rank is based on relative BLS power and event coverage")
    else:
        reasons.append("the phase-folded shape resembles labeled training examples")
    return "; ".join(reasons) + "."

