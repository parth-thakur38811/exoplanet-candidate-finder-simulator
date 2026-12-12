"""Train the optional CNN from current, catalog-labeled Kepler KOIs.

Example: python -m exoplanet_finder.train_model --max-hosts 60 --epochs 12
The host-level split prevents KOIs from the same star leaking across splits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .data import DataUnavailableError, fetch_kepler_light_curve, fetch_koi_catalog, save_label_snapshot
from .model import MODEL_PATH, VettingCNN, phase_fold_vector
from .preprocessing import preprocess_light_curve


def build_examples(catalog: pd.DataFrame, max_hosts: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    eligible = catalog[catalog["koi_disposition"].isin(["CANDIDATE", "CONFIRMED", "FALSE POSITIVE"])].copy()
    eligible["kepid"] = pd.to_numeric(eligible["kepid"], errors="coerce")
    eligible["koi_period"] = pd.to_numeric(eligible["koi_period"], errors="coerce")
    eligible["koi_time0bk"] = pd.to_numeric(eligible["koi_time0bk"], errors="coerce")
    eligible = eligible.dropna(subset=["kepid", "koi_period", "koi_time0bk"])
    eligible = eligible[eligible["koi_period"] > 0]
    host_ids = np.array(sorted(eligible["kepid"].astype(int).unique()))
    rng = np.random.default_rng(17)
    rng.shuffle(host_ids)
    allowed = set(host_ids[: max(1, int(max_hosts))])
    eligible = eligible[eligible["kepid"].astype(int).isin(allowed)]

    vectors: list[np.ndarray] = []
    labels: list[float] = []
    groups: list[int] = []
    for kepid, rows in eligible.groupby("kepid"):
        try:
            curve, _ = fetch_kepler_light_curve(int(kepid), max_quarters=17)
            time_values, _, flux_values = preprocess_light_curve(curve)
        except (DataUnavailableError, ValueError) as exc:
            print(f"Skipping KIC {int(kepid)}: {exc}")
            continue
        for _, row in rows.iterrows():
            label = 0.0 if row["koi_disposition"] == "FALSE POSITIVE" else 1.0
            vectors.append(
                phase_fold_vector(time_values, flux_values, float(row["koi_period"]), float(row["koi_time0bk"]))
            )
            labels.append(label)
            groups.append(int(kepid))
        print(f"Loaded KIC {int(kepid)} ({len(rows)} labeled KOI(s)).")
    if not vectors:
        raise RuntimeError("No labeled examples could be built. Check MAST connectivity and the selected host count.")
    return np.stack(vectors), np.asarray(labels, dtype=np.float32), np.asarray(groups, dtype=np.int64)


def train(vectors: np.ndarray, labels: np.ndarray, groups: np.ndarray, epochs: int, output: Path) -> None:
    if len(np.unique(groups)) < 2:
        raise RuntimeError("At least two host stars are needed for a host-level train/validation split.")
    split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=23)
    train_indices, valid_indices = next(split.split(vectors, labels, groups))
    model = VettingCNN()
    positives = max(float(labels[train_indices].sum()), 1.0)
    negatives = max(float(len(train_indices) - labels[train_indices].sum()), 1.0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / positives]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    train_dataset = TensorDataset(
        torch.from_numpy(vectors[train_indices, None, :]),
        torch.from_numpy(labels[train_indices]),
    )
    loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_x = torch.from_numpy(vectors[valid_indices, None, :])
    valid_y = torch.from_numpy(labels[valid_indices])

    best_loss = float("inf")
    best_state = None
    for epoch in range(1, int(epochs) + 1):
        model.train()
        total = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch_y)
        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(valid_x), valid_y))
        print(f"Epoch {epoch:02d}/{epochs}: train loss {total / len(train_indices):.4f}, validation loss {validation_loss:.4f}")
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce model weights.")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "phase_bins": int(vectors.shape[1]),
            "training_examples": int(len(vectors)),
            "host_count": int(len(np.unique(groups))),
            "positive_examples": int(labels.sum()),
            "negative_examples": int(len(labels) - labels.sum()),
            "note": "Scores are training-set resemblance scores, not calibrated planet probabilities.",
        },
        output,
    )
    print(f"Saved weights to {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-hosts", type=int, default=40, help="Maximum host stars to download (default: 40).")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    catalog, fetched_at = fetch_koi_catalog()
    snapshot = save_label_snapshot(catalog, fetched_at)
    print(f"Saved label snapshot retrieved {fetched_at} to {snapshot.resolve()}")
    vectors, labels, groups = build_examples(catalog, args.max_hosts)
    train(vectors, labels, groups, args.epochs, args.output)


if __name__ == "__main__":
    main()

