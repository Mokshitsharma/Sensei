"""Temporal CNN classifier for P(h-day return > cost), used for the horizons
where the validation ablation showed it beating LightGBM (scripts/ablation_deep.py).

Input: the last SEQ trading days of the numeric features for one stock,
standardised with mean/std fitted on the training rows only. Training uses
torch (CPU); inference uses the exported ONNX graph via onnxruntime, so the
API does not need torch.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.horizon.features import INDEX_FEATURES, STOCK_FEATURES

SEQ = 30
NUM = STOCK_FEATURES + INDEX_FEATURES + ["p_calm"]
EPOCHS = 6
BATCH = 256


def sequence_index(panel: pd.DataFrame) -> np.ndarray:
    """(n, SEQ) row positions: row i's window is rows i-SEQ+1..i of the same
    ticker; positions before the ticker's first row repeat that first row.
    Requires panel sorted by (ticker, date) with a RangeIndex."""
    tick = panel["ticker"].to_numpy()
    n = len(tick)
    first = np.zeros(n, dtype=np.int64)
    starts = np.r_[0, np.flatnonzero(tick[1:] != tick[:-1]) + 1]
    for s, e in zip(starts, np.r_[starts[1:], n]):
        first[s:e] = s
    offs = np.arange(-SEQ + 1, 1)
    idx = np.arange(n)[:, None] + offs[None, :]
    return np.maximum(idx, first[:, None])


def numeric_matrix(panel: pd.DataFrame) -> np.ndarray:
    return panel[NUM].to_numpy(dtype=np.float32)


@dataclass
class Scaler:
    mu: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, X: np.ndarray) -> "Scaler":
        return cls(np.nanmean(X, axis=0).astype(np.float32), (np.nanstd(X, axis=0) + 1e-6).astype(np.float32))

    def __call__(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def windows(Z: np.ndarray, seq_idx: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return Z[seq_idx[rows]]  # (len(rows), SEQ, F)


def _net(f: int):
    import torch

    class TCN(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Conv1d(f, 32, 3, padding=2, dilation=1), torch.nn.ReLU(),
                torch.nn.Conv1d(32, 32, 3, padding=4, dilation=2), torch.nn.ReLU(),
                torch.nn.Conv1d(32, 32, 3, padding=8, dilation=4), torch.nn.ReLU())
            self.out = torch.nn.Linear(32, 1)

        def forward(self, x):  # x: (B, SEQ, F) -> probability (B,)
            z = self.net(x.transpose(1, 2))
            return torch.sigmoid(self.out(z[:, :, -1]).squeeze(-1))

    return TCN()


class TCNClassifier:
    """fit with torch; predict with onnxruntime from the exported graph."""

    def __init__(self, scaler: Scaler | None = None, onnx_bytes: bytes | None = None):
        self.scaler = scaler
        self.onnx_bytes = onnx_bytes
        self._sess = None

    def fit(self, X: np.ndarray, y: np.ndarray, seed: int = 0) -> "TCNClassifier":
        import torch

        torch.manual_seed(seed)
        torch.set_num_threads(max(1, (torch.get_num_threads() or 2)))
        model = _net(X.shape[2])
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        lossf = torch.nn.BCELoss()
        Xt, yt = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
        g = torch.Generator().manual_seed(seed)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(Xt), generator=g)  # all training labels precede every prediction
            model.train()
            for b in range(0, len(Xt), BATCH):
                ix = perm[b: b + BATCH]
                opt.zero_grad()
                lossf(model(Xt[ix]).clamp(1e-6, 1 - 1e-6), yt[ix]).backward()
                opt.step()
        model.eval()
        buf = io.BytesIO()
        torch.onnx.export(model, torch.zeros(1, SEQ, X.shape[2]), buf, input_names=["x"], output_names=["p"],
                          dynamic_axes={"x": {0: "batch"}, "p": {0: "batch"}}, opset_version=17, dynamo=False)
        self.onnx_bytes = buf.getvalue()
        self._sess = None
        return self

    def _session(self):
        if self._sess is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            self._sess = ort.InferenceSession(self.onnx_bytes, opts, providers=["CPUExecutionProvider"])
        return self._sess

    def predict(self, X: np.ndarray) -> np.ndarray:
        s = self._session()
        out = [s.run(["p"], {"x": X[b: b + 4096]})[0] for b in range(0, len(X), 4096)]
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def save(self, directory: Path, horizon: int) -> None:
        (directory / f"h{horizon}_tcn.onnx").write_bytes(self.onnx_bytes)
        (directory / f"h{horizon}_tcn_scaler.json").write_text(json.dumps(
            {"mu": self.scaler.mu.tolist(), "sd": self.scaler.sd.tolist(), "features": NUM, "seq": SEQ}))

    @classmethod
    def load(cls, directory: Path, horizon: int) -> "TCNClassifier":
        s = json.loads((directory / f"h{horizon}_tcn_scaler.json").read_text())
        return cls(Scaler(np.asarray(s["mu"], np.float32), np.asarray(s["sd"], np.float32)),
                   (directory / f"h{horizon}_tcn.onnx").read_bytes())
