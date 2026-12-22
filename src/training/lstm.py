"""Multi-output LSTM (PyTorch). One network predicts all 9 targets from the last 24 hours of inputs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

SEQ = 24
SEQ_COLS = ["aqi", "temp_c", "humidity", "uv_index", "wind_speed", "precip_mm", "wind_dir_sin", "wind_dir_cos",
            "pm2_5", "pm10", "is_rain", "precip_prob", "hour_sin", "hour_cos", "month_sin", "month_cos"]


def make_windows(arr: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Windows of SEQ rows ending at each position. Returns (windows, valid_mask)."""
    valid = positions >= SEQ - 1
    pos = np.where(valid, positions, SEQ - 1)
    idx = pos[:, None] + np.arange(-SEQ + 1, 1)[None, :]
    return arr[idx], valid


class LSTMBundle:
    def __init__(self, targets: list[str], hidden: int = 64, epochs: int = 40, lr: float = 1e-3, seed: int = 42):
        self.targets, self.hidden, self.epochs, self.lr, self.seed = targets, hidden, epochs, lr, seed
        self.x_mean = self.x_std = self.y_mean = self.y_std = None
        self.net = None

    # ---- helpers ----
    def _x(self, feats: pd.DataFrame) -> np.ndarray:
        x = feats[SEQ_COLS].to_numpy(float)
        return np.nan_to_num((x - self.x_mean) / self.x_std)

    def _build(self):
        import torch.nn as nn

        class Net(nn.Module):
            def __init__(s, n_in, hidden, n_out):
                super().__init__()
                s.lstm = nn.LSTM(n_in, hidden, batch_first=True)
                s.head = nn.Linear(hidden, n_out)

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(out[:, -1])

        return Net(len(SEQ_COLS), self.hidden, len(self.targets))

    # ---- train / predict ----
    def fit(self, feats: pd.DataFrame, train_origins: pd.Index) -> "LSTMBundle":
        import torch

        torch.manual_seed(self.seed)
        torch.set_num_threads(2)
        tr = feats.loc[feats.index <= train_origins.max()]
        x = tr[SEQ_COLS].to_numpy(float)
        self.x_mean, self.x_std = np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6
        ycols = [f"target_{t}" for t in self.targets]
        pos = feats.index.get_indexer(train_origins)
        arr = self._x(feats)
        w, valid = make_windows(arr, pos)
        y = feats.loc[train_origins, ycols].to_numpy(float)
        ok = valid & ~np.isnan(y).any(1)
        w, y = w[ok], y[ok]
        self.y_mean, self.y_std = y.mean(0), y.std(0) + 1e-6
        ys = (y - self.y_mean) / self.y_std
        cut = int(len(w) * 0.85)  # chronological inner validation for early stopping
        Xt, Yt = torch.tensor(w[:cut], dtype=torch.float32), torch.tensor(ys[:cut], dtype=torch.float32)
        Xv, Yv = torch.tensor(w[cut:], dtype=torch.float32), torch.tensor(ys[cut:], dtype=torch.float32)

        self.net = self._build()
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        best, best_state, patience = np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), 64):
                b = perm[i:i + 64]
                opt.zero_grad()
                loss_fn(self.net(Xt[b]), Yt[b]).backward()
                opt.step()
            self.net.eval()
            with torch.no_grad():
                v = loss_fn(self.net(Xv), Yv).item() if len(Xv) else 0.0
            if v < best - 1e-5:
                best, best_state, patience = v, {k: t.clone() for k, t in self.net.state_dict().items()}, 0
            else:
                patience += 1
                if patience >= 6:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def predict_all(self, feats: pd.DataFrame, origins: pd.Index) -> pd.DataFrame:
        import torch

        arr = self._x(feats)
        w, valid = make_windows(arr, feats.index.get_indexer(origins))
        with torch.no_grad():
            p = self.net(torch.tensor(w, dtype=torch.float32)).numpy() * self.y_std + self.y_mean
        p[~valid] = np.nan
        return pd.DataFrame(p, index=origins, columns=self.targets)

    # ---- persistence ----
    def save(self, d: Path) -> None:
        import torch

        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), d / "lstm.pt")
        (d / "lstm_meta.json").write_text(json.dumps({
            "targets": self.targets, "hidden": self.hidden, "x_mean": self.x_mean.tolist(),
            "x_std": self.x_std.tolist(), "y_mean": self.y_mean.tolist(), "y_std": self.y_std.tolist()}))

    @classmethod
    def load(cls, d: Path) -> "LSTMBundle":
        import torch

        m = json.loads((d / "lstm_meta.json").read_text())
        b = cls(m["targets"], hidden=m["hidden"])
        b.x_mean, b.x_std = np.array(m["x_mean"]), np.array(m["x_std"])
        b.y_mean, b.y_std = np.array(m["y_mean"]), np.array(m["y_std"])
        b.net = b._build()
        b.net.load_state_dict(torch.load(d / "lstm.pt", map_location="cpu"))
        b.net.eval()
        return b
