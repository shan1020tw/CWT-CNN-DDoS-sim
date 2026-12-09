"""
features.py — 統計時間序列與 CWT 特徵（對應論文 Algorithm 1、2）

  collect_series()  ：把「正常流量 + 攻擊排程」餵進流表，每秒取 USIP / NUDIP / 標籤
  cwt_image()       ：對長度 w 的 USIP、NUDIP 視窗做 CWT，疊成 w × w × 2 的「影像」
  make_windows()    ：滑動視窗（步長 step）切出訓練樣本
"""
from __future__ import annotations
import random
from typing import Iterable, List, Optional

import numpy as np
import pywt

from traffic import FlowTable, attack_packets, VICTIM, FlashCrowd

# 論文比較的母小波（PyWavelets 名稱）
WAVELETS = {
    "C-Morlet": "cmor1.5-1.0",
    "Morlet": "morl",
    "M-Hat": "mexh",
    "Shannon": "shan1.5-1.0",
    "F-B-Spline": "fbsp2-1.5-1.0",
    **{f"Gauss{p}": f"gaus{p}" for p in range(1, 9)},
    **{f"C-Gauss{p}": f"cgau{p}" for p in range(1, 9)},
}


def collect_series(normal_seconds: Iterable[List], attack_rate: Optional[np.ndarray] = None,
                   flash_rate: Optional[np.ndarray] = None, idle_timeout: float = 10.0, max_entries: int | None = None,
                   seed: int = 0, victim: int = VICTIM) -> dict:
    """回傳每秒的 usip, nudip, pack, entries, label(0/1), top_dst。

    attack_rate[t] > 0 的那一秒會疊加 attack_rate[t] 個偽造來源封包；
    flash_rate[t] 為該秒新加入的閃擊人潮使用者數（屬於正常流量）。
    """
    ft = FlowTable(idle_timeout, max_entries)
    rng = random.Random(seed)
    fc = FlashCrowd(seed + 7)
    out = {k: [] for k in ("usip", "nudip", "pack", "entries", "label", "top_dst")}
    for t, pkts in enumerate(normal_seconds):
        r = 0.0 if attack_rate is None or t >= len(attack_rate) else float(attack_rate[t])
        fr = 0.0 if flash_rate is None or t >= len(flash_rate) else float(flash_rate[t])
        extra = fc.step(fr) if (fr > 0 or fc.sessions) else []
        if r > 0:
            extra = extra + attack_packets(r, rng, victim)
        if extra:
            pkts = pkts + extra
            rng.shuffle(pkts)
        n = len(pkts)
        for i, (s, d) in enumerate(pkts):
            ft.add(t + i / max(n, 1), s, d)
        snap = ft.snapshot(t + 1.0)
        for k in ("usip", "nudip", "pack", "entries", "top_dst"):
            out[k].append(snap[k])
        out["label"].append(int(r > 0))
    return {k: np.asarray(v) for k, v in out.items()}


def _prep(x: np.ndarray, norm: str) -> np.ndarray:
    x = np.log1p(np.asarray(x, dtype=np.float64))
    if norm == "zscore":        # 只保留「形狀」：去掉平均值與尺度
        x = (x - x.mean()) / (x.std() + 1e-9)
    elif norm == "center":      # 去平均，保留相對起伏大小
        x = x - x.mean()
    return x


NUDIP_SCALE = 1e4   # "paper" 模式：NUDIP 約 0.001~0.01，放大到與 USIP 相近的量級


def cwt_image(x_win: np.ndarray, y_win: np.ndarray, wavelet: str = "cmor1.5-1.0",
              norm: str = "paper") -> np.ndarray:
    """論文 Algorithm 2 第 10–12 行：Sc_t = [CWT(X), CWT(Y)] ∈ R^{w×w×2}。

    尺度取 1..w，使輸出為 w×w；複數小波取絕對值（模）。回傳 shape = (2, w, w)。

    norm（論文沒有說明前處理，這裡提供幾種選擇）：
      "paper"  ：直接對原始數值做 CWT，結果取 log1p(|係數|)/15，不做逐張正規化。
                 數值大小（level）與起伏幅度都會保留在圖裡 → 最接近論文 Fig. 5 的作法。
      "zscore" ：先 log 再逐視窗標準化，最後逐張除以最大值 → 只剩「波形」資訊。
      "center" ：先 log 再去平均，逐張除以最大值。
    """
    w = len(x_win)
    scales = np.arange(1, w + 1)
    chans = []
    for s, gain in ((x_win, 1.0), (y_win, NUDIP_SCALE)):
        if norm == "paper":
            coef, _ = pywt.cwt(np.asarray(s, float) * gain, scales, wavelet)
            mag = np.log1p(np.abs(coef)) / 15.0
        else:
            coef, _ = pywt.cwt(_prep(s, norm), scales, wavelet)
            mag = np.abs(coef)
            mag /= mag.max() + 1e-9
        chans.append(mag.astype(np.float32))
    return np.stack(chans)


def make_windows(series: dict, w: int = 64, step: int = 1, wavelet: str = "cmor1.5-1.0",
                 norm: str = "paper", pure_only: bool = True, labels: np.ndarray | None = None):
    """切滑動視窗。pure_only=True 時只保留整個視窗同屬一類的樣本（論文的主要實驗假設）。

    回傳 X (N,2,w,w)、y (N,)、usip_med (N,)、ends (N,)（視窗最後一秒的索引）。
    labels 可給每秒的類別編號（多類別實驗：0=normal,1=dns,2=ntp,3=syn；-1=過渡期，不取樣）。
    """
    usip, nudip = series["usip"], series["nudip"]
    lab = series["label"] if labels is None else np.asarray(labels)
    X, y, med, ends = [], [], [], []
    for end in range(w, len(usip) + 1, step):
        lw = lab[end - w:end]
        if pure_only and (lw.min() != lw.max() or lw.min() < 0):
            continue
        X.append(cwt_image(usip[end - w:end], nudip[end - w:end], wavelet, norm))
        y.append(int(lw[-1]))
        med.append(np.median(usip[end - w:end]))
        ends.append(end - 1)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(med), np.asarray(ends)
