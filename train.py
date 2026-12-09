"""
train.py — 切視窗 → CWT → 訓練 CNN → 計算 act_val → 評估（對應論文 5.2、5.3 節）

用法：
  python train.py --data series.npz                      # 二元分類（正常 / 攻擊），C-Morlet
  python train.py --data series.npz --multiclass         # 四類（normal / dns / ntp / syn）
  python train.py --data series.npz --wavelet Gauss8     # 換母小波
輸出：model.pt（模型權重 + act_val + 設定）與評估指標
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from features import make_windows, WAVELETS
from model import PaperCNN

NAMES = ["normal", "dns", "ntp", "syn"]


def slice_series(d, lo, hi):
    return {k: d[k][lo:hi] for k in ("usip", "nudip")}, d["cls"][lo:hi]


def build(d, wavelet, norm, step, w, multiclass):
    split = int(d["split"])
    n = len(d["usip"])
    out = []
    for lo, hi in ((0, split), (split, n)):
        s, cls = slice_series(d, lo, hi)
        lab = cls if multiclass else np.where(cls > 0, 1, cls)   # 保留 -1 過渡期
        X, y, med, ends = make_windows(s, w=w, step=step, wavelet=WAVELETS.get(wavelet, wavelet),
                                       norm=norm, labels=lab)
        # 視窗內是否含閃擊人潮
        fl = d.get("flash", np.zeros(n))[lo:hi] > 0
        cs = np.concatenate([[0], np.cumsum(fl)])
        has_flash = (cs[ends + 1] - cs[ends + 1 - w]) > 0 if len(ends) else np.zeros(0, bool)
        out.append((X, y, med, has_flash))
    return out


def metrics(y_true, y_pred):
    """論文 5.2 節：TPr、FPr、PEr、F1、ACC（攻擊 = 陽性）。"""
    t = y_true > 0
    p = y_pred > 0
    TP, TN = int((t & p).sum()), int((~t & ~p).sum())
    FP, FN = int((~t & p).sum()), int((t & ~p).sum())
    div = lambda a, b: a / b if b else 0.0
    return dict(TPr=100 * div(TP, TP + FN), FPr=100 * div(FP, FP + TN), PEr=100 * div(TP, TP + FP),
                ACC=100 * div(TP + TN, TP + TN + FP + FN), F1=div(2 * TP, 2 * TP + FP + FN),
                TP=TP, TN=TN, FP=FP, FN=FN)


def find_act_val(med, y, keep=0.995):
    """在 log10(USIP_med) 上決定啟動門檻 act_val（論文 Fig. 4）。

    門檻的任務是「不要漏掉攻擊」，真正分類交給 CNN，所以取讓訓練集 99.5% 攻擊視窗都能通過的值，
    再往下取到與其下方最近的正常視窗的中點。回傳 (act_val, 只用門檻分類的準確率)。
    """
    lm = np.log10(med + 1)
    att, nor = lm[y > 0], lm[y == 0]
    hi = np.quantile(att, 1 - keep)
    below = nor[nor < hi]
    act = float((hi + below.max()) / 2) if len(below) else float(hi - 0.05)
    return act, float(((lm > act) == (y > 0)).mean())


def train_once(Xtr, ytr, Xte, n_classes, epochs, lr, batch, seed, w):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = PaperCNN(w=w, n_classes=n_classes)
    counts = np.bincount(ytr, minlength=n_classes).astype(float)
    weight = torch.tensor(counts.sum() / (n_classes * np.maximum(counts, 1)), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        tot = 0.0
        for i in range(0, len(Xt), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        print(f"    epoch {ep + 1}/{epochs}  loss {tot / len(Xt):.4f}")
    model.eval()
    with torch.no_grad():
        pred = torch.cat([model(torch.from_numpy(Xte[i:i + 256])).argmax(1)
                          for i in range(0, len(Xte), 256)]).numpy()
    return model, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="series.npz")
    ap.add_argument("--wavelet", default="C-Morlet", help="論文名稱（C-Morlet, Gauss3…）或 PyWavelets 名稱")
    ap.add_argument("--norm", default="paper", choices=["paper", "zscore", "center"],
                    help="paper：原始數值直接 CWT（保留大小）；zscore：只看波形；center：保留相對起伏")
    ap.add_argument("--w", type=int, default=64, help="滑動視窗大小（論文 64）")
    ap.add_argument("--step", type=int, default=2, help="視窗步長（論文 1；調大可減少樣本數）")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=1, help="不同隨機種子重複次數（論文 100 次取平均）")
    ap.add_argument("--multiclass", action="store_true")
    ap.add_argument("--save", default="model.pt")
    ap.add_argument("--json", help="把結果寫成 JSON")
    a = ap.parse_args()

    d = dict(np.load(a.data))
    t0 = time.time()
    (Xtr, ytr, mtr, ftr), (Xte, yte, mte, fte) = build(d, a.wavelet, a.norm, a.step, a.w, a.multiclass)
    print(f"[{a.wavelet}] 訓練 {len(Xtr)} 筆、測試 {len(Xte)} 筆（CWT {time.time() - t0:.1f}s）"
          f"  訓練各類數量 {np.bincount(ytr).tolist()}")

    act_val, gate_acc = find_act_val(mtr, ytr)
    gate_te = ((np.log10(mte + 1) > act_val) == (yte > 0)).mean()
    print(f"act_val = {act_val:.3f}（log10 USIP_med，即 USIP_med ≈ {10 ** act_val:.0f}）；"
          f"只靠門檻的準確率：訓練 {100 * gate_acc:.2f}%、測試 {100 * gate_te:.2f}%")

    n_classes = 4 if a.multiclass else 2
    runs = []
    for r in range(a.repeats):
        print(f"  run {r + 1}/{a.repeats}")
        model, pred = train_once(Xtr, ytr, Xte, n_classes, a.epochs, a.lr, a.batch, seed=r, w=a.w)
        m = metrics(yte, pred)
        runs.append(m)
        print("    CNN 單獨      " + "  ".join(f"{k} {m[k]:.2f}" for k in ("TPr", "FPr", "PEr", "ACC", "F1")))
        # 論文 Algorithm 3：USIP_med > act_val 才跑 CNN；沒過門檻一律判正常
        gate = np.log10(mte + 1) > act_val
        m3 = metrics(yte, np.where(gate, pred, 0))
        print("    門檻 + CNN    " + "  ".join(f"{k} {m3[k]:.2f}" for k in ("TPr", "FPr", "PEr", "ACC", "F1")))
        if fte.any():
            print(f"    閃擊人潮視窗 {fte.sum()} 筆：通過門檻 {100 * gate[fte].mean():.1f}%，"
                  f"CNN 誤判為攻擊 {100 * (pred[fte] > 0).mean():.1f}%，"
                  f"只用門檻會誤判 {100 * gate[fte].mean():.1f}%")
        if a.multiclass:
            cm = np.zeros((4, 4), int)
            for t, p in zip(yte, pred):
                cm[t, p] += 1
            print("    混淆矩陣（列=實際，行=預測）", NAMES)
            for i in range(4):
                row = cm[i] / max(cm[i].sum(), 1) * 100
                print(f"    {NAMES[i]:6s}", "  ".join(f"{v:5.1f}%" for v in row))

    avg = {k: float(np.mean([m[k] for m in runs])) for k in ("TPr", "FPr", "PEr", "ACC", "F1")}
    print(f"平均（{a.repeats} 次）：" + "  ".join(f"{k} {v:.2f}" for k, v in avg.items()))

    torch.save(dict(state=model.state_dict(), act_val=act_val, wavelet=a.wavelet, norm=a.norm,
                    w=a.w, n_classes=n_classes), a.save)
    if a.json:
        json.dump(dict(wavelet=a.wavelet, act_val=act_val, **avg), open(a.json, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
