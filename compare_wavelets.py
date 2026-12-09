"""
compare_wavelets.py — 比較不同母小波的準確率（對應論文 Table 5）

用法：
  python compare_wavelets.py --data series_flash.npz                         # 全部 21 種
  python compare_wavelets.py --data series_flash.npz --only C-Morlet Morlet Gauss8 --repeats 3
輸出：wavelets.csv 與 wavelets.png
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import WAVELETS
from train import build, metrics, train_once


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="series.npz")
    ap.add_argument("--only", nargs="*", help="只跑這些母小波（論文名稱）")
    ap.add_argument("--norm", default="paper", choices=["paper", "zscore", "center"])
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--repeats", type=int, default=1, help="論文為 100 次")
    ap.add_argument("--out", default="wavelets")
    a = ap.parse_args()

    d = dict(np.load(a.data))
    names = a.only or list(WAVELETS)
    rows = []
    for name in names:
        (Xtr, ytr, _, _), (Xte, yte, _, _) = build(d, name, a.norm, a.step, 64, False)
        accs = []
        for r in range(a.repeats):
            _, pred = train_once(Xtr, ytr, Xte, 2, a.epochs, a.lr, 64, seed=r, w=64)
            accs.append(metrics(yte, pred)["ACC"])
        rows.append((name, float(np.mean(accs)), float(np.std(accs))))
        print(f"{name:11s} ACC = {rows[-1][1]:.2f} ± {rows[-1][2]:.2f}  ({a.repeats} 次)")

    with open(a.out + ".csv", "w", newline="") as f:
        csv.writer(f).writerows([("wavelet", "acc_mean", "acc_std"), *rows])
    rows.sort(key=lambda r: r[1])
    plt.figure(figsize=(8, 0.35 * len(rows) + 1))
    plt.barh([r[0] for r in rows], [r[1] for r in rows], xerr=[r[2] for r in rows], color="#2e75b6")
    plt.xlabel("Accuracy (%)")
    plt.xlim(min(50, min(r[1] for r in rows) - 5), 100)
    plt.tight_layout()
    plt.savefig(a.out + ".png", dpi=130)
    print(f"已存 {a.out}.csv、{a.out}.png")


if __name__ == "__main__":
    main()
