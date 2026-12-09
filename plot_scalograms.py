"""
plot_scalograms.py — 畫出各類流量的 USIP / NUDIP 時頻圖（對應論文 Fig. 5）

用法：python plot_scalograms.py --data series_flash.npz --wavelet C-Morlet --norm paper
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from features import cwt_image, WAVELETS

NAMES = ["normal", "dns", "ntp", "syn", "flash crowd"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="series.npz")
    ap.add_argument("--wavelet", default="C-Morlet")
    ap.add_argument("--norm", default="paper", choices=["paper", "zscore", "center"])
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--out", default="scalograms.png")
    a = ap.parse_args()

    d = np.load(a.data)
    usip, nudip, cls = d["usip"], d["nudip"], d["cls"]
    flash = d["flash"] if "flash" in d else np.zeros(len(usip))
    rng = np.random.default_rng(0)
    picks = []
    for c in range(5):
        ok = []
        for end in range(a.w, len(usip), 5):
            seg = cls[end - a.w:end]
            fl = flash[end - a.w:end] > 0
            if c < 4 and (seg == c).all() and not fl.any():
                ok.append(end)
            if c == 4 and (seg == 0).all() and fl.all():
                ok.append(end)
        if ok:
            picks.append((c, int(rng.choice(ok))))

    fig, ax = plt.subplots(2, len(picks), figsize=(3 * len(picks), 5.6))
    for j, (c, end) in enumerate(picks):
        img = cwt_image(usip[end - a.w:end], nudip[end - a.w:end], WAVELETS.get(a.wavelet, a.wavelet), a.norm)
        for i, lab in enumerate(["USIP", "NUDIP"]):
            ax[i, j].imshow(img[i], aspect="auto", cmap="jet")
            ax[i, j].set_title(f"{NAMES[c]} — {lab}", fontsize=9)
            ax[i, j].set_xlabel("time (s)", fontsize=8)
            ax[i, j].set_ylabel("scale", fontsize=8)
    fig.suptitle(f"CWT scalograms ({a.wavelet}, norm={a.norm})")
    fig.tight_layout()
    fig.savefig(a.out, dpi=120)
    print("已存", a.out)


if __name__ == "__main__":
    main()
