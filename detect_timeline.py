"""
detect_timeline.py — 線上偵測模擬（論文 Algorithm 3 + 4.3 節反制）

產生一段全新的時間軸：正常 → DNS 攻擊 → 正常 → 閃擊人潮 → 正常 → SYN 攻擊 → 正常 → NTP 攻擊 → 正常
每秒：更新 USIP/NUDIP → 若 USIP_med > act_val 才把 CWT 影像送進 CNN → 判定攻擊就發警報，
並從 HD 取出現次數最多的目的 IP 當受害者，加入丟棄清單（Discard List）；警報解除時移除。
輸出：偵測延遲、解除延遲、誤警次數、受害者是否找對，以及 timeline.png。

用法：python detect_timeline.py --model model.pt [--pcap mawi.pcap.gz]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from features import collect_series, cwt_image, WAVELETS
from model import PaperCNN
from traffic import (synthetic_normal, read_pcap_seconds, attack_rate_series, flash_rate_series,
                     VICTIM, ip2str)

SEGMENTS = [("normal", 400), ("dns", 300), ("normal", 300), ("flash", 300), ("normal", 300),
            ("syn", 300), ("normal", 300), ("ntp", 300), ("normal", 300)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="model.pt")
    ap.add_argument("--pcap")
    ap.add_argument("--seed", type=int, default=99)
    ap.add_argument("--idle-timeout", type=int, default=10)
    ap.add_argument("--out", default="timeline.png")
    a = ap.parse_args()

    ck = torch.load(a.model, weights_only=False)
    w, act_val, norm = ck["w"], ck["act_val"], ck["norm"]
    wavelet = WAVELETS.get(ck["wavelet"], ck["wavelet"])
    model = PaperCNN(w=w, n_classes=ck["n_classes"])
    model.load_state_dict(ck["state"])
    model.eval()

    total = sum(n for _, n in SEGMENTS)
    rate, flash = np.zeros(total), np.zeros(total)
    truth = np.zeros(total, int)
    t = 0
    for i, (kind, n) in enumerate(SEGMENTS):
        if kind in ("dns", "ntp", "syn"):
            rate[t:t + n] = attack_rate_series(kind, n, seed=a.seed + i)
            truth[t:t + n] = 1
        elif kind == "flash":
            flash[t:t + n] = flash_rate_series(n, seed=a.seed + i)
        t += n

    normal = read_pcap_seconds(a.pcap, total) if a.pcap else synthetic_normal(total, seed=a.seed)
    s = collect_series(normal, rate, flash, idle_timeout=a.idle_timeout, seed=a.seed)
    usip, nudip, top = s["usip"], s["nudip"], s["top_dst"]
    n = len(usip)

    gate = np.zeros(n, bool)
    alarm = np.zeros(n, bool)
    discard = {}                        # 受害者 IP → 加入丟棄清單的時間
    log = []
    for t in range(w - 1, n):
        med = np.median(usip[t - w + 1:t + 1])
        gate[t] = np.log10(med + 1) > act_val
        if gate[t]:
            x = cwt_image(usip[t - w + 1:t + 1], nudip[t - w + 1:t + 1], wavelet, norm)
            with torch.no_grad():
                alarm[t] = model(torch.from_numpy(x[None])).argmax(1).item() > 0
        if alarm[t] and not alarm[t - 1]:
            victim = int(top[t])                       # HD 中出現次數最多的目的 IP
            discard[victim] = t
            log.append(f"t={t:5d}s  警報！受害者 {ip2str(victim)} 加入丟棄清單（流項目動作改為 drop）")
        if not alarm[t] and alarm[t - 1]:
            for v in list(discard):
                log.append(f"t={t:5d}s  解除警報，{ip2str(v)} 移出丟棄清單，流項目恢復正常轉送")
                del discard[v]

    print("\n".join(log))
    print("\n=== 各區段結果 ===")
    t = 0
    for kind, seg in SEGMENTS:
        lo, hi = t, min(t + seg, n)
        if kind in ("dns", "ntp", "syn"):
            hit = np.where(alarm[lo:hi])[0]
            after = np.where(~alarm[hi:min(hi + 200, n)])[0]
            det = f"{hit[0]} 秒後偵測到" if len(hit) else "未偵測到"
            clr = f"結束後 {after[0]} 秒解除" if len(after) else "200 秒內未解除"
            cover = 100 * alarm[lo:hi].mean()
            print(f"{kind:6s} 攻擊 [{lo:5d},{hi:5d})：{det}；警報涵蓋 {cover:.1f}% 攻擊時間；{clr}")
        else:
            # 扣掉前一段攻擊的解除時間，只算「真的誤警」
            fa = alarm[lo + 60:hi].sum() if lo else alarm[lo:hi].sum()
            print(f"{kind:6s}      [{lo:5d},{hi:5d})：門檻觸發 {gate[lo:hi].sum():4d} 秒，誤警 {fa:4d} 秒")
        t += seg
    print(f"\n真實受害者 {ip2str(VICTIM)}；act_val = {act_val:.3f}")

    # ---- 圖 ----
    x = np.arange(n)
    fig, ax = plt.subplots(3, 1, figsize=(12, 7), sharex=True)
    ax[0].semilogy(x, usip, lw=0.8, color="#1f4e79")
    ax[0].axhline(10 ** act_val, color="#c00000", ls="--", lw=1, label="act_val")
    ax[0].set_ylabel("USIP")
    ax[0].legend(loc="upper right")
    ax[1].plot(x, nudip, lw=0.8, color="#2e75b6")
    ax[1].set_ylabel("NUDIP")
    ax[2].fill_between(x, 0, truth[:n], step="post", color="#f4b183", alpha=0.6, label="ground truth: attack")
    ax[2].fill_between(x, 0, (flash[:n] > 0) * 0.5, step="post", color="#a9d18e", alpha=0.7, label="flash crowd (normal)")
    ax[2].plot(x, gate * 0.8, color="#7f7f7f", lw=1, label="USIP_med > act_val")
    ax[2].plot(x, alarm * 1.0, color="#c00000", lw=1.5, label="CNN alarm")
    ax[2].set_yticks([])
    ax[2].set_xlabel("time (s)")
    ax[2].legend(loc="upper right", fontsize=8, ncol=2)
    t = 0
    for kind, seg in SEGMENTS:
        if kind != "normal":
            ax[0].text(t + seg / 2, ax[0].get_ylim()[1], kind, ha="center", va="top", fontsize=9)
        t += seg
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"圖已存成 {a.out}")


if __name__ == "__main__":
    main()
