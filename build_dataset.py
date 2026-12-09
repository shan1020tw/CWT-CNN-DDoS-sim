"""
build_dataset.py — 產生每秒的 USIP / NUDIP 時間序列（含攻擊排程），存成 series.npz

時間軸由區塊組成：  正常 → DNS 攻擊 → 正常 → NTP 攻擊 → 正常 → SYN 攻擊 → 正常 → …
每個攻擊區塊的速率參數都不同；攻擊結束後 idle_timeout 秒內流表仍殘留攻擊流項目，標成 -1（過渡期）。
前 70% 秒數作為訓練、後 30% 作為測試（時間切分，避免滑動視窗重疊造成資料洩漏）。

用法：
  python build_dataset.py --seconds 12000                       # 合成正常流量
  python build_dataset.py --pcap mawi_20250101.pcap.gz          # 用 MAWI 當正常背景流量
"""
import argparse
import numpy as np

from traffic import synthetic_normal, read_pcap_seconds, attack_rate_series, flash_rate_series
from features import collect_series

KINDS = ["dns", "ntp", "syn"]          # 類別編號 1, 2, 3；0 = normal


def make_schedule(total: int, normal_len: int, attack_len: int, idle_timeout: int, seed: int,
                  flash_every: int = 0):
    """flash_every=k：每 k 個正常區塊中放一次閃擊人潮（標成正常，flash 陣列記為 1）。"""
    rng = np.random.default_rng(seed)
    rate = np.zeros(total)
    flash = np.zeros(total)
    cls = np.zeros(total, dtype=int)
    t, k = 0, 0
    while t < total:
        n_len = int(normal_len * rng.uniform(0.7, 1.3))
        if flash_every and k % flash_every == flash_every - 1:
            f_len = min(n_len - 30, total - t - 10)
            if f_len > 60:
                flash[t + 10:t + 10 + f_len] = flash_rate_series(f_len, seed=int(rng.integers(1 << 30)))
        t += n_len
        if t >= total:
            break
        a_len = min(int(attack_len * rng.uniform(0.7, 1.3)), total - t)
        kind = KINDS[k % 3]
        rate[t:t + a_len] = attack_rate_series(kind, a_len, seed=int(rng.integers(1 << 30)))
        cls[t:t + a_len] = k % 3 + 1
        cls[t + a_len:t + a_len + idle_timeout] = -1      # 流表殘留期
        t += a_len
        k += 1
    return rate, cls, flash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pcap", help="正常流量 pcap（MAWI）；不給則用合成流量")
    ap.add_argument("--seconds", type=int, default=12000, help="時間軸總長（秒）；用 pcap 時取 pcap 長度與此值較小者")
    ap.add_argument("--normal-len", type=int, default=300)
    ap.add_argument("--attack-len", type=int, default=240)
    ap.add_argument("--idle-timeout", type=int, default=10, help="流項目 idle timeout（秒）")
    ap.add_argument("--max-entries", type=int, default=None, help="流表容量上限（預設無限）")
    ap.add_argument("--base-rate", type=float, default=600, help="合成正常流量的平均封包率")
    ap.add_argument("--flash-every", type=int, default=0,
                    help="每 k 個正常區塊插入一次閃擊人潮（0 = 不加；建議 2）")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="series.npz")
    a = ap.parse_args()

    if a.pcap:
        normal = read_pcap_seconds(a.pcap, max_seconds=a.seconds)
    else:
        normal = synthetic_normal(a.seconds, seed=a.seed, base_rate=a.base_rate)

    rate, cls, flash = make_schedule(a.seconds, a.normal_len, a.attack_len, a.idle_timeout,
                                     a.seed, a.flash_every)
    s = collect_series(normal, rate, flash, idle_timeout=a.idle_timeout,
                       max_entries=a.max_entries, seed=a.seed)
    n = len(s["usip"])
    cls = cls[:n]
    split = int(n * 0.7)
    np.savez_compressed(a.out, usip=s["usip"], nudip=s["nudip"], pack=s["pack"],
                        entries=s["entries"], top_dst=s["top_dst"].astype(np.int64),
                        cls=cls, attack_rate=rate[:n], flash=flash[:n], split=split)
    print(f"saved {a.out}: {n} 秒，訓練 0..{split - 1}，測試 {split}..{n - 1}")
    for c, name in enumerate(["normal"] + KINDS):
        m = cls == c
        print(f"  {name:6s}: {m.sum():6d} 秒   USIP 中位數 {np.median(s['usip'][m]):9.0f}"
              f"   NUDIP 中位數 {np.median(s['nudip'][m]):.5f}")
    m = flash[:n] > 0
    if m.any():
        print(f"  其中閃擊人潮 {m.sum()} 秒   USIP 中位數 {np.median(s['usip'][m]):9.0f}"
              f"   NUDIP 中位數 {np.median(s['nudip'][m]):.5f}")


if __name__ == "__main__":
    main()
