"""
csv_to_series.py — 把 Ryu 收集的 stats_<dpid>.csv 加上攻擊時間標籤，轉成 train.py 可用的 series.npz

用法：
  python csv_to_series.py stats_1.csv --attack dns:400-700 --attack syn:1600-1900 --out series_s1.npz
（時間為 csv 中 time 欄位的秒數；可從 attack_log.txt 的時間戳換算）
"""
import argparse
import csv

import numpy as np

KIND = {"dns": 1, "ntp": 2, "syn": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--attack", action="append", default=[], help="類型:開始-結束（秒）")
    ap.add_argument("--idle-timeout", type=int, default=10)
    ap.add_argument("--out", default="series.npz")
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.csv)))
    t = np.array([float(r["time"]) for r in rows])
    usip = np.array([int(r["usip"]) for r in rows])
    nudip = np.array([float(r["nudip"]) for r in rows])
    pack = np.array([int(r["pack"]) for r in rows])
    cls = np.zeros(len(t), int)
    for spec in a.attack:
        kind, rng = spec.split(":")
        lo, hi = map(float, rng.split("-"))
        cls[(t >= lo) & (t < hi)] = KIND[kind]
        cls[(t >= hi) & (t < hi + a.idle_timeout)] = -1
    split = int(len(t) * 0.7)
    np.savez_compressed(a.out, usip=usip, nudip=nudip, pack=pack, entries=usip * 0,
                        top_dst=usip * 0, cls=cls, attack_rate=(cls > 0).astype(float),
                        flash=np.zeros(len(t)), split=split)
    print(f"saved {a.out}: {len(t)} 筆；各類秒數 {np.bincount(cls[cls >= 0], minlength=4).tolist()}")


if __name__ == "__main__":
    main()
