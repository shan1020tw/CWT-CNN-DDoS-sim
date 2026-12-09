"""
traffic.py — 流量來源與 OpenFlow 流表模擬（對應論文 Algorithm 1：Statistics Collection）

提供：
  * FlowTable           ：以 idle timeout 模擬 OpenFlow 交換器的流表，每秒輸出 USIP / UDIP / 封包數 / NUDIP / HD
  * read_pcap_seconds() ：從 pcap（例如 MAWI samplepoint-F）逐秒讀出 (src, dst) 封包
  * synthetic_normal()  ：沒有 pcap 時用的合成正常流量
  * attack_packets()    ：偽造來源 IP 的 DDoS 攻擊流量（DNS / NTP / SYN 三種時間樣態）
"""
from __future__ import annotations
import gzip
import random
import socket
import struct
from collections import OrderedDict, Counter
from typing import Iterator, List, Tuple

import numpy as np

Packet = Tuple[int, int]          # (src_ip, dst_ip)，以 32-bit 整數表示 IPv4


# ---------------------------------------------------------------------------
# 1. 流表模擬
# ---------------------------------------------------------------------------
class FlowTable:
    """以 (src, dst) 為 match 的流表。

    * 每個新的 (src, dst) 建立一筆流項目（相當於 controller 收到 packet-in 後下發規則）
    * 流項目若 idle_timeout 秒沒有封包就被移除
    * max_entries 可模擬流表容量上限（滿了就移除最久未使用的項目）
    每秒呼叫 snapshot() 取得論文中的統計量。
    """

    def __init__(self, idle_timeout: float = 10.0, max_entries: int | None = None):
        self.idle_timeout = idle_timeout
        self.max_entries = max_entries
        self.entries: "OrderedDict[Packet, list]" = OrderedDict()  # key -> [last_seen, pkt_count]
        self.src_ref = Counter()      # 每個 src 目前被幾筆流項目使用 → 非零個數 = USIP
        self.dst_ref = Counter()      # 每個 dst 目前被幾筆流項目使用 → 非零個數 = UDIP
        self.dst_pkts = Counter()     # 每個 dst 的封包數（參考用）
        self.total_pkts = 0           # 流表中封包總數 → NUDIP 的分母

    def _remove(self, key):
        last, cnt = self.entries.pop(key)
        s, d = key
        self.src_ref[s] -= 1
        if self.src_ref[s] == 0:
            del self.src_ref[s]
        self.dst_ref[d] -= 1
        if self.dst_ref[d] == 0:
            del self.dst_ref[d]
        self.dst_pkts[d] -= cnt
        if self.dst_pkts[d] <= 0:
            del self.dst_pkts[d]
        self.total_pkts -= cnt

    def add(self, now: float, src: int, dst: int):
        key = (src, dst)
        e = self.entries.get(key)
        if e is None:
            if self.max_entries and len(self.entries) >= self.max_entries:
                self._remove(next(iter(self.entries)))
            self.entries[key] = [now, 1]
            self.src_ref[src] += 1
            self.dst_ref[dst] += 1
        else:
            e[0] = now
            e[1] += 1
            self.entries.move_to_end(key)
        self.dst_pkts[dst] += 1
        self.total_pkts += 1

    def expire(self, now: float):
        while self.entries:
            key, (last, _) = next(iter(self.entries.items()))
            if now - last <= self.idle_timeout:
                break
            self._remove(key)

    def snapshot(self, now: float) -> dict:
        """回傳這一秒的統計量（論文 Algorithm 1 第 16–20 行）。"""
        self.expire(now)
        usip = len(self.src_ref)
        udip = len(self.dst_ref)
        pk = max(self.total_pkts, 1)
        # HD：每個目的 IP 對應幾筆流項目（Algorithm 1 對每筆流項目把 HD[DesIP] 加 1）。
        # 偽造來源讓送往受害者的流項目暴增，所以出現次數最多的目的 IP 就是受害者。
        victim = self.dst_ref.most_common(1)[0][0] if self.dst_ref else -1
        return dict(usip=usip, udip=udip, pack=self.total_pkts,
                    nudip=udip / pk, entries=len(self.entries), top_dst=victim)


# ---------------------------------------------------------------------------
# 2. 讀 pcap（MAWI）
# ---------------------------------------------------------------------------
def read_pcap_seconds(path: str, max_seconds: int | None = None) -> Iterator[List[Packet]]:
    """逐秒產生封包列表 [(src, dst), ...]。支援 .pcap / .pcap.gz / .pcapng。"""
    import dpkt
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rb") as f:
        try:
            reader = dpkt.pcap.Reader(f)
        except ValueError:
            f.seek(0)
            reader = dpkt.pcapng.Reader(f)
        linktype = reader.datalink()
        t0 = None
        cur_sec = 0
        bucket: List[Packet] = []
        for ts, buf in reader:
            if t0 is None:
                t0 = ts
            sec = int(ts - t0)
            while sec > cur_sec:
                yield bucket
                bucket = []
                cur_sec += 1
                if max_seconds and cur_sec >= max_seconds:
                    return
            try:
                if linktype == dpkt.pcap.DLT_RAW or linktype == 101:
                    ip = dpkt.ip.IP(buf)
                else:
                    eth = dpkt.ethernet.Ethernet(buf)
                    ip = eth.data
                if not isinstance(ip, dpkt.ip.IP):
                    continue
                bucket.append((struct.unpack("!I", ip.src)[0], struct.unpack("!I", ip.dst)[0]))
            except (dpkt.UnpackError, struct.error, AttributeError):
                continue
        if bucket:
            yield bucket


# ---------------------------------------------------------------------------
# 3. 合成正常流量（沒有 MAWI 時使用）
# ---------------------------------------------------------------------------
def synthetic_normal(seconds: int, seed: int = 0, base_rate: float = 600.0,
                     n_hosts: int = 20000, n_servers: int = 3000) -> Iterator[List[Packet]]:
    """以「會話（session）」為單位的合成背景流量。

    * 每秒新會話數 ~ Poisson(λ_t)，λ_t = 基準 × (緩慢變化 + AR(1) 雜訊)
    * 來源 / 目的主機以 Zipf 分佈挑選（少數熱門主機佔大量流量）
    * 會話持續時間 ~ lognormal，期間每秒送出 Poisson 個封包
    這只是近似真實流量的「替代品」，正式實驗請改用 MAWI pcap。
    """
    rng = np.random.default_rng(seed)
    hosts = rng.integers(0x0A000000, 0x0AFFFFFF, n_hosts)      # 10.0.0.0/8
    servers = rng.integers(0xAC100000, 0xAC1FFFFF, n_servers)  # 172.16.0.0/12
    zipf_h = 1.0 / np.arange(1, n_hosts + 1) ** 0.9
    zipf_h /= zipf_h.sum()
    zipf_s = 1.0 / np.arange(1, n_servers + 1) ** 1.1
    zipf_s /= zipf_s.sum()
    sessions: list = []    # [src, dst, remaining_sec, pkt_rate]
    ar = 0.0
    phase = rng.uniform(0, 2 * np.pi, 3)
    for t in range(seconds):
        ar = 0.9 * ar + rng.normal(0, 0.08)
        slow = (1 + 0.25 * np.sin(2 * np.pi * t / 900 + phase[0])
                  + 0.10 * np.sin(2 * np.pi * t / 137 + phase[1])
                  + 0.05 * np.sin(2 * np.pi * t / 31 + phase[2]))
        lam = max(base_rate / 12.0 * slow * np.exp(ar), 1.0)
        n_new = rng.poisson(lam)
        src = hosts[rng.choice(n_hosts, n_new, p=zipf_h)]
        dst = servers[rng.choice(n_servers, n_new, p=zipf_s)]
        dur = np.ceil(rng.lognormal(1.2, 1.0, n_new)).astype(int)
        rate = rng.lognormal(1.0, 0.8, n_new)
        sessions.extend([s, d, k, r] for s, d, k, r in zip(src, dst, dur, rate))
        pkts: List[Packet] = []
        alive = []
        for s in sessions:
            k = rng.poisson(s[3])
            if k:
                pkts.extend([(int(s[0]), int(s[1]))] * k)
            s[2] -= 1
            if s[2] > 0:
                alive.append(s)
        sessions = alive
        yield pkts


# ---------------------------------------------------------------------------
# 4. DDoS 攻擊流量
# ---------------------------------------------------------------------------
VICTIM = 0xAC10_0001  # 172.16.0.1

# 三種攻擊的「時間樣態」。論文只給出協定、埠號與封包大小（Table 3），
# 在流表統計量的層次上真正有差別的是送包速率如何隨時間變化，以下為本程式的假設：
ATTACK_PROFILES = {
    # DNS 放大：反射流量，速率高且隨反射器回應而起伏
    "dns": dict(rate=(800, 2500), burst_period=(8, 20), burst_depth=0.6, jitter=0.25),
    # NTP：monlist 回應，中等速率、較平穩
    "ntp": dict(rate=(400, 1200), burst_period=(30, 60), burst_depth=0.2, jitter=0.10),
    # TCP-SYN 洪水：hping3 --flood 類型，速率高、非常穩定，偶有短暫中斷
    "syn": dict(rate=(1500, 4000), burst_period=(3, 6), burst_depth=0.05, jitter=0.05),
}


def attack_rate_series(kind: str, seconds: int, seed: int = 0) -> np.ndarray:
    p = ATTACK_PROFILES[kind]
    rng = np.random.default_rng(seed)
    base = rng.uniform(*p["rate"])
    period = rng.uniform(*p["burst_period"])
    t = np.arange(seconds)
    wave = 1 + p["burst_depth"] * np.sin(2 * np.pi * t / period + rng.uniform(0, 6.3))
    drift = np.cumsum(rng.normal(0, 0.02, seconds))
    r = base * wave * np.exp(drift - drift.mean()) * (1 + rng.normal(0, p["jitter"], seconds))
    if kind == "syn":                       # 偶爾 1~2 秒掉速
        drops = rng.random(seconds) < 0.03
        r[drops] *= 0.2
    return np.clip(r, 0, None)


def attack_packets(rate: float, rng: random.Random, victim: int = VICTIM) -> List[Packet]:
    """一秒內的攻擊封包：每個封包的來源 IP 都是隨機偽造的，目的 IP 固定為受害者。"""
    n = int(rate)
    return [(rng.getrandbits(32), victim) for _ in range(n)]


# ---------------------------------------------------------------------------
# 5. 閃擊人潮（Flash Crowd）：大量「真實」使用者同時湧向同一台熱門伺服器
#    → USIP 上升、NUDIP 下降，和 DDoS 很像，但每個來源會送多個封包、持續一段時間
#    論文提到 USIP_med 門檻可能被這種情況觸發，所以才需要 CNN 做第二層判斷
# ---------------------------------------------------------------------------
FLASH_SERVER = 0xAC10_0050  # 172.16.0.80


def flash_rate_series(seconds: int, seed: int = 0) -> np.ndarray:
    """每秒新加入的使用者數：快速上升後指數衰減，再加上雜訊。"""
    rng = np.random.default_rng(seed)
    peak = rng.uniform(300, 1500)
    rise = rng.uniform(10, 60)
    tau = rng.uniform(40, 150)
    t = np.arange(seconds)
    r = np.where(t < rise, peak * t / rise, peak * np.exp(-(t - rise) / tau))
    return np.clip(r * (1 + rng.normal(0, 0.15, seconds)), 0, None)


class FlashCrowd:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.sessions: list = []

    def step(self, new_clients: float) -> List[Packet]:
        n = self.rng.poisson(max(new_clients, 0))
        if n:
            src = self.rng.integers(0x64000000, 0x64FFFFFF, n)     # 100.0.0.0/8 合法使用者
            dur = np.ceil(self.rng.lognormal(1.8, 0.6, n)).astype(int)
            rate = self.rng.uniform(1, 4, n)
            self.sessions.extend([s, k, r] for s, k, r in zip(src, dur, rate))
        pkts: List[Packet] = []
        alive = []
        for s in self.sessions:
            k = self.rng.poisson(s[2])
            if k:
                pkts.extend([(int(s[0]), FLASH_SERVER)] * k)
            s[1] -= 1
            if s[1] > 0:
                alive.append(s)
        self.sessions = alive
        return pkts


def ip2str(x: int) -> str:
    return socket.inet_ntoa(struct.pack("!I", x))
