"""
ddos_ryu_app.py — Ryu 控制器程式：論文三個模組在真實 SDN（Mininet）上的實作骨架

【注意】此檔未在本機測試過（建置環境沒有 Mininet / Ryu），請當作起點自行除錯。

模式（環境變數 DDOS_MODE）：
  collect ：只收集每台交換器每秒的 USIP / NUDIP，寫到 stats_<dpid>.csv（拿去訓練用）
  detect  ：載入 model.pt，執行 Algorithm 3 偵測與反制

執行：
  DDOS_MODE=collect ryu-manager ddos_ryu_app.py
  DDOS_MODE=detect DDOS_MODEL=../model.pt ryu-manager ddos_ryu_app.py

轉送邏輯：每個新的 (ipv4_src, ipv4_dst) 都會 packet-in，控制器下發一筆 idle_timeout=10 的流項目，
所以流表中「流項目數 ≈ 最近 10 秒出現過的來源/目的配對」，這正是論文統計量的來源。
"""
import csv
import os
import sys
import time
from collections import Counter, deque

from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, DEAD_DISPATCHER, set_ev_cls
from ryu.lib import hub
from ryu.lib.packet import packet, ethernet, ipv4, ether_types
from ryu.ofproto import ofproto_v1_3

MODE = os.environ.get("DDOS_MODE", "collect")
MODEL_PATH = os.environ.get("DDOS_MODEL", "model.pt")
IDLE_TIMEOUT = int(os.environ.get("DDOS_IDLE", "10"))
INTERVAL = 1.0           # 取樣間隔 t = 1 秒

if MODE == "detect":
    import numpy as np
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from features import cwt_image, WAVELETS      # 與離線模擬共用同一份 CWT 程式
    from model import PaperCNN


class DDoSDefense(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.datapaths = {}
        self.mac_to_port = {}
        self.stats_buf = {}          # dpid -> 多段 flow-stats 回覆暫存
        self.series = {}             # dpid -> deque of (usip, nudip)
        self.alarm = {}              # dpid -> bool
        self.discard = {}            # dpid -> set(victim_ip)   丟棄清單
        self.t0 = time.time()
        self.writers = {}
        if MODE == "detect":
            ck = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
            self.w, self.act_val, self.norm = ck["w"], ck["act_val"], ck["norm"]
            self.wavelet = WAVELETS.get(ck["wavelet"], ck["wavelet"])
            self.model = PaperCNN(w=self.w, n_classes=ck["n_classes"])
            self.model.load_state_dict(ck["state"])
            self.model.eval()
            self.logger.info("model loaded, act_val=%.3f (USIP_med≈%.0f)", self.act_val, 10 ** self.act_val)
        else:
            self.w = 64
        hub.spawn(self._monitor)

    # ------------------------------------------------------------------ 基本轉送
    def add_flow(self, dp, priority, match, actions, idle=0, hard=0):
        ofp, p = dp.ofproto, dp.ofproto_parser
        inst = [p.OFPInstructionActions(ofp.OFPIT_APPLY_ACTIONS, actions)] if actions else []
        dp.send_msg(p.OFPFlowMod(datapath=dp, priority=priority, match=match, instructions=inst,
                                 idle_timeout=idle, hard_timeout=hard))

    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def features(self, ev):
        dp = ev.msg.datapath
        p, ofp = dp.ofproto_parser, dp.ofproto
        self.add_flow(dp, 0, p.OFPMatch(), [p.OFPActionOutput(ofp.OFPP_CONTROLLER, ofp.OFPCML_NO_BUFFER)])

    @set_ev_cls(ofp_event.EventOFPStateChange, [MAIN_DISPATCHER, DEAD_DISPATCHER])
    def state_change(self, ev):
        dp = ev.datapath
        if ev.state == MAIN_DISPATCHER:
            self.datapaths[dp.id] = dp
            self.series.setdefault(dp.id, deque(maxlen=self.w))
            self.alarm.setdefault(dp.id, False)
            self.discard.setdefault(dp.id, set())
        elif dp.id in self.datapaths:
            del self.datapaths[dp.id]

    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def packet_in(self, ev):
        msg = ev.msg
        dp = msg.datapath
        ofp, p = dp.ofproto, dp.ofproto_parser
        in_port = msg.match["in_port"]
        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)
        if eth is None or eth.ethertype == ether_types.ETH_TYPE_LLDP:
            return
        self.mac_to_port.setdefault(dp.id, {})[eth.src] = in_port
        out_port = self.mac_to_port[dp.id].get(eth.dst, ofp.OFPP_FLOOD)
        actions = [p.OFPActionOutput(out_port)]

        ip = pkt.get_protocol(ipv4.ipv4)
        if ip is not None:
            match = p.OFPMatch(eth_type=0x0800, ipv4_src=ip.src, ipv4_dst=ip.dst)
            if ip.dst in self.discard.get(dp.id, ()):
                # 受害者在丟棄清單：照樣建立流項目（統計量不變），但動作是 drop
                self.add_flow(dp, 10, match, [], idle=IDLE_TIMEOUT)
                return
            self.add_flow(dp, 10, match, actions, idle=IDLE_TIMEOUT)

        data = msg.data if msg.buffer_id == ofp.OFP_NO_BUFFER else None
        dp.send_msg(p.OFPPacketOut(datapath=dp, buffer_id=msg.buffer_id, in_port=in_port,
                                   actions=actions, data=data))

    # ------------------------------------------------------------------ 統計收集模組
    def _monitor(self):
        while True:
            for dp in list(self.datapaths.values()):
                self.stats_buf[dp.id] = []
                dp.send_msg(dp.ofproto_parser.OFPFlowStatsRequest(dp))
            hub.sleep(INTERVAL)

    @set_ev_cls(ofp_event.EventOFPFlowStatsReply, MAIN_DISPATCHER)
    def flow_stats_reply(self, ev):
        dp = ev.msg.datapath
        self.stats_buf.setdefault(dp.id, []).extend(ev.msg.body)
        if ev.msg.flags & dp.ofproto.OFPMPF_REPLY_MORE:
            return                                          # 還有後續分段
        HS, HD = Counter(), Counter()
        pkts = 0
        for st in self.stats_buf[dp.id]:
            m = st.match
            if "ipv4_src" not in m or "ipv4_dst" not in m:
                continue
            HS[m["ipv4_src"]] += 1                          # Algorithm 1 第 5–9 行
            HD[m["ipv4_dst"]] += 1                          # Algorithm 1 第 10–14 行
            pkts += st.packet_count
        usip = len(HS)
        nudip = len(HD) / max(pkts, 1)
        self.series[dp.id].append((usip, nudip))
        if MODE == "collect":
            self._write(dp.id, usip, len(HD), pkts, nudip)
        else:
            self._detect(dp, HD)

    def _write(self, dpid, usip, udip, pkts, nudip):
        if dpid not in self.writers:
            f = open(f"stats_{dpid}.csv", "w", newline="")
            wr = csv.writer(f)
            wr.writerow(["time", "usip", "udip", "pack", "nudip"])
            self.writers[dpid] = (f, wr)
        f, wr = self.writers[dpid]
        wr.writerow([f"{time.time() - self.t0:.1f}", usip, udip, pkts, f"{nudip:.6g}"])
        f.flush()

    # ------------------------------------------------------------------ 攻擊偵測模組（Algorithm 3）
    def _detect(self, dp, HD):
        buf = self.series[dp.id]
        if len(buf) < self.w:
            return
        usip = np.array([b[0] for b in buf], float)
        nudip = np.array([b[1] for b in buf], float)
        attack = False
        if np.log10(np.median(usip) + 1) > self.act_val:                 # USIP_med > act_val
            x = cwt_image(usip, nudip, self.wavelet, self.norm)
            with torch.no_grad():
                attack = self.model(torch.from_numpy(x[None])).argmax(1).item() > 0
        if attack and not self.alarm[dp.id]:
            victim = HD.most_common(1)[0][0]
            self.logger.warning("[dpid %s] DDoS detected! victim=%s", dp.id, victim)
            self._countermeasure(dp, victim)
        elif not attack and self.alarm[dp.id]:
            self.logger.warning("[dpid %s] attack over, restore flows", dp.id)
            self._restore(dp)
        self.alarm[dp.id] = attack

    def _countermeasure(self, dp, victim):
        """把所有送往受害者的流項目動作改成 drop（MODIFY，不刪除，統計量因此不受影響）。"""
        p, ofp = dp.ofproto_parser, dp.ofproto
        self.discard[dp.id].add(victim)
        match = p.OFPMatch(eth_type=0x0800, ipv4_dst=victim)
        dp.send_msg(p.OFPFlowMod(datapath=dp, command=ofp.OFPFC_MODIFY, match=match, instructions=[]))

    def _restore(self, dp):
        """攻擊結束：刪除送往受害者的流項目，讓它們重新 packet-in 並恢復正常轉送。"""
        p, ofp = dp.ofproto_parser, dp.ofproto
        for victim in self.discard[dp.id]:
            match = p.OFPMatch(eth_type=0x0800, ipv4_dst=victim)
            dp.send_msg(p.OFPFlowMod(datapath=dp, command=ofp.OFPFC_DELETE, match=match,
                                     out_port=ofp.OFPP_ANY, out_group=ofp.OFPG_ANY))
        self.discard[dp.id].clear()
