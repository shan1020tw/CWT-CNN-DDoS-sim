#!/usr/bin/env python3
"""
topo.py — 論文 Fig. 3 的實驗拓樸（Mininet，OpenFlow 1.3，外接 Ryu 控制器）

        attacker ─┐                      ┌─ victim (10.0.0.100)
       replayer ──┤ S1 ─────────────── S3 ┤
                  │  \\                    └─ srv3
                  │   S2 ── srv2
攻擊從 S1 進入、經 S3 到達受害者；S2 不在攻擊路徑上。

【注意】未在本機測試過。需 root：sudo python3 topo.py
先在另一個終端機啟動控制器：DDOS_MODE=collect ryu-manager ddos_ryu_app.py
"""
from mininet.cli import CLI
from mininet.log import setLogLevel
from mininet.net import Mininet
from mininet.node import OVSSwitch, RemoteController
from mininet.link import TCLink


def build():
    net = Mininet(controller=None, switch=OVSSwitch, link=TCLink, autoSetMacs=True)
    net.addController("c0", controller=RemoteController, ip="127.0.0.1", port=6653)
    s1 = net.addSwitch("s1", protocols="OpenFlow13")
    s2 = net.addSwitch("s2", protocols="OpenFlow13")
    s3 = net.addSwitch("s3", protocols="OpenFlow13")
    replayer = net.addHost("replayer", ip="10.0.0.1/8")
    attacker = net.addHost("attacker", ip="10.0.0.2/8")
    victim = net.addHost("victim", ip="10.0.0.100/8")
    srv2 = net.addHost("srv2", ip="10.0.0.20/8")
    srv3 = net.addHost("srv3", ip="10.0.0.30/8")
    for h in (replayer, attacker):
        net.addLink(h, s1, bw=100)
    net.addLink(s1, s3, bw=100)
    net.addLink(s1, s2, bw=100)
    net.addLink(srv2, s2, bw=100)
    net.addLink(victim, s3, bw=100)
    net.addLink(srv3, s3, bw=100)
    return net


if __name__ == "__main__":
    setLogLevel("info")
    net = build()
    net.start()
    print("""
在 Mininet CLI 中可用：
  replayer tcpreplay -i replayer-eth0 --mbps 20 --loop 0 /path/mawi_rewritten.pcap &
  attacker bash ../sdn/attacks.sh syn 10.0.0.100 &
""")
    CLI(net)
    net.stop()
