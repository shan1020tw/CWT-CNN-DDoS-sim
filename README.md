# 論文程式模擬：CWT + CNN 的 SDN DDoS 偵測

對應論文：Fouladi, Ermiş, Anarim, *A Novel Approach for DDoS Defense Using CWT and CNN for SDN*, Computers & Security 112 (2022) 102524.

本資料夾提供兩條重現路線：

| | 路線 A：離線模擬（建議先做） | 路線 B：完整 SDN 模擬 |
|---|---|---|
| 環境 | 任何有 Python 3.9+ 的電腦（Windows / macOS / Linux） | Ubuntu VM ＋ Mininet ＋ Open vSwitch ＋ Ryu |
| 流表 | Python 模擬 OpenFlow 流表（idle timeout） | 真的 OVS 交換器，由 Ryu 取得 flow stats |
| 正常流量 | 合成流量，或 MAWI pcap | tcpreplay 重播 MAWI |
| 攻擊流量 | 程式產生的偽造來源封包 | hping3 `--rand-source` |
| 狀態 | **已在建置環境實際跑過，以下數字為實測結果** | **只有骨架，未經測試**，需自行除錯 |

論文的核心（Algorithm 1～3：統計 → CWT → CNN → 反制）兩條路線共用同一份 `features.py`、`model.py`。

---

## 檔案對照

| 檔案 | 對應論文 | 內容 |
|---|---|---|
| `traffic.py` | Algorithm 1、5.1 節 | 流表模擬（`FlowTable`）、讀 pcap、合成正常流量、三種攻擊、閃擊人潮 |
| `features.py` | Algorithm 2 | 收集每秒 USIP / NUDIP；滑動視窗（w=64）；CWT → 2×64×64 影像；21 種母小波 |
| `model.py` | Table 4 | CNN 架構，參數總數 10,871,898（與論文一致） |
| `build_dataset.py` | 5.1 節 | 產生帶攻擊排程的時間序列 `series.npz` |
| `train.py` | 5.2、5.3 節、Table 6 | 訓練 CNN、求 act_val、算 TPr / FPr / PEr / ACC / F1；`--multiclass` 對應 Fig. 8 |
| `compare_wavelets.py` | Table 5 | 比較不同母小波的準確率 |
| `plot_scalograms.py` | Fig. 5 | 畫各類流量的 USIP / NUDIP 時頻圖 |
| `detect_timeline.py` | Algorithm 3、4.3 節 | 逐秒線上偵測＋反制（丟棄清單），量測偵測／解除延遲 |
| `sdn/` | 5.1 節、Fig. 3 | 路線 B：Mininet 拓樸、Ryu 控制器、hping3 攻擊腳本、CSV 轉換 |

---

## 路線 A：離線模擬

### 1. 安裝

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 產生資料

```bash
# 合成正常流量 + DNS/NTP/SYN 攻擊 + 閃擊人潮，共 14000 秒（約 1 分鐘）
python build_dataset.py --seconds 14000 --flash-every 2 --out series_flash.npz
```

時間軸是「正常 → 攻擊 → 正常 → 攻擊 …」的區塊，前 70% 秒數做訓練、後 30% 做測試（依時間切分，避免重疊的滑動視窗同時出現在訓練與測試集）。

### 3. 訓練與評估

```bash
python train.py --data series_flash.npz --epochs 8 --lr 3e-4                       # 二元分類（論文 Table 6）
python train.py --data series_flash.npz --epochs 8 --lr 3e-4 --multiclass --save model_mc.pt   # 四類（Fig. 8）
python compare_wavelets.py --data series_flash.npz --epochs 6                      # 21 種母小波（Table 5）
python plot_scalograms.py --data series_flash.npz --norm paper                     # 時頻圖（Fig. 5）
python detect_timeline.py --model model.pt                                         # 線上偵測與反制
```

論文作法是步長 1、重複 100 次取平均；CPU 上很慢，預設改成步長 2、跑 1 次。需要時加 `--step 1 --repeats 100`。

### 4. 實測結果（合成流量，C-Morlet，1 次）

| 實驗 | TPr (%) | FPr (%) | PEr (%) | ACC (%) | F1 |
|---|---|---|---|---|---|
| 無閃擊人潮，`--norm paper` | 100.00 | 0.00 | 100.00 | 100.00 | 1.00 |
| 有閃擊人潮，`--norm paper`，CNN | 99.23 | 0.00 | 100.00 | 99.67 | 1.00 |
| 有閃擊人潮，`--norm zscore`，CNN | 72.15 | 10.20 | 83.90 | 82.31 | 0.78 |
| 有閃擊人潮，`--norm zscore`，門檻＋CNN | 72.15 | 0.00 | 100.00 | 88.19 | 0.84 |

- **門檻 act_val 不夠用**：閃擊人潮的視窗有 37.9% 會超過 act_val；只用門檻就會誤報，CNN 則把這些全部判為正常。這正是論文設計「先門檻、再 CNN」的理由。
- **四類分類**：normal 與 syn 100% 正確；dns 有 27% 被判成 syn，ntp 有 56% 被判成 syn。和論文 Fig. 8 一樣，分辨攻擊種類比分辨「有沒有攻擊」難得多。
- **線上偵測（`detect_timeline.py`）**：三種攻擊都在開始後 32～34 秒發出警報，受害者 IP 三次都找對；攻擊結束後 38～40 秒解除；閃擊人潮期間沒有誤警。論文寫偵測延遲 41～45 秒，並說用 USIP_med 可以「立刻」解除警報。實測解除延遲約 w/2 加上 idle timeout，因為中位數要等視窗一半以上變回正常才會降下來。

![timeline](results/timeline.png)

### 5. 值得在報告中討論的觀察

1. **`--norm` 的影響很大。** 論文沒有交代 CWT 前怎麼前處理。
   - `paper`：直接對原始數值做 CWT、不逐張正規化。數值大小會留在圖裡，主要表現為邊界效應，看 `results/scalograms_paper.png` 中大片的紅色區域。這時分類幾乎就是在比大小，所以準確率接近 100%。
   - `zscore`：只留下波形。準確率降到 75～82%。
   - 這表示在本模擬中，CNN 的高準確率主要來自「量級」，而不是真正的時頻樣態。論文 99.9% 的結果是否也是如此，值得討論。
2. **時頻樣態取決於攻擊工具的行為。** 本程式的 DNS / NTP / SYN 差異，來自 `traffic.py` 中 `ATTACK_PROFILES` 自訂的速率起伏（例如 DNS 有 8～20 秒週期的脈動，所以 `zscore` 時頻圖在尺度約 17 處有一條亮帶）。這是假設，不是論文的資料；換成 hping3 實際錄到的流量，結果可能完全不同。
3. **母小波**：`compare_wavelets.py` 在合成資料上各母小波差距不大（C-Morlet 99.7%、Gauss8 100%、Shannon 98.8%）。論文中 Gauss8 只有 68～77%。用 `--norm zscore` 再比一次，差異會比較明顯。

### 6. 改用 MAWI 真實流量

```bash
# 下載 samplepoint-F 某一天的 pcap（https://mawi.wide.ad.jp/mawi/samplepoint-F/）
editcap -D64 2025xxxx1400.pcap dedup.pcap        # 去除重複封包
python build_dataset.py --pcap dedup.pcap --seconds 900 --out series_mawi.npz
```

注意：
- 一天只有約 15 分鐘（900 秒），切出來的視窗很少，建議下載多天，分別建資料後再合併（或把 `--normal-len` / `--attack-len` 調小）。
- MAWI 是骨幹流量，每秒封包數可能上萬，USIP 的量級和合成流量不同，act_val 會跟著改變。
- MAWI 的 IP 經過保留前綴的匿名化，同一個 IP 仍對應同一個假 IP，不影響 USIP 的計數。

---

## 路線 B：Mininet ＋ Ryu（完整 SDN 模擬，未測試）

### 環境建議
- Ubuntu 20.04 / 22.04 虛擬機（VirtualBox / VMware），記憶體 4 GB 以上
- `sudo apt install mininet openvswitch-switch hping3 tcpreplay`
- Ryu 已多年未更新，常見作法是用 Python 3.8 / 3.9 的虛擬環境：`pip install ryu eventlet==0.30.2`。若裝不起來，可改用 Ryu 的分支 os-ken（import 路徑要從 `ryu.` 改成 `os_ken.`）
- 同一個虛擬環境還要裝 `torch pywavelets numpy`，控制器才能載入模型

### 步驟
1. **收集訓練資料**
   ```bash
   # 終端機 1
   cd sdn && DDOS_MODE=collect ryu-manager ddos_ryu_app.py
   # 終端機 2
   sudo python3 sdn/topo.py
   # Mininet CLI：先把 MAWI 的目的 MAC 改成廣播，再重播
   #   tcprewrite --infile=dedup.pcap --outfile=mawi_rw.pcap --enet-dmac=ff:ff:ff:ff:ff:ff --fixcsum
   mininet> replayer tcpreplay -i replayer-eth0 --mbps 5 --loop 0 mawi_rw.pcap &
   mininet> attacker bash sdn/attacks.sh syn 10.0.0.100 2000 300 &
   ```
   控制器每秒為每台交換器寫一列 `stats_<dpid>.csv`；攻擊起訖時間記在 `attack_log.txt`。
2. **轉成資料集並訓練**（各交換器分開，論文 S1、S3 各自有 act_val）
   ```bash
   python sdn/csv_to_series.py stats_1.csv --attack syn:400-700 --attack dns:1000-1300 --out series_s1.npz
   python train.py --data series_s1.npz --save model_s1.pt
   ```
3. **線上偵測**：`DDOS_MODE=detect DDOS_MODEL=model_s1.pt ryu-manager sdn/ddos_ryu_app.py`。偵測到攻擊時，控制器會用 `OFPFC_MODIFY` 把送往受害者的流項目動作改成 drop；之後的新流項目也以 drop 建立，因此流表統計量不變，和論文一樣。攻擊結束後刪除這些流項目，讓轉送恢復正常。

### 常見問題
- **速率**：每個偽造來源都會觸發 packet-in，速率太高時 Ryu 會跟不上。請從 `attacks.sh ... 2000`（約 500 pps）開始往上調。
- **packet-in 不會觸發**：如果 OVS 版本不支援某些 match，請先用 `ovs-ofctl -O OpenFlow13 dump-flows s1` 確認流項目有沒有建立。
- 論文拓樸還用了 GNS3。單用 Mininet 就能建出相同的三台交換器拓樸，GNS3 並非必要。

---

## 本程式自訂（論文沒有寫明）的部分
- 流項目以 (ipv4_src, ipv4_dst) 為 match，idle timeout 10 秒
- CWT 尺度取 1～64，輸出 64×64；複數小波取模；前處理見 `--norm`
- act_val 取讓訓練集 99.5% 攻擊視窗都能通過的門檻（以 log10 計）
- 正常流量合成模型、三種攻擊的速率樣態、閃擊人潮模型
- CNN 訓練超參數：Adam、lr 3e-4、batch 64、8 epochs、依類別比例加權
