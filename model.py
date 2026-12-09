"""model.py — 論文 Table 4 的 CNN 架構（輸入 2×64×64）"""
import torch
import torch.nn as nn


class PaperCNN(nn.Module):
    """Conv(5×5,32) → MaxPool → Conv(5×5,64) → MaxPool → FC1000 → FC(n_classes)

    w=64 時各層輸出：60×60×32 → 30×30×32 → 26×26×64 → 13×13×64 → 10816 → 1000 → 2
    參數總數 10,871,898（與論文一致）。
    """

    def __init__(self, w: int = 64, in_ch: int = 2, n_classes: int = 2, k: int = 5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, 32, k), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, k), nn.ReLU(), nn.MaxPool2d(2),
        )
        side = ((w - k + 1) // 2 - k + 1) // 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * side * side, 1000), nn.ReLU(),
            nn.Linear(1000, n_classes),       # Softmax 包含在 CrossEntropyLoss 裡
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    m = PaperCNN()
    print(m)
    print("參數總數:", sum(p.numel() for p in m.parameters()))
