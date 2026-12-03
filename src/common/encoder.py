"""共用 Encoder：官方 ResNet 主幹（PROJECT_PLAN.md §3.4、§3.7）。R1、R2、Joint 共用唯一一份。

官方 ``AICup-2026-Tutorial-main/network.py`` 的 ``GoRankResNet``（R2）與 ``GoPlayerResNet``（R1）
共用同一段主幹：``conv_in → bn_in → ReLU → layers（ResidualBlock × N）``，之後才分成各自的 Head。
本模組只提供這段主幹，**參數名稱與官方相同**，所以官方權重的主幹部分可以直接載入
（``load_official_trunk``），Joint C 組也能用同一份 Encoder 權重接兩個 Head（§3.7）。

Head、Loss、輸入編碼（官方 R2 為 500 通道、R1 為 17 通道）屬各題研究，不放這裡。
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODER_VERSION = "encoder.v1"

# 官方模型中屬於主幹的參數前綴（見 network.py）。其餘（fc、mlp_head 等）屬 Head。
TRUNK_PREFIXES: tuple[str, ...] = ("conv_in.", "bn_in.", "layers.")


class ResidualBlock(nn.Module):
    """與官方 ``ResidualBlock`` 逐層相同（含參數名稱）。"""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class ResNetTrunk(nn.Module):
    """``(B, in_channels, 19, 19) → (B, num_channels, 19, 19)``。

    官方預設：R2 ``in_channels=500, num_channels=256, num_blocks=20``；
    R1 ``in_channels=17, num_channels=128, num_blocks=16``。這裡不設預設，呼叫端必須明講。
    """

    def __init__(self, in_channels: int, num_channels: int, num_blocks: int):
        super().__init__()
        if min(in_channels, num_channels) < 1 or num_blocks < 0:
            raise ValueError(f"通道數須 ≥ 1、區塊數須 ≥ 0：{in_channels}, {num_channels}, {num_blocks}")
        self.in_channels = in_channels
        self.num_channels = num_channels
        self.num_blocks = num_blocks
        self.conv_in = nn.Conv2d(in_channels, num_channels, 3, padding=1)
        self.bn_in = nn.BatchNorm2d(num_channels)
        self.layers = nn.Sequential(*[ResidualBlock(num_channels) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4 or x.size(1) != self.in_channels:
            raise ValueError(f"輸入應為 (B, {self.in_channels}, H, W)，實際 {tuple(x.shape)}")
        return self.layers(F.relu(self.bn_in(self.conv_in(x))))

    def config(self) -> dict[str, int | str]:
        return {"encoder_version": ENCODER_VERSION, "in_channels": self.in_channels,
                "num_channels": self.num_channels, "num_blocks": self.num_blocks}


def load_official_trunk(trunk: ResNetTrunk, official_state: Mapping[str, torch.Tensor]) -> list[str]:
    """把官方模型 ``state_dict`` 的主幹部分載入 ``trunk``（嚴格：主幹缺任何鍵或形狀不符即拋例外）。

    回傳被略過的非主幹鍵（Head 參數），讓呼叫端記錄「哪些沒載入」，而不是默默丟掉。
    """
    trunk_state = {k: v for k, v in official_state.items() if k.startswith(TRUNK_PREFIXES)}
    skipped = sorted(k for k in official_state if not k.startswith(TRUNK_PREFIXES))
    trunk.load_state_dict(trunk_state, strict=True)
    return skipped
