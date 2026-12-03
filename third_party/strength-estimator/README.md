# rlglab/strength-estimator 的修改內容

- 原始程式：https://github.com/rlglab/strength-estimator ，commit `d9498964e2ba84b5798c40e3f5b8a91a8791d66c`
  （ICLR 2025 論文 *Strength Estimation and Human-Like Strength Adjustment in Games* 的官方程式，建於 MiniZero）。
- 授權：GPL-3.0（見 `LICENSE-GPL-3.0`）。本目錄的 patch 是其衍生作品，同樣以 GPL-3.0 釋出。
- 修改者：本隊（2026-11-21～23，在 H200 GPU 伺服器上修改與編譯）。

| 檔案 | 內容 |
|---|---|
| `r2_minizero_v1.patch` | **最終模型實際使用的版本**。由訓練當時的建置目錄（2026-11-30 取回）與官方 commit 逐檔比較產生，共 14 個檔案；只移除了註解中的內部紀錄，程式碼與實際建置相同。 |
| `r2_go_{A,B}.cfg` | v1 訓練設定（A／B 半邊），與 H200 上訓練時使用的檔案逐位相同。`env_go_extra_channels=89` → 輸入 113 層。 |

## v1 修改了什麼

| 檔案 | 修改 |
|---|---|
| `minizero/minizero/environment/go/go.cpp`、`go.h` | 棋盤平面 18→24：新增雙方棋塊為 1／2／≥3 氣的 6 個平面；輸入層數＝24＋`env_go_extra_channels` |
| `minizero/minizero/config/configuration.{cpp,h}` | 新增設定 `env_go_extra_channels`（附加的整盤常數平面數） |
| `strength/misc/game_wrapper.cpp` | SGF 讀取容許缺 KM／RE／PB／PW；新增 TC（目標方顏色）與 XF（整局常數特徵）標籤；`calculateFeatures` 附加貼目（KM/7.5）、已下手數溫度計 6 層（≥20、50、100、150、200、250）與 XF 各值的常數平面；等級標籤支援 AI CUP 十級 `L0`～`L9` |
| `strength/trainer/st_data_loader.cpp` | 排序（Bradley-Terry）損失只取目標方（TC）的局面；手數不足時重複取樣 |
| `strength/trainer/train.py` | bf16 混合精度；可選的評分規則損失（環境變數 `R2_SR_MODE`；Train 側未通過門檻，最終模型**未啟用**） |
| `strength/trainer/pybind.cpp` | 新增 `get_game_features`（一局目標方每手落子前的特徵）供打分程式 `score_mzo.py` 使用 |
| CMake、`mode_handler.cpp`、`vector_map.h` | 非 Atari 不編 ALE／OpenCV；配合 pip 版 torch 2.6 的舊 C++ ABI 與 CUDA 13 的 nvtx3；GCC 13 標頭 |

打分程式 `score_mzo.py` 以 `R2_MZO_NBIN=24`（預設）對應 v1。

## 套用與檢查

```bash
git clone https://github.com/rlglab/strength-estimator.git se && cd se
git checkout d9498964e2ba84b5798c40e3f5b8a91a8791d66c
git apply --check ../third_party/strength-estimator/r2_minizero_v1.patch && git apply ../third_party/strength-estimator/r2_minizero_v1.patch
cp ../third_party/strength-estimator/r2_go_*.cfg cfg/
```
此 patch 已在該 commit 上以 `git apply --check` 確認可乾淨套用。
