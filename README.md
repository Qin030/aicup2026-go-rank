# AI CUP 2026 圍棋棋力預測（競賽二）程式碼

從同一位玩家、同一種執色的 N 盤棋譜（N＝5／10／15／20）預測他的十級棋力（D、C、B、A、1D～6D）。
本程式庫是我們最終上傳版本的資料處理、特徵抽取、訓練、融合與提交檔產生程式。

| 項目 | 數值 |
|---|---|
| 最終上傳版 | 0.5×分支一（兩個版本各 0.25）＋0.5×分支二（機率平均、期望得分決策） |
| 官方 Public | 0.7798456（第 12 名） |
| 官方 Private | 0.7534987（第 15 名） |
| 本機評估（5,015 題） | 十級平均分數 0.8009、依 Private 讓先組成加權 0.7991 |

本機評估題是 6,000 題評估集（Calibration 2,000＋Validation 4,000）中每盤讓子數都不超過 1 的 5,015 題（與測試題同題型）。
計算本機分數時，分支一的題目層分類器只用訓練集標籤訓練，對評估集完全是樣本外；分支二的融合權重與偏置以依玩家分組的 5 折交叉擬合
（每折只用其他 4 折的答案），上傳用的版本則在全部 6,000 題上擬合（第 5.8 節）。分支一兩個版本與分支二的權重（0.25／0.25／0.5）依本機評估 5,015 題上 6 種組合的結果選定。
本機分數比 Public 高約 0.02，Private 又比 Public 低 0.026，可能的原因有三（詳見報告陸）：同一組評估題在開發期間被反覆用來比較許多版本，產生模型選擇偏差；
Public 與 Private 各只有 400 題，抽樣標準誤約 0.02；測試集與評估集的讓先局分布可能不同。計算本機分數的完整程式（交叉擬合、Private 加權、6 種組合的比較）沒有收錄在本程式庫。
只用本程式庫（整理後版本）的程式，從中間檔重跑第 5.1 節的測試題轉檔與評估集、第 5.4 節的輸入表、第 5.7 節的 Train 題遮罩、第 5.8 節 (2)(4) 的推論與對手辨識模型擬合、(5) 的合併、第 5.9 節的轉檔與第 5.11 節的最終融合：產生的提交檔與最後一次上傳（2026-11-23 14:46:06）逐位元相同（SHA-256 `75a32f0c11feed57…`），各步的中間輸出也與當時的檔案相同（`.npz` 逐一比對其中的陣列；第 5.7 節的遮罩當時的檔案留在 H200 上，改與當時的研究程式重算的結果比對）。

## 快速重現最後一次上傳檔

程式庫附了第 5.11 節最終融合的三個輸入檔，是兩個分支對官方測試 800 題的十級機率，每個約 87 KB：
`exp/t2/analysis/mzse_20261120/deploy_MZOH5h/test_MZOH5h.parquet`、`exp/t2/analysis/mzse_20261120/deploy_MZOH5Dh/test_MZOH5Dh.parquet`、
`exp/t2/analysis/cvmerge_20261108/deploy_P16XDXD/test_P16XDXD.parquet`。
需要 Linux 或 WSL（完整流程的程式用到 `fcntl`，本節指令也以 Linux shell 撰寫）與 Python 3.12。這一步只需要三個套件，在程式庫根目錄執行：

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy==2.5.4 pandas==3.0.6 pyarrow==26.0.0     # 版本同 requirements-lock.txt
python tools/ensemble_submit.py ensemble --task R2 --decode expected_score \
  --input exp/t2/analysis/mzse_20261120/deploy_MZOH5h/test_MZOH5h.parquet   --weight 0.25 \
  --input exp/t2/analysis/mzse_20261120/deploy_MZOH5Dh/test_MZOH5Dh.parquet --weight 0.25 \
  --input exp/t2/analysis/cvmerge_20261108/deploy_P16XDXD/test_P16XDXD.parquet --weight 0.5 \
  --out-dir out
sha256sum out/submission_rank.csv   # 75a32f0c11feed57b7c58c449897e6b1d0fde66d7216ba637ff953ea0f64a737
```
產生的 `out/submission_rank.csv` 與最後一次上傳逐位元相同。這一步不需要訓練模型，也不需要官方資料。程式不覆寫已存在的輸出，重跑前請先刪除 `out/`。
這三個檔本身的完整產生流程見第 5 節。

> 這是研究過程留下的程式，不是整理過的套件。本程式庫只收錄重建最後一次上傳檔需要的程式；研究過程中其他實驗的程式不收錄，
> 收錄的腳本裡沒有被這些步驟用到的函式與子指令也已刪除（部分腳本仍保留沒用到的命令列選項）。
> 每支腳本開頭的中文說明寫了用途、輸入、輸出與用法。設定檔名、目錄名與程式寫出的紀錄中仍有我們內部的實驗編號（例如 `R2-04`、`R2-11`、`RUN-…`、`*_20261120` 這類日期目錄），只是名稱，不影響執行。
> 若腳本檔頭與本 README 的指令不一致，以本 README 為準。
> 本程式庫不附官方資料、KataGo 預訓練網路、我們訓練出的模型權重，以及評估集（Calibration／Validation）的答案與 Holdout。KataGo 網路與官方資料的取得方式分別見第 3、4 節；
> 評估集答案與 Holdout 可依第 5.1 節從官方訓練集重建；模型權重可依第 5 節重新訓練。

---

## 1. 方法概要

兩個分支（共四個模型）各自輸出十級機率，再以權重 0.25／0.25／0.5 平均：

1. **分支一：修改版官方 MiniZero strength-estimator＋題目層分類器**
   - 修改 [rlglab/strength-estimator](https://github.com/rlglab/strength-estimator)（commit `d9498964e2ba`，GPL-3.0）：
     輸入由 18 個平面擴為 113 個（雙方棋塊 1／2／≥3 氣 6 個平面＋89 個整盤常數平面：貼目、手數溫度計、82 欄整局特徵 XF）、
     排序損失只取目標方的局面、等級標籤改為十級 `L0`～`L9`。修改內容與 patch 在 `third_party/strength-estimator/`。
   - 每盤的分數摘要（雙方局面分數的平均、目標方分數的標準差、log 局面數，4 欄）、整局特徵 XF（82 欄）、讓子×執色（6 欄）、
     HumanSL 主幹表徵的前 64 個主成分與缺值旗標（65 欄）組成 157 欄向量，送入題目層分類器（程式中稱 HEAD_SR；逐盤 MLP → 題內平均＋標準差 → N one-hot → MLP → 十級）。
     損失＝類別等權交叉熵＋（1 − 期望官方分數）。5 個種子；評估時以 A、B 兩個 MiniZero 網路各打一次分，十級機率在 2×5 組合上平均。
   - 兩個版本（程式中稱 `iso`／MZOH5h 與 `dep`／MZOH5Dh）只差訓練資料中檢索特徵的計算方式：交叉驗證時排除被驗證玩家後重算，或與推論時相同。
2. **分支二：Set Transformer＋對手辨識模型**（程式中稱 P16 v2）
   - Set Transformer（程式中稱 X）：每盤 92 欄特徵（寬 64、4 頭、2 區塊；注意力加上題內對手嵌入的 cosine 偏置），5 個種子。
   - 對手辨識模型（程式中稱 D1r）：每盤 29 欄 → 多類邏輯迴歸。
   - 非負對數線性融合＋類別與讓先偏置，在 6,000 題評估集（校準集＋驗證集）上擬合。

每盤的特徵來源：KataGo HumanSL（9 種段位設定的雙方走子 log 機率）、一般 KataGo（勝率與目數領先軌跡、終局狀態）、
SE（rlglab/strength-estimator 的 PyTorch 重寫）、自訓玩家辨識編碼器的相似玩家檢索（22 欄，程式中稱 R）與相似對手棋局檢索（12 欄，程式中稱 OO）、讓子×執色、手數。

---

## 2. 目錄

```
src/common/                 共用核心：SGF 解析、棋盤重播、依玩家切分、官方題型出題、事件紀錄
src/t2_strength/            棋力預測模組（程式中稱 R2）：SE（r2_04_se.py）、HumanSL 抽取（r2_11_humansl.py）、判級、融合、Train 擬合
tools/                      dataset_audit.py（稽核／切分／出題）、score_local.py（提交檔格式檢查）、ensemble_submit.py（融合與提交檔）
configs/experiments/        各 Run 的設定（SE 訓練、HumanSL 抽取等）
data/splits/r2/             切分與題目的 Manifest（只有計數與雜湊，可用來核對重建結果）
exp/t2/analysis/<目錄>/      各階段的研究腳本（保留原路徑，因為腳本之間以相對路徑互相引用）
exp/t2/analysis/{mzse_20261120,cvmerge_20261108}/deploy_*/test_*.parquet  第 5.11 節最終融合的三個輸入檔（已附上）
third_party/strength-estimator/  MiniZero 修改 patch、訓練設定檔、GPL-3.0 授權
scripts/                    MiniZero 訓練、選檔與打分的原始腳本（mzo_train.sh）
```

---

## 3. 環境

- 作業系統：Linux。筆電為 Windows 11 上的 WSL2（Ubuntu 24.04）；H200 為學校 AI-Stack 平台的容器（映像 pytorch-26.03）。
- Python 3.12；套件版本見 `requirements-lock.txt`（主要：PyTorch 2.6.0＋CUDA 12.4、NumPy 2.5.4、SciPy 1.18.1、pandas 3.0.6、PyArrow 26.0.0）。
- KataGo v1.18.2（CUDA 版）與兩個網路：
  - HumanSL：`b18c384nbt-humanv0.bin.gz`（KataGo GitHub 的 v1.15.0 發行頁）；部分步驟另用 PyTorch 版 checkpoint `b18c384nbt-humanv0.ckpt` 與 KataGo `python/` 原始碼。
  - 一般網路：`kata1-b18c384nbt-s9996604416-d4316597426.bin.gz`（katagotraining.org）。
- MiniZero strength-estimator 的編譯需求見官方 README（CMake、Boost、pybind11、LibTorch／pip torch）。
- 我們的硬體：筆電（RTX 4060 8 GB）做特徵組合、X、融合與評估；兩張 H200 做 MiniZero、SE、編碼器訓練與 KataGo 抽取。

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # 下文的 python 都指這個環境
pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements-lock.txt
```
`requirements-lock.txt` 是 Linux x86_64＋CUDA 12.4 的版本。只做開頭的「快速重現」不需要裝這份，見該節。

KataGo 的檔案放在程式庫的 `exp/t2/katago/`（不附；H200 上是 `/mnt/aicup/katago/`，以 `--katago-dir` 指定），結構如下：

```
exp/t2/katago/
  bin/katago                         KataGo v1.18.2 發行檔 katago-v1.18.2-cuda12.5-cudnn9.8.0-linux-x64.zip 內的執行檔
  b18c384nbt-humanv0.bin.gz          HumanSL 網路
  ckpt/b18c384nbt-humanv0.ckpt       HumanSL 的 PyTorch checkpoint（hslpt_20261107/hslpt.py 讀）
  src-v1.18.2/python/                KataGo v1.18.2 原始碼的 python/ 目錄（同上）
  general/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz   一般網路
```
程式會核對 SHA-256：執行檔與 HumanSL 網路記在 `configs/experiments/R2-11-extract-all.yaml` 的 `binary_sha256`、`model_sha256`，checkpoint 記在 `hslpt.py` 的 `CKPT_SHA256`，一般網路記在各抽取腳本的 `MODEL_SHA`。換成別的編譯版本時請一併修改。
一般網路與 checkpoint 一律從程式庫根目錄下的這個目錄讀；`--katago-dir` 只改執行檔與 HumanSL 網路的位置。

### 編譯修改版 MiniZero

```bash
git clone https://github.com/rlglab/strength-estimator.git se && cd se
git checkout d9498964e2ba84b5798c40e3f5b8a91a8791d66c
git apply ../third_party/strength-estimator/r2_minizero_v1.patch
cp ../third_party/strength-estimator/r2_go_*.cfg cfg/
# 依官方 README 以 GO 遊戲編譯（不需要 Atari 的 ALE／OpenCV，patch 已改 CMake）
```

`r2_minizero_v1.patch` 由訓練當時的建置目錄與官方 commit 比較產生，是最終模型實際使用的版本。細節見 `third_party/strength-estimator/README.md`。

---

## 4. 資料與路徑

| 資料 | 位置 |
|---|---|
| 官方訓練集 v1.0（[AILAB-NDHU/aicup2026-go-dataset](https://github.com/AILAB-NDHU/aicup2026-go-dataset)） | `training/` |
| 官方訓練集 v1.1（只多 `HD[n]` 讓子欄位） | `training_v1.1/` |
| 官方棋力預測測試集（Public＋Private CSV） | `data/raw/rank_prediction_tests_20261030/` |

切分與題目綁定 v1.0 的雜湊；HD 欄由 v1.1 依列對應補上。

**設定檔中的抽取結果雜湊**：`configs/experiments/R2-07-final-p7s.yaml` 的 `hsl.calibration.games_sha256`、`hsl_opponent.calibration.games_sha256`，以及 `R2-11-trainfit.yaml`、`R2-11-trainfit-b3.yaml` 的 `train_hsl.*.sha256`，是我們當時 HumanSL 抽取結果（`games.parquet`）的 SHA-256。程式讀檔前會核對，所以重新抽取後若雜湊不同，請把這些欄位改成新檔的 SHA-256 再執行後續步驟。

**路徑慣例**（請依自己的機器替換）：

| 路徑／變數 | 我們的用途 |
|---|---|
| 程式庫根目錄 | 多數腳本的工作目錄。少數腳本要在別的目錄執行，下文會寫明 `cd`。 |
| `/mnt/aicup/` | H200 上的大型中間檔根目錄（NFS）；`/mnt/aicup/repo/` 是程式庫在 H200 上的複本 |
| `/mnt/aicup/mzo/` | MiniZero 的 SGF 與訓練目錄（`R2_MZO_DIR`） |
| `/mnt/aicup/mzse/`、`/mnt/aicup/mzse/eval/`、`/mnt/aicup/mzse/full/` | MiniZero 打分、題目層分類器與擴大資料的輸出；**第一次執行前請先 `mkdir -p`** |
| `/root/sebuild/se` | 修改版 MiniZero 的建置目錄。打分程式讀 `SE_ROOT`；`scripts/mzo_train.sh` 內寫死 `SE=` 與 `S=`（打分程式在 `/mnt/aicup/repo/` 的路徑），`score_mzo.py` 也以 `/mnt/aicup/repo/` 讀 `hslse_20261114/games.parquet`，請一併修改 |
| `/mnt/aicup/oppset/`（`OPPSET_OUT`） | `oppset_20261114/train_oof.py`、`oppset_train.py` 的預設輸出目錄（載入時就會建立）；5.7、5.8 的指令以 `OPPSET_OUT` 改到程式庫內 |
| `/mnt/aicup/katago` | H200 上 KataGo 執行檔與網路的目錄（`--katago-dir`）；設定檔記錄了兩者的 SHA-256，換成官方發行的同名檔案即可 |
| `/mnt/aicup/env.sh` | 我們 H200 上設定 venv 與 `LD_LIBRARY_PATH`（KataGo 需要 venv 內 `nvidia/*/lib`）的腳本，未附；請自行準備等效設定 |

---

## 5. 執行順序

以下依資料流排列，前面步驟的輸出是後面步驟的輸入，「→」後是主要輸出。
指令與參數就是我們產生最終上傳檔時用的版本；各腳本開頭的說明寫了用途、輸入與輸出。
腳本內的路徑多半寫死（見第 4 節）。標「H200」的步驟在 GPU 伺服器上執行，輸出要放回程式庫的同一路徑，或 `/mnt/aicup/` 下的對應位置。

### 5.1 切分、出題與測試題

```bash
python tools/dataset_audit.py audit-train --input training --data-kind real
python tools/dataset_audit.py make-split --input training --data-kind real --task r2 --seed 20261017 \
  --fractions train=0.70,pilot=0.10,calibration=0.05,validation=0.10,holdout=0.05 --stratify rank --out-dir <暫存>/r2
#   split_hash 與 data/splits/r2/split_manifest.json 相同後，把 assignments.csv 放進 data/splits/r2/
for spec in "pilot 20261017 2000 6" "calibration 20261019 2000 15" "validation 20261017 4000 15"; do
  set -- $spec
  python tools/dataset_audit.py make-questions --split-dir data/splits/r2 --partition $1 --input training --data-kind real \
    --task r2 --seed $2 --n-questions $3 --level-balance uniform --max-questions-per-player $4 --out-dir <暫存>/questions_$1
done
#   questions_hash 與 data/splits/r2/questions_<分區>/question_manifest.json 相同後，把 questions.csv、answer_key.jsonl 放進該目錄
python -m src.t2_strength.r2_07_final prepare-test --config configs/experiments/R2-07-final.yaml \
  --csv data/raw/rank_prediction_tests_20261030/rank_prediction_test_public.csv \
  --csv data/raw/rank_prediction_tests_20261030/rank_prediction_test_private.csv --out-dir exp/t2/test_20261104/q
python exp/t2/analysis/evalset_20261203/evalset.py build
#   評估集 6,000 題（Calibration 2,000＋Validation 4,000）→ evalset_20261203/evalset.npz、hslft_20261108/hd_validation.json、
#   Calibration 局表 exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet（多支腳本讀這個固定路徑）
```
H200 上的程式讀 `/mnt/aicup/test_20261104/q/` 與 `/mnt/aicup/mzo/test_q/`，內容與 `exp/t2/test_20261104/q/` 相同。

### 5.2 棋局清單與 HumanSL 特徵

```bash
# Train 抽樣棋局的 HumanSL（C++ KataGo，9 種段位設定；第 1～3 批，自己與對手兩方）（H200）
for b in 1 2 3; do for side in own opponent; do
  python exp/t2/analysis/hsl_train_20261104/extract.py $side $b
done; done                                                     # → hsl_train_20261104/{own,own2,own3,opponent,opponent2,opponent3}/games.parquet
# 另 3 種段位設定（2k、2d、4d），只抽第 1、2 批，與上面合成 12 種段位設定（H200）
for b in 1 2; do for side in own opponent; do
  python exp/t2/analysis/hsl_train_20261104/extract.py $side $b --config configs/experiments/R2-11-extract-all-p3.yaml --tag p3
done; done
python exp/t2/analysis/hslse_20261114/make_games.py            # → hslse_20261114/games.parquet（174,180 盤 Train 棋局，含 A／B 半邊；檔名與下文中的「b3」即指這組棋局）
python exp/t2/analysis/mzse_20261120/mzse.py prepx_table        # → /mnt/aicup/mzse/full/games_full.parquet（擴大資料 81.9 萬盤）；另複製一份到 exp/t2/mzse_full_local/
for part in train calibration validation test; do for side in own opponent; do
  python exp/t2/analysis/hslpt_20261107/embed.py $side --part $part
done; done                                                     # HumanSL 主幹表徵 → hslpt_20261107/emb_<分區>_<方>.npz
```
評估集與測試題的 HumanSL（C++ KataGo，9 種段位設定；自己與對手兩方）（H200）：

```bash
K="--katago-dir /mnt/aicup/katago"; C=configs/experiments; R=exp/t2/runs; VQ=data/splits/r2/questions_validation
python -m src.t2_strength.r2_11_humansl extract --config $C/R2-11-extract-all.yaml     --part calibration --run-dir $R/RUN-R2-11-hslall-calibration $K
python -m src.t2_strength.r2_11_humansl extract --config $C/R2-11-extract-opp-all.yaml --part calibration --run-dir $R/RUN-R2-11-hslopp-all-calibration $K
python -m src.t2_strength.r2_11_humansl extract --config $C/R2-11-extract-all.yaml     --part questions --questions-dir $VQ --run-dir $R/RUN-R2-11-hslall-validation $K
python -m src.t2_strength.r2_11_humansl extract --config $C/R2-11-extract-opp-all.yaml --part questions --questions-dir $VQ --run-dir $R/RUN-R2-11-hslopp-all-validation $K
python -m src.t2_strength.r2_11_humansl extract --config $C/R2-11-extract-all.yaml     --part questions --questions-dir exp/t2/test_20261104/q --run-dir exp/t2/test_20261104/hslall $K
python -m src.t2_strength.r2_11_humansl extract --config $C/R2-11-extract-opp-all.yaml --part questions --questions-dir exp/t2/test_20261104/q --run-dir exp/t2/test_20261104/hsloppall $K
```
`R2-11-extract-all.yaml` 抽目標方、`R2-11-extract-opp-all.yaml` 抽對手方，兩者只差 `target_side`。

### 5.3 SE（自行訓練的棋力估計網路）

```bash
for h in A B; do                                               # A／B 兩半玩家各訓練一個，互相替對方打分（H200）
  python -m src.t2_strength.r2_04_se train --config configs/experiments/R2-04-oof-$h.yaml --run-dir exp/t2/runs/RUN-R2-04-oof-$h-s1 --seed 1
  for part in train calibration validation test; do python exp/t2/analysis/oofse_20261106/score.py $h $part; done
done                                                           # → oofse_20261106/{train,calibration,validation,test}_by{A,B}.parquet
```
SE 的 token（`se_tokens.py`）在 5.5 產生，因為它需要 5.5 的逐盤 token。

### 5.4 評估集與測試題的 HumanSL 輸入表

```bash
python exp/t2/analysis/b3_20261108/run.py                     # → b3_20261108/tables.npz（Calibration 全部棋局、Validation、測試題各盤的 HumanSL 兩方表、HD、執色、走子習慣）
```
它讀 5.1 的題目與 Calibration 局表、5.2 的六個評估端 HumanSL Run；5.5 的 `export_tokens.py` 用這個檔建立評估端 token。

### 5.5 玩家辨識編碼器、檢索特徵與 token

```bash
# 落子序列與盤面特徵（H200）
python exp/t2/analysis/pid_20261110/prep.py                    # → moves.npz
python exp/t2/analysis/pid_20261110/prep2.py                   # → moves2.npz
python exp/t2/analysis/pid_20261111/prep3.py                   # → moves3.npz
#   meta.npz＝moves.npz 去掉落子序列（pos、who、t_pos、t_who）後的其餘欄位，放回筆電給後續腳本讀
python -c "import numpy as np; z=np.load('exp/t2/analysis/pid_20261110/moves.npz'); np.savez('exp/t2/analysis/pid_20261110/meta.npz', **{k: z[k] for k in z.files if k not in ('pos','who','t_pos','t_who')})"
# 三個編碼器與合成的 Ens3（H200）
python exp/t2/analysis/pid_20261110/train.py  --tag E    --feats moves2.npz --m-warm 3 --select closed_top1
python exp/t2/analysis/pid_20261110/train.py  --tag Ebig --feats moves2.npz --m-warm 3 --select closed_top1 --d 512 --layers 12
python exp/t2/analysis/pid_20261111/train3.py --tag Etac --feats moves2.npz --feats3 moves3.npz --m-warm 3 --select closed_top1
python exp/t2/analysis/pid_20261113/mkens.py Ens3 E Etac Ebig
python exp/t2/analysis/pid_20261110/d1r.py --tag E             # 對手辨識模型（b3 版）→ item_D1r_E.npz
# 逐盤 token（需要 5.4 的 tables.npz）
python exp/t2/analysis/oppset_20261114/export_tokens.py        # → oppset_20261114/train_tokens.npz、eval_tokens.npz
python exp/t2/analysis/se_20261114/se_tokens.py                # → se_20261114/train_tokens_se.npz、eval_tokens_se.npz
```
接著需要三個由前面檔案直接切出、沒有獨立程式的小檔（定義見 5.10）：`pid_20261110/player_fold.npy`、`oo_20261116/tok_gi.npy`、`tactic_20261115/train_keys.npz`。

```bash
# 折內隔離編碼器：折 f 的玩家完全不進訓練（f＝0～4）（H200）
for f in 0 1 2 3 4; do
  python exp/t2/analysis/pid_20261110/train.py  --tag EF$f    --feats moves2.npz --m-warm 3 --select closed_top1 --exclude-fold $f
  python exp/t2/analysis/pid_20261110/train.py  --tag EFbig$f --feats moves2.npz --m-warm 3 --select closed_top1 --d 512 --layers 12 --exclude-fold $f
  python exp/t2/analysis/pid_20261111/train3.py --tag EFtac$f --feats moves2.npz --feats3 moves3.npz --m-warm 3 --select closed_top1 --exclude-fold $f
done
python exp/t2/analysis/iso_20261115/iso_tokens.py              # → iso_20261115/iso_tokens.npz（五折隔離 token）
python exp/t2/analysis/tactic_20261115/tactic.py train exp/t2/analysis/tactic_20261115/train_keys.npz   # → tac_train.npy（H200）
python exp/t2/analysis/tactic_20261115/tactic.py eval          # → tac_eval.npz
python exp/t2/analysis/tactic_20261115/build_tokens.py         # → iso_tokens_se.npz（隔離 token＋SE 3 欄）
python exp/t2/analysis/oo_20261116/oo_tokens.py                # → iso_tokens_se_oo.npz
python exp/t2/analysis/oo_20261116/oo_ext.py                   # → iso_tokens_se_oott.npz 等
python exp/t2/analysis/oo_20261116/oo_comb.py                  # → iso_tokens_se_ooc.npz
python exp/t2/analysis/oo_20261116/oo_eval2.py                 # → train_tokens_se_ooep.npz、eval_tokens_se_ooep.npz（65 欄）
python exp/t2/analysis/oo_20261116/iso_ef.py                   # → iso_ef_{base,oo,tt,E}.npz（H200）
python exp/t2/analysis/oo_20261116/iso_ens3.py                 # → iso_ef_oo3.npz（H200）
python exp/t2/analysis/allp_20261119/make_rows.py              # → allp_20261119/seq_rows.npz（評估集與測試題的棋局清單）
```

### 5.6 一般 KataGo 特徵

```bash
python exp/t2/analysis/kwr_20261117/extract.py --hd2-lab real --katago-dir /mnt/aicup/katago --threads 48   # 終局勝率／目數領先 → kwr_train.parquet（H200）
python exp/t2/analysis/kwr_20261117/extract_eval.py            # → kwr_eval.parquet、r_tokens_eval.npz（用程式庫內的 exp/t2/katago/，沒有 --katago-dir）
python exp/t2/analysis/mzse_20261120/extract_full_r.py --katago-dir /mnt/aicup/katago --threads 48   # → /mnt/aicup/mzse/full/kwr_full.parquet（H200）
for s in 0/2 1/2; do for p in train eval; do                 # 每手勝率與目數損失（H200）
  python exp/t2/analysis/traj_20261119/extract_traj.py --part $p --shard $s --katago-dir /mnt/aicup/katago --threads 64
  python exp/t2/analysis/traj_20261119/extract_traj.py --part $p --shard $s --hd0 --katago-dir /mnt/aicup/katago --threads 64
done; done                                                     # → traj_20261119/traj_{train,eval}{,_hd0}_{0,1}.parquet
#   eval 的四個檔另複製到 exp/t2/analysis/comp_20261119/traj_eval/（build_eval_tokens.py 從那裡讀）
(cd exp/t2/analysis/oppset_20261114 && python ../traj_20261119/gate295.py tokens)   # → traj_20261119/iso_traj_T.npz
for s in 0/2 1/2; do python exp/t2/analysis/mzse_20261120/extract_full_traj.py run --shard $s --katago-dir /mnt/aicup/katago --threads 64; done
python exp/t2/analysis/mzse_20261120/extract_full_traj.py assemble   # → /mnt/aicup/mzse/full/traj_full.npz（H200）
export OMP_NUM_THREADS=1 R2_HSL_P9=1 R2_HSL_COMPILE=1                   # 實際補算的設定：只算 9 個段位設定、以 torch.compile 編譯網路
U=$(env | grep '^TRITON' | cut -d= -f1 | sed 's/^/-u /' | tr '\n' ' ')   # 容器預設的 TRITON_* 變數指向 CUDA 13.2，Triton 3.2 不支援，編譯前先取消
for s in 0/2 1/2; do env $U python exp/t2/analysis/mzse_20261120/extract_full_hsl.py run --shard $s; done
python exp/t2/analysis/mzse_20261120/extract_full_hsl.py assemble    # → /mnt/aicup/mzse/full/hsl_full.npz（H200）
```
`run` 必須設定 `R2_HSL_P9=1`，才只算 9 個段位設定；未設定時會改算完整 12 個段位設定，並另外抽取 HumanSL 主幹表徵。`assemble` 依分塊檔內的 `p9only` 標記選擇路徑：有 P9 分塊時只輸出後續需要的 20 欄並結束；全部分塊都沒有此標記時，會走完整路徑，另讀 `/mnt/aicup/mzse/full/s12_b12.npz`（定義見 5.10）與 `hslpt_20261107/emb_train_*.npz`（未收錄）。上面的 P9 流程不需要這兩個檔。`R2_HSL_COMPILE=1` 只為加速，數值與未編譯版幾乎相同（抽查 40 盤，雙方 9 個段位設定的平均 log 機率逐欄相關最低 0.99999、最大差約 0.003）；實際補算中，啟用編譯前已完成的 9 個分塊是未編譯版算的。

### 5.7 Train 側的題目（分支一的題目層分類器用）

```bash
cd exp/t2/analysis/oppset_20261114
OPPSET_OUT=../tsf_20261119/pulled python train_oof.py --arm SET --tag C297Q --seed 1 --qseed 202611197010 --save-lp --dump-q \
  --iso ../oo_20261116/iso_ef_oo3.npz --iso-e ../oo_20261116/iso_ef_E.npz --hd-mode origc --fold-from-iso
cd -                                                           # → tsf_20261119/pulled/qgames_SETC297Q_s1.npz、oof_SETC297Q_s1_lp.npz
python exp/t2/analysis/tsf_20261119/build_ok.py                # → tsf_20261119/train_ok.npy
```
`train_oof.py` 從 Train 玩家出 81,272 道題（與測試題同題型），`--dump-q` 寫出每題的棋局與外層玩家折；題目層分類器只用這兩個檔的題目定義與標籤，
不用其中模型的預測。`build_ok.py` 標出「題內每盤都有第 1、2 批 HumanSL 雙方表、且玩家有折號」的 72,672 題，題目層分類器只用這些題訓練。

### 5.8 分支二：Set Transformer＋對手辨識模型

```bash
# (1) b3 的 92 欄 token
(cd exp/t2/analysis && python comp_20261119/build_full_tokens.py)   # → oo_20261116/train_tokens_se_ooep_ALL.npz
python exp/t2/analysis/comp_20261119/build_eval_tokens.py    # → oo_20261116/eval_tokens_se_ooep_ALL.npz（評估 6,000 題＋測試 800 題）
python exp/t2/analysis/mzse_20261120/fit_hlr.py              # 單局 HumanSL LR（token 第 49 欄）→ hlr.npz
#   build_full_tokens.py、build_eval_tokens.py 另讀 oo_20261116/{train,eval}_tokens_se_ooepR.npz（定義見 5.10）
#   接著依 5.10 的定義建立 /mnt/aicup/mzse/eval/{ret,hsl,traj}_eval.npy（先 mkdir -p /mnt/aicup/mzse/eval）；(3) 的 build_full_ret.py 與 5.9 會讀

# (2) b3 版 Set Transformer（6,000 題中非測試題型的題沿用它的輸出）
for s in 1 2 3 4 5; do
  (cd exp/t2/analysis/oppset_20261114 && OPPSET_OUT=../comp_20261119/models python oppset_train.py --arms SET --seeds $s \
     --tag SEOOEPALL --tokens ../oo_20261116/train_tokens_se_ooep_ALL.npz --lr 1e-4 --width 64 --n20-sub 0.5)
done
python exp/t2/analysis/comp_20261119/predict_all301.py       # → comp_20261119/item_SETSEOOEPALL.npz
python exp/t2/analysis/comp_20261119/make_items_all.py       # → pool_20261108/items_m/SETSEOOEPALL.npz、items/SETSEOOEPALL_test.npz
#   對手辨識模型 b3 版也包成同格式（l＝6,000 題、l_test＝測試 800 題，題序同 exp/t2/test_20261104/q/questions.csv）：
python -c "import numpy as np, csv; P='exp/t2/analysis/pool_20261108/'; z=np.load('exp/t2/analysis/pid_20261110/item_D1r_E.npz'); \
q=[r['question_id'] for r in csv.DictReader(open('exp/t2/test_20261104/q/questions.csv', encoding='utf-8'))]; \
np.savez_compressed(P+'items_m/d1r_E.npz', l=z['l'], kind='add'); np.savez_compressed(P+'items/d1r_E_test.npz', l=z['l_test'], qids=np.array(q))"

# (3) 擴大資料 81.9 萬盤的 token（H200）
python exp/t2/analysis/mzse_20261120/build_full_ret.py       # 折內隔離版 R／OO → ret_full.npz
python exp/t2/analysis/mzse_20261120/build_full_xtok.py      # → /mnt/aicup/mzse/full/train_tokens_full.npz
python exp/t2/analysis/mzse_20261120/build_full_ret_dep.py   # 部署版 R／OO → /mnt/aicup/mzse/full/ret_full_dep.npz
#   把 train_tokens_full.npz、ret_full_dep.npz 放到 exp/t2/analysis/mzse_20261120/pulled/

# (4) 檢索 34 欄換部署版 → Set Transformer 五個種子 → 對手辨識模型 → 推論
python exp/t2/analysis/mzse_20261120/p16xl2.py assemble      # → pulled/train_tokens_full_dep.npz、pulled/xtok50_dep.npz
for s in 1 2 3 4 5; do
  (cd exp/t2/analysis/oppset_20261114 && OPPSET_OUT=../mzse_20261120/p16x_models python oppset_train.py --arms SET --seeds $s \
     --tag SEOOEPALLXD --tokens ../mzse_20261120/pulled/train_tokens_full_dep.npz --lr 1e-4 --width 64 --n20-sub 0.5)
done
python exp/t2/analysis/mzse_20261120/p16xl2.py fit --train exp/t2/analysis/mzse_20261120/pulled/xtok50_dep.npz --d1r-only   # → item_D1r_XD.npz
python exp/t2/analysis/mzse_20261120/p16xl2.py predict       # → item_SETSEOOEPALLXD.npz

# (5) 合併與測試集推論
python exp/t2/analysis/mzse_20261120/make_blend_sub.py p16items XD
python exp/t2/analysis/mzse_20261120/make_blend_sub.py p16deploy P16XDXD SETSEOOEPALLXD d1r_XD
#   內部呼叫 cvmerge_20261108/deploy.py --items d1r_XD,SETSEOOEPALLXD --name P16XDXD（融合權重與讓子偏移在評估集 6,000 題上擬合）
#   → exp/t2/analysis/cvmerge_20261108/deploy_P16XDXD/test_P16XDXD.parquet
```
`p16items` 把 6,000 題中「每盤讓子都 ≤1」的題（與測試題同題型）換成擴大資料版的輸出，其餘題沿用 (2) 的 b3 版；兩個模型的合併權重與偏置在這 6,000 題上擬合。

### 5.9 分支一：MiniZero＋題目層分類器（H200）

```bash
mkdir -p /mnt/aicup/mzo /mnt/aicup/mzse/eval
python exp/t2/analysis/hslse_20261114/hslse.py prep            # 每盤局面快取（/mnt/aicup/hslse）
python exp/t2/analysis/mzse_20261120/mzse.py prepm             # → /mnt/aicup/mzse/movenum.npz（每盤手數）
for side in own opp; do python exp/t2/analysis/mzse_20261120/mzse.py prepe --side $side; done   # 評估集快取 → /mnt/aicup/mzse/eval/；後續只讀其中的 hd.npy（各題 HD），局面快取沒有用到
#   先依 5.10 建立 /mnt/aicup/mzse/ret_b3.npy（make_sgf.py 與題目層分類器讀；eval/{hsl,ret,traj}_eval.npy 已在 5.8 (1) 建立）
python exp/t2/analysis/mzse_20261120/make_sgf.py             # b3 訓練／打分 SGF（含 TC〔目標方顏色〕、XF〔整局特徵〕標籤）→ /mnt/aicup/mzo/sgf_{A,B}、score_{own,opp}.sgf
python exp/t2/analysis/mzse_20261120/make_sgf_eval.py        # 評估 6,000 題＋測試 800 題的所有棋局 → eval_own.sgf、eval_opp.sgf
python exp/t2/analysis/mzse_20261120/build_ret_b3_dep.py     # 部署版對手檢索 → /mnt/aicup/mzse/ret_b3_dep.npy（需要 5.8 的 ret_full.npz、ret_full_dep.npz）
bash scripts/mzo_train.sh A        # A 半玩家：8,000 步 → dev Spearman 選檔（第 3,000 步）→ 打 B 半玩家的棋局（目標方＋對手方）
bash scripts/mzo_train.sh B        # B 半玩家：選到第 4,000 步 → 打 A 半玩家的棋局
#   選到的步數記在 /mnt/aicup/mzo/train_{A,B}/devsel.json 的 best_step。重新訓練若選到別的步數，下面的 --model 換成該步；
#   --tag 照舊用 v1A3000、v1B4000，因為 qhead_deploy5h.py 以這兩個檔名讀
cd /root/sebuild/se   # 或 SE_ROOT 指向的目錄；score_mzo.py 會自動切到該目錄
python <repo>/exp/t2/analysis/mzse_20261120/score_mzo.py score_eval --half A --dir /mnt/aicup/mzo/train_A   --model /mnt/aicup/mzo/train_A/model/weight_iter_3000.pkl   --tag v1A3000
python <repo>/exp/t2/analysis/mzse_20261120/score_mzo.py score_eval --half B --dir /mnt/aicup/mzo/train_B   --model /mnt/aicup/mzo/train_B/model/weight_iter_4000.pkl   --tag v1B4000
#   → /mnt/aicup/mzse/eval/evalscore_MZO_{v1A3000,v1B4000}.parquet
cd <repo>
R2_H_R34=iso python exp/t2/analysis/mzse_20261120/qhead_deploy5h.py
R2_H_R34=dep python exp/t2/analysis/mzse_20261120/qhead_deploy5h.py
#   → /mnt/aicup/mzse/eval/qhead_deploy5h_{iso,dep}_lp.npz（評估 6,000 題與測試 800 題的十級 log 機率）
python exp/t2/analysis/mzse_20261120/make_blend_sub.py topq <qhead_deploy5h_iso_lp.npz> lp_test test_qids exp/t2/analysis/mzse_20261120/deploy_MZOH5h/test_MZOH5h.parquet
python exp/t2/analysis/mzse_20261120/make_blend_sub.py topq <qhead_deploy5h_dep_lp.npz> lp_test test_qids exp/t2/analysis/mzse_20261120/deploy_MZOH5Dh/test_MZOH5Dh.parquet
```
`qhead_deploy5h.py` 是題目層分類器的完整程式（每盤向量、5 個種子的頭在 Train 側訓練、評估端推論）；它載入 `tsf_20261119/tsf.py`（5.7 的 Train 題目）
與 `mzse.py`（每盤特徵的共用函式）。`tl_h200.py` 是分支一與分支二共用的融合與評分函式，不讀任何資料檔。
當時的執行方式是一支部署腳本以字串替換串接四支研究程式；本程式庫把實際執行到的程式碼合成 `qhead_deploy5h.py` 這一支，邏輯與當時相同（以語法樹逐段比對確認，只刪掉不影響輸出的對照與檢查）。

### 5.10 沒有獨立程式的中間檔

下列檔案當時以一行指令從其他檔案切出，沒有寫成腳本；表中是它們的定義（「已核對」表示我們依此定義重算，與當時的檔案相同）。

| 檔案 | 定義 |
|---|---|
| `pid_20261110/meta.npz` | `moves.npz` 去掉 `pos`、`who`、`t_pos`、`t_who` 後的其餘欄位（指令見 5.5） |
| `pid_20261110/player_fold.npy` | 長度 8,007（`meta.npz` 的玩家數）。`train_oof.py` 第 241 行的玩家五折：預設參數下有題目池的 5,452 位玩家依編號排序，以 `np.random.default_rng(20261115).permutation(5452) % 5` 給折號，其餘玩家為 −1（已核對） |
| `tactic_20261115/train_keys.npz` | `hslse_20261114/games.parquet` 的 `source`、`row` 兩欄（已核對） |
| `oo_20261116/tok_gi.npy` | `train_keys.npz` 每盤的 (source, row) 在 `meta.npz`（`sources[src]`、`row`）中的列號（已核對） |
| `/mnt/aicup/mzse/ret_b3.npy` | `oo_20261116/iso_ef_oo3.npz` 中每盤取自己所屬折 `X{fold}` 的第 0～21、53～64 欄（34 欄）；折號 −1 的 845 盤全填 0（已核對） |
| `/mnt/aicup/mzse/eval/ret_eval.npy` | `eval_tokens_se_ooep_ALL.npz` 的 `Xc`、`Xv`、`Xt` 依序串接後的第 0～21、53～64 欄（已核對） |
| `/mnt/aicup/mzse/eval/hsl_eval.npy`、`traj_eval.npy` | 同上串接後的第 29～48 欄、第 65～87 欄（已核對） |
| `/mnt/aicup/mzse/full/s12_b12.npz` | 第 1、2 批 Train 棋局的 HumanSL 統計。鍵：`source`、`row`、`S12`（每盤 26 欄）＝目標方 12 種段位設定的平均 log 機率、對手方 12 種、ln(max(目標方手數, 1))、ln(max(對手方手數, 1))。12 種的順序為 15k、10k、7k、5k、3k、2k、1k、1d、2d、3d、4d、5d（與 `extract_full_hsl.py` 的 `PROF` 相同），由 5.2 的 C++ 抽取（9 種）與 `--tag p3`（2k、2d、4d）合併 |
| `oo_20261116/train_tokens_se_ooepR.npz` | 鍵 `X`：`train_tokens_se_ooep.npz` 的 `X`（65 欄）後接 4 欄＝69 欄。4 欄是 `kwr_train.parquet` 的 `r_win`、`r_lead`、`r_last` 以 Train 有效局的平均與標準差標準化、缺值補 0，再加缺值旗標（`kwr_20261117/tokens.py` 的 `block`） |
| `oo_20261116/eval_tokens_se_ooepR.npz` | 鍵 `Xc`、`Xv`、`Xt`：`eval_tokens_se_ooep.npz` 的同名陣列後接 `r_tokens_eval.npz` 的 `Rc`、`Rv`、`Rt`（4 欄，同上的標準化） |

### 5.11 最終融合與提交檔

```bash
python tools/ensemble_submit.py ensemble --task R2 --decode expected_score \
  --input exp/t2/analysis/mzse_20261120/deploy_MZOH5h/test_MZOH5h.parquet   --weight 0.25 \
  --input exp/t2/analysis/mzse_20261120/deploy_MZOH5Dh/test_MZOH5Dh.parquet --weight 0.25 \
  --input exp/t2/analysis/cvmerge_20261108/deploy_P16XDXD/test_P16XDXD.parquet --weight 0.5 \
  --out-dir <輸出目錄>
```
三個輸入檔就是 5.9、5.8 (5) 的輸出，程式庫已附上（見開頭「快速重現」）。輸出 `submission_rank.csv`（800 列）、`ensemble_manifest.json` 與格式檢查 `dry_run.json`。
期望得分解碼：答案＝argmax_k [P(k)＋e⁻¹(P(k−1)＋P(k+1))]。我們上傳檔的 SHA-256 為 `75a32f0c11feed57…`。

---

## 6. 重要模組的輸入輸出

| 模組 | 輸入 | 輸出 |
|---|---|---|
| `src/common/sgf_parser.py` | SGF 字串 | 手順、HD、尺寸等欄位 |
| `src/common/questions.py` | 切分後的棋局 | 官方題型（同一人同一色 N 盤） |
| `tools/dataset_audit.py` | 官方訓練集 | 稽核結果、依玩家切分（`assignments.csv`）、官方題型題目（`questions.csv`、`answer_key.jsonl`） |
| `src/t2_strength/r2_04_se.py` | 一半玩家的 Train 棋局（設定 `R2-04-oof-{A,B}.yaml`） | SE 網路 checkpoint；`oofse_20261106/score.py` 用它替另一半打分 → 每盤 SE 分數 |
| `src/t2_strength/r2_11_humansl.py` | 棋局、KataGo HumanSL | 每盤每種段位設定的雙方平均 log 機率 |
| `exp/t2/analysis/pid_20261110/train.py` | 雙方落子序列＋盤面感知特徵 | 玩家辨識編碼器（CosFace，5,606 類） |
| `exp/t2/analysis/kwr_20261117/extract.py`、`traj_20261119/extract_traj.py` | 棋局、KataGo 一般網路 | 每盤終局勝率與目數領先；每手勝率與目數損失的統計 |
| `exp/t2/analysis/oppset_20261114/oppset_train.py` | 逐盤 token（92 欄）、Train 側題目 | Set Transformer 權重（每個種子一個檔） |
| `exp/t2/analysis/mzse_20261120/p16xl2.py` | 擴大資料的 token、Set Transformer 權重 | 對手辨識模型與 Set Transformer 的十級 log 機率（評估 6,000 題＋測試 800 題，`item_*.npz`） |
| `exp/t2/analysis/oppset_20261114/oppset_lib.py` | token (B,L,92)、遮罩、對手嵌入 (B,L,256)、N one-hot | 十級 logits |
| `exp/t2/analysis/mzse_20261120/score_mzo.py` | SGF（含 TC／XF）、MiniZero checkpoint | 每盤目標方／對手方局面分數平均、標準差 |
| `exp/t2/analysis/mzse_20261120/qhead_deploy5h.py` | 每盤 157 欄向量、題目分組 | 十級 log 機率（HEAD_SR；評估 6,000 題＋測試 800 題） |
| `exp/t2/analysis/cvmerge_20261108/deploy.py` | 分支二兩個模型的十級 log 機率（評估 6,000 題＋測試 800 題）、讓子比例、執色 | 融合後的十級機率（測試 800 題） |
| `tools/ensemble_submit.py` | 多個十級機率檔與權重 | `submission_rank.csv`、manifest、格式檢查 |

---

## 7. 已知限制

- 腳本中有寫死的路徑與我們機器的分工（見第 4 節），在其他環境需要替換。
- GPU 訓練有非確定性（例如 `index_add` 反向），重訓的分數會有約 ±0.001～0.002 的差異；題目層分類器以 5 個種子平均降低這個雜訊。
- Validation／Calibration 的答案與 Holdout 沒有附上，可由第 5.1 節的指令從官方訓練集重建；我們訓練出的模型權重也沒有附上，需依第 5 節重新訓練（結果會有第 2 點所說的小幅差異）。
- 第 5.10 節的中間檔當時以一行指令產生，沒有獨立腳本，表中寫了定義。
- 標「H200」的步驟（KataGo 抽取、MiniZero 與編碼器訓練）需要 GPU 伺服器；分支一題目層分類器的訓練與評估端推論也在 H200 上執行，我們無法在筆電重跑驗證，只確認了程式內容與當時執行的版本相同（見第 5.9 節末段）。整理本程式庫時，這些程式只刪掉沒有執行到的函式、常數與 import，並改寫註解、命令列說明與錯誤訊息的文字；保留的程式碼以語法樹比對確認與當時相同。

## 8. 授權與引用

- 本程式庫以 GPL-3.0 授權（見 `LICENSE`），因為其中包含 rlglab/strength-estimator（GPL-3.0）的修改內容。
- 使用 KataGo 程式與網路時請遵守其授權並保留聲明；網路權重不附。
- Chen, C.-J., Shih, C.-C., & Wu, T.-R. (2025). Strength estimation and human-like strength adjustment in games. *ICLR 2025*.
- Wu, D. J. (2019). Accelerating self-play learning in Go. *arXiv:1902.10565*.
- 開發過程使用生成式 AI：Anthropic Claude Code 撰寫與執行程式，OpenAI Codex 審查程式，Google Antigravity（Gemini 4 Neon）檢查本程式庫的重現步驟與說明；整理本程式庫時刪除未用程式與改寫註解，也由 Claude Code 與 Codex 進行，經 Codex 與 Antigravity 審查，並以重跑結果驗證。是否採用、是否使用評估資料以及官方上傳，都由隊員決定並手動執行。
