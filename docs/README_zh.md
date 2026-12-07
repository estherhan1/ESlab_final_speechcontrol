# KWS Up/Down：用 X-CUBE-AI 做「up / down」語音辨識

在 B-L475E-IOT01A 上用板載麥克風聽語音，聽到 **up** 時數值 +1，聽到 **down** 時數值 -1。其他話語和背景噪音一律歸為 unknown / silence，數值不變。

這個專案建立在 `lab6_option/Mic_RTOS_Lab` 之上（Lab 6 原專案沒有改動），沿用它的 DFSDM 16 kHz 取樣和 512-sample circular DMA。

```
麥克風 -> DFSDM 16 kHz -> DMA 半滿 (256 samples, 每 16 ms)
   AudioTask : 256 samples -> 1 個 log-mel frame (40 維) -> 環形緩衝 [61][40] (= 最近 1 秒)
               同時記錄每個 frame 的能量，追蹤背景噪音
   KwsTask   : 每 4 個 frame (64 ms) -> 減平均 -> X-CUBE-AI 神經網路 (38 ms) -> [silence, unknown, up, down]
               -> 平均最近 3 次 -> 超過門檻 0.60
               -> 能量門檻：視窗內最大聲的部分要比背景噪音大 21 dB 以上
               -> kwsValue += 1 / -= 1，冷卻 1 秒，且分數掉回 0.40 以下才能再觸發
```

## 目前狀態

- 板子上跑的是 **v7** 模型：Speech Commands 訓練，再加上在這塊板子錄的背景噪音和使用者的 up / down / hello 等錄音。
- 7.5k 參數、353k MACs，int8；推論 38 ms，RAM 共 58 KB，Flash 共 110 KB。
- 從沒拿來訓練的錄音 `rec3` 測試：up 6/6、down 5/5、誤觸發 0。所有 hello（含 3 個沒拿來訓練的）都不再被當成 down。
- 使用方式：距離板子 10~30 cm、正常音量，**兩個字之間隔約 2 秒**（視窗是 1 秒，隔太近會漏掉）。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `KWS_UpDown/` | STM32CubeIDE 專案（已整合、已含 X-CUBE-AI 產生的 `network.*`） |
| `KWS_UpDown/KWS/Src/kws_features.c/.h` | 單片機端 log-mel（自帶 FFT），運算和 `training/features.py` 完全相同 |
| `KWS_UpDown/KWS/Src/kws_post.c/.h` | 平滑、門檻、能量門檻、冷卻、維護數值（純 C，電腦上也能跑） |
| `KWS_UpDown/KWS/Src/kws_app.c/.h` | 串接 DMA、特徵、X-CUBE-AI、RTOS 執行緒；`KWS_RECORD_MODE = 1（kws_config.h）` 時變成錄音模式 |
| `tools/host_test/` | 電腦上的驗證工具（見第 5 節） |
| `training/train_kws.py` | 訓練，輸出 `.tflite` |
| `training/record_board.py` | 從板子錄原始音訊（需要錄音韌體） |
| `model/kws_updown.tflite` | 目前使用的模型（= `model/v7_stream/`） |
| `model/KWS_UpDown_record.elf` | 錄音韌體 |
| `data/board/` | 板子錄音 rec1~rec4；`data/board_noise/`、`data/board_words/` 是從中切出的訓練片段 |

## 1. 編譯、燒錄、觀察

在 STM32CubeIDE 匯入 `kws_updown/KWS_UpDown/`（File → Import → Existing Projects into Workspace），Build 後按 Run。

或在終端機：

```bash
B="$(ls -d /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/*gnu-tools-for-stm32*/tools/bin | head -1)"
M="$(dirname $(find /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins -path '*make*' -name make -type f | head -1))"
PATH="$B:$M:$PATH" make -C KWS_UpDown/Debug -j8 all
P=$(find /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins -name STM32_Programmer_CLI -type f | head -1)
"$P" -c port=SWD mode=UR -w KWS_UpDown/Debug/KWS_UpDown.elf -v -rst
```

序列埠（115200）：`screen /dev/cu.usbmodem1203 115200`，離開按 Ctrl+A → K → y（**不離開的話其他程式無法使用序列埠**）。

```
[KWS] ready. Say "up" or "down". value=0
[KWS] UP   (p=82%, 45 dB)  value = 1   [infer 38296 us]
```

`p` 是模型信心，`dB` 是比背景噪音大多少。說 **up** 時 LED1（PA5）亮 0.8 秒，說 **down** 時 LED2（PB14）亮 0.8 秒（`kws_app.c` 的 `KWS_LED_ON_MS`）。Lab 6 原本用 LED2 顯示音量的程式已移除。Debug 時可把 `kwsValue`、`kwsInferUs` 加到 Live Expressions。

## 2. 調整

| 現象 | 修改 |
|---|---|
| 某個字常被誤判 | 照第 3 節錄下那個字，加進 `data/board_words/unknown_*`，重新訓練 |
| 安靜時誤觸發（dB 接近 21） | `kws_post.h` 的 `KWS_GATE_DB` 調到 24（使用者小聲說話約 25 dB，不建議再高） |
| 講別的話也會觸發 | `kws_app.c` 的 `KWS_THRESHOLD`（0.60）調高到 0.7 |
| 講了沒反應 | `KWS_THRESHOLD` 調低到 0.5，或靠近板子 |
| 一次說話被算兩次 | `kws_post.h` 的 `KWS_COOLDOWN` 調大（每 1 = 64 ms） |

## 3. 用自己的錄音改善模型

1. 燒錄音韌體：`"$P" -c port=SWD mode=UR -w model/KWS_UpDown_record.elf -v -rst`
2. 錄音（在 Terminal app 執行，照畫面提示說話）：
   ```bash
   .venv/bin/python training/record_board.py --guided --out data/board/recN.wav   # up / down / 其他字
   .venv/bin/python training/record_board.py --hello  --out data/board/recN.wav   # 容易誤判的字
   ```
3. 把片段切到 `data/board_words/`：`up/`、`down/`、`unknown/`（其他字），`unknown_hard/` + `unknown_stream/`（容易誤判的字；`unknown_stream` 是每 0.2 s 一個滑動視窗位置）。純噪音段放 `data/board_noise/`。
4. 訓練並用沒拿來訓練的錄音檢查：
   ```bash
   cd training && ../.venv/bin/python train_kws.py --data ../data/sc --out ../model/vN
   cd ../tools/host_test && ../../.venv/bin/python replay_wav.py ../../data/board/rec3.wav --model ../../model/vN/kws_updown.tflite
   ```
5. 換模型：複製到 `model/kws_updown.tflite`，用 stedgeai 產生程式碼（不必開 CubeMX），再編譯燒錄：
   ```bash
   E=~/STM32Cube/Repository/Packs/STMicroelectronics/X-CUBE-AI/10.2.1/Utilities/macarm/stedgeai
   "$E" generate --target stm32l4 --name network -m model/kws_updown.tflite --compression none --output /tmp/gen
   cp /tmp/gen/network* KWS_UpDown/X-CUBE-AI/App/
   ```

## 4. 開發過程中發現的問題

| 問題 | 原因 | 修正 |
|---|---|---|
| 推論 126 ms，跟不上 64 ms 的間隔 | 前幾層在 31×20 解析度上運算量太大 | 第一層後馬上 pooling，1.54M → 0.35M MACs，38 ms |
| 安靜時誤觸發 | 板子背景噪音（低頻很重）和資料集完全不同 | 訓練時混入板子錄的噪音（SNR 0~20 dB） |
| 其他字誤觸發、up 抓不到 | 模型沒聽過使用者的聲音和這顆麥克風 | 用使用者在板子上錄的字微調 |
| 只有噪音也觸發 | 微調後模型把板子噪音和 up 聯想在一起 | 加入能量門檻（比噪音大 21 dB 才算） |
| hello 被當成 down | 資料集沒有 hello；只加一個固定位置的片段不夠 | 加入 hello 在 1 秒視窗中每個滑動位置的片段 |
| 連續快速說話漏字 | 1 秒視窗 + 冷卻機制 | 使用時兩字隔約 2 秒 |

## 5. 電腦上的驗證工具

全部使用韌體的同一份 C 程式（特徵、判斷邏輯），只有神經網路改用 TFLite 執行。

| 工具 | 用途 |
|---|---|
| `check_features.py` | C 和 Python 特徵比對（最大誤差 ~1e-6） |
| `sim_stream.py` | 用資料集的字接成長音訊，模擬串流辨識 |
| `replay_wav.py` | 把板子錄音送進完整流程，列出每次偵測的時間、信心、dB |

```bash
cd tools/host_test
clang -O2 -o feat_dump feat_dump.c ../kws_features.c -lm   # 第一次使用前
```

## 6. 設計說明

- **hop = 256**：等於 DMA 半個 buffer，每次 DMA 中斷算一個 frame。
- **減平均**：log 域減掉整張圖的平均 = 除掉整體增益，不需要校正麥克風音量。
- **兩個 task**：推論放在低優先權的 KwsTask，AudioTask 隨時可搶佔，不會漏掉 DMA 資料。
- **能量門檻**：因為減平均會把音量資訊拿掉，模型分不出「很小聲的噪音」和「說話」，所以另外用 frame 能量判斷有沒有聲音。
