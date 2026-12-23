# 中文指令模型（目前使用的版本）

TC-ResNet8、int8、85,952 bytes。輸入 16 kHz、300 Hz 高通、1.5 秒、92×40 log-mel；輸出 10 類（`labels.json`）。

**和前一版（chat2）的差別**
- 只有「閉嘴」會關掉聲音；「靜音」改當成「不是指令」訓練，說了不會觸發。
- 多用約 14 分鐘現場環境音訓練。

**判斷規則不變**（`KWS_Chinese/KWS/Inc/kws_config.h`）：3 次平均過 0.95 → 等 0.512 秒取最高分指令 → 最近 8 次推論中要有足夠次數 > 0.9（閉嘴 6、開始 5、其他 4）→ 觸發後冷卻 2.8 秒。

**針對 3 位錄音者訓練，其他人的辨識率會低很多。** 其中兩位沒有錄過「調音模式、節拍模式、一起使用」。

## 電腦端測試（用錄音，不是真人對板子說話的結果）

6 次留出訓練合計，每句都由沒用過該句訓練的模型判斷；分母是測試次數，同一段錄音會被 2～3 個模型各測一次：

| | 前一版 | 這一版 |
| --- | ---: | ---: |
| 指令命中，原始錄音 | 179/198 | 176/198 |
| 指令命中，混入現場環境音 | 155/198 | 166/198 |
| 說「靜音」卻觸發（含混入環境音） | 31/42 | 0/42 |
| 現場環境音誤觸（8.4 分鐘 × 6 個模型） | 10 | 2 |
| 聊天＋環境音誤觸（公開對話錄音） | 19 | 7 |

原始錄音上，speaker1 的「停止」（15→12/18）和「開聲音」（18→15/18）比前一版差一點。
正式版用全部資料訓練，沒有另外的獨立命中率。

## 資料來源

自錄指令與環境音（不公開）、合成指令、[ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND)（CC BY-SA 4.0）、[ESC-50](https://github.com/karolpiczak/ESC-50)（CC BY-NC）、AISHELL-3、DSPSpeech-20 等。ESC-50 限非商業使用。

## 重新訓練

錄音在 `data/`，不在 GitHub，所以只有完整資料時才能重現。

```sh
.venv/bin/python training/train_chinese.py \
  --train-all \
  --ignore-jingyin \
  --small-session-repeat 12 \
  --ambient data/board/ambient/train \
  --ambient data/board/ambient/test \
  --ambient data/board/ambient/live_train \
  --ambient data/board/ambient/live_test \
  --speech-negatives data/external/ascend/train \
  --speech-negatives data/external/ascend/train1 \
  --esc50 data/esc50/ESC-50-master \
  --extra-data data/board/new_sessions/guest1_board2 \
  --extra-data data/board/new_sessions/speaker3_board1 \
  --out model/chinese_tcres8_hp300_3speakers_bizui \
  --arch tcres8 \
  --window-seconds 1.5 \
  --pool average_max \
  --pretrained model/v10_tcres8/kws_updown.keras \
  --shift-ms 250 \
  --highpass-hz 300 \
  --tts-locales zh_TW \
  --tts-pretrain-epochs 12 \
  --epochs 40 \
  --seed 1 \
  --pitch-range 0.9 1.12 \
  --tempo-range 0.85 1.2 \
  --synthetic-command-zip data/mandarin_command_audio_noisy_1950.zip \
  --extra-negatives data/external/dspspeech20_negatives/train_core \
  --extra-negatives data/external/aishell3_negatives/train \
  --extra-negative-repeat 4 \
  --once-negatives data/external/real_mandarin_negatives_100/train \
  --once-negatives data/external/music_context_negatives_320/train \
  --export-tflite
```
