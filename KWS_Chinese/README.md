# KWS_Chinese：中文語音指令韌體（B-L475E-IOT01A）

九句指令：調音模式、節拍模式、一起使用、快十拍、慢十拍、開始、停止、閉嘴、開聲音（「閉嘴」會關掉聲音；說「靜音」不會觸發）。

- 編譯：STM32CubeIDE 匯入本資料夾；或在 repo 根目錄執行 `tools/build_chinese_firmware.sh`（需 X-CUBE-AI 10.2.1，會重新轉換模型；第一次要先在 STM32CubeIDE 編譯一次，產生 `Debug/`）。
- 序列埠 115200：每次辨識印一行，另外每 2 秒印最高分、推論耗時。
- 接自己的功能：實作 `KWS_OnCommand(kws_cmd_t)`（預設只亮 LED 和印文字）。
- 調整靈敏度：`KWS/Inc/kws_config.h` 的 `KWS_THRESHOLD`、`KWS_HOLD_COUNTS`。
- 每次推論約 115 ms，每 128 ms 一次；RAM 約 70 KB、Flash 約 167 KB。
- 模型說明與限制：[`model/chinese_tcres8_hp300_3speakers_bizui`](../model/chinese_tcres8_hp300_3speakers_bizui/README.md)。
