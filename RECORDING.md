# 簡單錄中文指令

在 repo 根目錄開啟 Terminal。錄音時看畫面提示，每次出現「說！」就說指定的句子。每句預設說 3 次；一句錄完後按 Enter 繼續下一句。

## 用電腦麥克風（最簡單）

需要 macOS、`ffmpeg` 和專案的 `.venv`。如果沒有 ffmpeg，先執行 `brew install ffmpeg`。第一次錄音時，允許 Terminal 使用麥克風。

```sh
.venv/bin/python training/record_simple.py --source computer --speaker speaker2 --session room1
```

如果選錯麥克風，先列出裝置，再把正確的音訊裝置編號填入 `--device`：

```sh
.venv/bin/python training/record_simple.py --list-devices
.venv/bin/python training/record_simple.py --source computer --speaker speaker2 --session room2 --device 1
```

## 用 STM32 板上的麥克風

先把 `model/KWS_UpDown_record.elf` 燒到板子；錄音韌體會透過 ST-LINK 序列埠傳送音訊。若已裝 STM32CubeIDE，可在 Terminal 執行：

```sh
programmer=$(find /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins -name STM32_Programmer_CLI -type f -print -quit)
"$programmer" -c port=SWD mode=UR -w model/KWS_UpDown_record.elf -v -rst
.venv/bin/python training/record_simple.py --source board --speaker speaker2 --session board1
```

如果自動找不到板子的序列埠，查 `ls /dev/cu.usbmodem*`，再加上 `--port /dev/cu.usbmodemXXXX`。錄音時請關閉 `screen`、序列埠監控器等會占用同一埠的程式。

## 少量錄音與檔案位置

只錄一個指令、每句說 2 次：

```sh
.venv/bin/python training/record_simple.py --source computer --speaker speaker2 --session quick1 --labels faster_10 --repeats 2
```

額外錄 30 秒非指令聲音，可在上述任一指令後加 `--negative-seconds 30`。這段可以是一般說話或環境聲，但不要說真正的控制指令。

錄完後會在 `data/recordings/<speaker>_<session>/` 看到 16 kHz WAV 與 `manifest_*.json`。每次錄新的一批請換 `--session`；腳本不會覆蓋舊資料。`data/` 已被 Git 忽略，錄音不會因為推程式碼而公開。若要拿新錄音評估模型，請把整個資料夾留著，並告訴我它的路徑；板子錄音與電腦錄音會分開比較。
