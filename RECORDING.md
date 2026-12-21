# 簡單錄中文指令

在 repo 根目錄開啟 Terminal。錄音時看畫面提示，每次出現「說！」就說指定的句子。每句預設說 3 次；一句錄完後按 Enter 繼續下一句。

## 第一次使用：安裝 Python 環境

從 GitHub 新下載 repo 的人，需要先在 repo 根目錄執行一次。電腦錄音和板子錄音都需要這個環境；之後再錄不用重裝。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install numpy scipy pyserial
```

## 用電腦麥克風（最簡單）

目前支援 macOS。電腦錄音還需要 `ffmpeg`；板子錄音不需要。

```sh
brew install ffmpeg
```

第一次錄音時，允許 Terminal 使用麥克風。

```sh
.venv/bin/python training/record_simple.py --source computer --speaker speaker2 --session room1
```

如果選錯麥克風，先列出裝置，再把正確的音訊裝置編號填入 `--device`：

```sh
.venv/bin/python training/record_simple.py --list-devices
.venv/bin/python training/record_simple.py --source computer --speaker speaker2 --session room2 --device 1
```

## 用 STM32 板上的麥克風

先用 USB 接上板子，並把 `model/KWS_UpDown_record.elf` 燒進去；錄音韌體會透過 ST-LINK 序列埠傳送音訊。這一步需要已安裝 STM32CubeIDE 及其 Programmer。若已裝 STM32CubeIDE，可在 Terminal 執行：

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

錄完後會在 `data/recordings/<speaker>_<session>/` 看到 16 kHz WAV 與 `manifest_*.json`。旁邊也會自動產生 **`data/recordings/<speaker>_<session>.zip`**；請把這個 ZIP 上傳給收件者。每次錄新的一批請換 `--session`；腳本不會覆蓋舊資料。`data/` 已被 Git 忽略，錄音不會因為推程式碼而公開。

## 別人錄音後如何交給我

建議由收件者在 Dropbox 建立 **File Request／檔案請求**，把產生的上傳連結傳給錄音者。錄音者按連結，上傳剛才的 ZIP 即可；不需要 GitHub 帳號，也不需要接觸你的 repo。這個方式可收多人的檔案，並由收件者統一下載。請先告訴錄音者音檔將用於語音辨識模型訓練。

如果大家都有 Google 帳號，也可以用 Google 表單的「檔案上傳」題型收 ZIP；填答者必須登入 Google 帳號。收到 ZIP 後保留檔名與內部的 manifest，便能知道說話者代號、場次和每句指令的提示時間。板子錄音與電腦錄音應分開比較。
