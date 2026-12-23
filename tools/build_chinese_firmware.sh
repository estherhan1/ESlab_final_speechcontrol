#!/bin/zsh
# Convert a TFLite model with X-CUBE-AI 10.2.1 and build KWS_Chinese/Debug/KWS_Chinese.elf
set -e
cd "$(dirname "$0")/.."
S=$(mktemp -d)
MODEL=${1:-model/chinese_tcres8_hp300_3speakers_bizui/music_commands.tflite}
echo n | ~/STM32Cube/Repository/Packs/STMicroelectronics/X-CUBE-AI/10.2.1/Utilities/macarm/stedgeai generate --target stm32l4 --name network -m $MODEL --compression none --output $S/gen --workspace $S/genw > $S/gen.log 2>&1 || { tail -20 $S/gen.log; exit 1; }
cp $S/gen/network*.[ch] $S/gen/network_generate_report.txt KWS_Chinese/X-CUBE-AI/App/
export PATH=$(dirname /Applications/STM32CubeIDE.app/Contents/Eclipse/plugins/*gnu-tools*/tools/bin/arm-none-eabi-gcc):$PATH
make -C KWS_Chinese/Debug -j2 all > $S/make.log 2>&1 || { grep -E "error|warning|Error" $S/make.log | head -20; exit 1; }
grep -E "warning" $S/make.log | head; arm-none-eabi-size KWS_Chinese/Debug/KWS_Chinese.elf
