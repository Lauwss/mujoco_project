#!/bin/bash
# 8 连接并行分段下载 torch cu124 wheel 并安装
set -e
URL="https://mirror.sjtu.edu.cn/pytorch-wheels/cu124/torch-2.6.0%2Bcu124-cp310-cp310-win_amd64.whl"
N=8
DIR="/d/mujoco_project/.torch_dl"
mkdir -p "$DIR"
rm -f "$DIR"/part_* "$DIR"/*.whl

SIZE=$(curl -sIL "$URL" | grep -i content-length | tail -1 | tr -d '\r' | awk '{print $2}')
echo "total size: $SIZE bytes"
if [ -z "$SIZE" ] || [ "$SIZE" -lt 1000000000 ]; then echo "BAD SIZE"; exit 1; fi

CHUNK=$((SIZE / N))
for i in $(seq 0 $((N - 1))); do
  START=$((i * CHUNK))
  if [ $i -eq $((N - 1)) ]; then END=$((SIZE - 1)); else END=$(((i + 1) * CHUNK - 1)); fi
  echo "part $i: ${START}-${END}"
  curl -sL --retry 4 --retry-delay 2 -r "${START}-${END}" -o "$DIR/part_$i" "$URL" &
done
wait

TOTAL=$(cat "$DIR"/part_* | wc -c)
echo "downloaded: $TOTAL bytes"
if [ "$TOTAL" -ne "$SIZE" ]; then echo "SIZE MISMATCH"; exit 1; fi

WHEEL="$DIR/torch-2.6.0+cu124-cp310-cp310-win_amd64.whl"
cat "$DIR"/part_* > "$WHEEL"
rm -f "$DIR"/part_*
echo "wheel assembled: $(ls -lh "$WHEEL" | awk '{print $5}')"

/d/miniconda3/envs/mujoco/python.exe -m pip install "$WHEEL" -i https://pypi.tuna.tsinghua.edu.cn/simple 2>&1 | grep -vE "already satisfied" | tail -5
echo "TORCH_INSTALL_DONE"
