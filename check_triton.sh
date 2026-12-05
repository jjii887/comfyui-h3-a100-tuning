#!/usr/bin/env bash
# 判定 ComfyUI 的 INT8 量化算子到底走没走 Triton 后端。
# 用法: ./check_triton.sh [ComfyUI 目录]   默认 /root/comfyui
set -uo pipefail
CU="${1:-/root/comfyui}"

echo "== 1. 启动参数里有没有 --enable-triton-backend =="
if systemctl cat comfyui 2>/dev/null | grep -q -- '--enable-triton-backend'; then
  echo "OK   systemd 里已开"
else
  echo "WARN systemd 没看到该参数（可能用的是别的启动方式）"
  systemctl cat comfyui 2>/dev/null | grep -E '^ExecStart' || true
fi

echo
echo "== 2. quant_ops.py 里 torch 版本的判断逻辑 =="
Q="$CU/comfy/quant_ops.py"
if [ -f "$Q" ]; then
  grep -nE 'torch\.__version__|cu13|triton|eager' "$Q" | head -30
else
  echo "找不到 $Q（路径不对？）"
fi

echo
echo "== 3. 最可靠的判据：计时 =="
cat <<'EOF'
同参数、换种子跑两次「448×256 / 4 步 / 15 秒」：
  第一次 ~65 s  = 正常（编译 Triton 内核）
  第二次 ≤26 s  = Triton 已生效
  第二次 ~57 s  = 静默降级到 eager，回去检查第 1 项
EOF
