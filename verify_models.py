#!/usr/bin/env python3
"""核对 MiniMax-H3 在 ComfyUI 里的 5 个权重文件是否完整、且是 int8 版（sm80 可用）。

用法:
    python3 verify_models.py [ComfyUI 的 models 目录]     # 默认 ./models
"""
import os
import sys

WANT = {
    "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors": 20_970_379_616,
    "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors": 27_141_342_152,
    "vae/minimax_h3_video_vae_fp16.safetensors": 5_207_808_496,
    "vae/minimax_h3_audio_vae_fp32.safetensors": 605_254_808,
    "loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors": 1_956_193_000,
}


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else "models"
    bad = 0
    total = 0
    for rel, expect in WANT.items():
        path = os.path.join(root, rel)
        try:
            size = os.path.getsize(path)
        except OSError:
            size = -1
        total += max(size, 0)
        ok = size == expect
        print(("OK  " if ok else "BAD ") + f"{rel}  {size} / {expect}")
        if not ok:
            bad += 1
    print(f"\n合计 {total} 字节（应为 55,880,978,072）")

    # 常见错配：拿到 Blackwell 的 FP4/AWQ 权重
    for root_dir, _dirs, files in os.walk(root):
        for f in files:
            if "nvfp4" in f.lower() or "awq" in f.lower():
                print(f"⚠️  {os.path.join(root_dir, f)} —— nvfp4/awq 权重在 sm80（A100）上用不了")

    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
