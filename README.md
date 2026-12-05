# 单卡 A100 40G 跑 MiniMax-H3：把 15 秒视频从 57 秒压到 25.5 秒

> 中文（本页） · [English](README.en.md)

> 一台 A100-PCIE-40G（sm80）、Ubuntu 22.04、驱动 550 / CUDA 12.4，用 ComfyUI 跑 MiniMax-H3（33B 级音视频联合模型），
> 15 秒 / 362 帧 / 448×256 / 4 步：**优化前 57 s，优化后 25.5 s（2.24×）**，画质等价（拉普拉斯方差 351 → 413，构图逐帧一致）。
>
> 本文只讲两件事：**为什么慢**、**怎么把它拧回来**。不含权重、不含任何账号信息。
> 数据是单机单次实测记录，不是基准测试；换卡、换 ComfyUI 版本、换量化格式都可能不同，请以自己机器的验收数字为准。

---

## 1. 结论先行：慢 3 倍不是显卡的问题

| 决定项 | 错了的后果 |
|---|---|
| **量化算子必须走 Triton 后端** | 静默退化到 eager（物化 INT32 累加器 + 分块 FP32 重缩放），**慢约 3 倍**，57 s 而不是 25.5 s，**不报任何错** |
| **权重要匹配显卡**：sm80 只能用 int8/int8_convrot | 拿到 nvfp4 / awq / fp8 版：跑不动或极慢（FP4 是 Blackwell 才有的） |
| **驱动版本决定能开哪些 attention 内核** | 驱动只到 CUDA 12.4 时，按 CUDA 12.8 编译的 ck 内核一跑就 `CUDA driver version is insufficient` |

所以「同一张卡、同一套权重，昨天 25 秒今天 57 秒」是完全正常的——差的只是那个 flag。

### 自查：你的 ComfyUI 是不是也在静默降级

```bash
# 1) 看源码里 quant 后端的选择逻辑（不同版本行号不同，搜关键字）
grep -rn "triton\|ck\|eager" /path/to/ComfyUI/comfy/quant_ops.py | head -40

# 2) 最可靠的判据是计时：同参数换种子跑两次
#    第二次仍 ~57 s → Triton 没生效；~25 s → 生效了
```

---

## 2. 硬件与前置条件

| 项 | 本次环境 | 说明 |
|---|---|---|
| 显卡 | A100-PCIE-**40G**（sm80） | 无 NVENC，视频靠 CPU 编码（448×256 下影响 <2 s） |
| 驱动 | 550.127.08 / CUDA 12.4 | 只能跑 Triton 路线的上限；想开 ck 系列要 570+ |
| torch | 2.8.0+cu128 | 驱动 550 上能跑（CUDA minor version 兼容） |
| 内存 | 62 GB | 编码器 25G 要流式过一遍，32G 会比较紧张 |
| 磁盘 | 系统盘要 ≥150G | H3 五件套 52 GiB；这一项比显存更容易成为瓶颈 |

**关于 A100 的定位**：它没有 FP4、没有 NVENC，天花板就在 20–25 s/15 秒片。同样负载下 5090 32G（FP4 + VSA）是另一个量级——官方公开基准 15.08 秒片子 23.51 s。调参能追平，追不过代际。

---

## 3. 模型：5 个文件、精确字节数

ComfyUI 的 huggingface 式目录结构（文件名要和下表一致，压缩包里 `_comfyui_bf16` 后缀的是 Comfy-Org 重打包版）：

| 目录 / 文件 | 字节数 | ≈ |
|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20,970,379,616 | 19.5 GiB |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27,141,342,152 | 25.3 GiB |
| `vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | 4.85 GiB |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | 577 MiB |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1,956,193,000 | 1.82 GiB |
| **合计** | **55,880,978,072** | **52.0 GiB** |

⚠️ **最容易踩的一步**：官方 blueprint（`blueprints/Image to Video (MiniMax H3).json`）里编码器默认指向 **`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`**——那是给 Blackwell 的 FP4 版。A100 必须手动换成 **int8_convrot** 那份。

下完核对：

```bash
python3 - <<'PY'
import os
want={'diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors':20970379616,
 'text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors':27141342152,
 'vae/minimax_h3_video_vae_fp16.safetensors':5207808496,
 'vae/minimax_h3_audio_vae_fp32.safetensors':605254808,
 'loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors':1956193000}
for f,n in want.items():
    p='models/'+f
    s=os.path.getsize(p) if os.path.exists(p) else -1
    print('OK ' if s==n else 'BAD', f, s,'/',n)
PY
```

**别浪费时间的三件事**（都踩过）
- 4B 小编码器 + ClipProj：71 s vs 56 s，**更慢**（编码器只占 2 秒），白占 5.7G
- 更多步数换质量：2 步是废稿（多手/融脸/纹理全丢），4 步是底线
- 换更大分辨率求「快」：像素翻 3 倍（448×256→768×448）时间翻 4.5 倍，注意力量级超线性

---

## 4. 关键配置：把 Triton 焊进 systemd

```bash
mkdir -p /etc/systemd/system/comfyui.service.d
cat > /etc/systemd/system/comfyui.service.d/triton.conf <<'EOF'
[Service]
# drop-in 里覆盖 ExecStart 必须先清空，否则 systemd 会忽略新的
ExecStart=
ExecStart=/path/to/venv/bin/python3 /path/to/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --enable-triton-backend
Environment=TRITON_CACHE_DIR=/root/.triton/cache
EOF
systemctl daemon-reload && systemctl restart comfyui
```

两个细节：
- **`TRITON_CACHE_DIR` 放持久盘**，编译过的内核能复用，否则每次重启白等一次编译
- 想回慢速路径做 A/B：删掉这个 drop-in 重启即可

### 如果驱动是 570+，可以继续压

先看这个 ComfyUI 版本支持哪些 attention 开关（**不同版本 flag 名不同，别照抄**）：

```bash
python3 main.py --help | grep -iE 'attention|triton|vsa|sol'
```

已知关系：`--enable-triton-backend` 是提速主力（就是那 2.24×）；`--use-ck-attention` 及 sol/int8 系列内核在 CUDA 12.4 驱动上必崩，驱动够新才有机会，期望再快 15–20%。

---

## 5. 实测数据（15 秒 / 362 帧 / A100 40G）

| 分辨率 | 步数 | 耗时 |
|---|---|---|
| 448×256 | 4 | **25.5 s**（优化前 57 s） |
| 448×256 | 8 | 47 s |
| 768×448 | 4 | 114 s |

- 每步约 4 s + 固定开销约 10 s
- **重启后第一次约 65 s**（编译内核），之后正常
- 同参数同种子会命中缓存返回 ~1 s，测速必须换种子
- 15 秒 = **362 帧**（秒数 ×24 再吸附到 `17k+5`），5 秒 = 122 帧，显存与时间约 3 倍

### 验收标准
重启后第一次 ~65 s 属正常；**第二次（换种子）≤26 s 才算真的回到了快路径**。两次都 57 s → Triton 没生效。

---

## 6. 工作流的几个参数（避免白跑）

- 节点：`MiniMaxH3ImageToVideo`（clip / vae / first_frame / last_frame / prompt / width / height / length）→ `CreateVideo`（fps 24）→ `SaveVideo`
- `length` 是**帧数**不是秒；默认 width 1344 / height 768，这个尺寸在 40G 上一条 15 秒要 3–4 分钟
- 采样：`res_multistep` + `simple` 调度；开 turbo LoRA 走 4–8 步，不开走 20 步
- 想快：448×256～512×288 + 4 步 + 自动尺寸；别手拉 1344×768，容易 OOM

---

## 7. 常见坑（按发生率排序）

1. Triton 后端没开 → 慢 3 倍且无报错（本文主要就是讲这个）
2. 拿到 nvfp4/awq 权重，sm80 用不了
3. 驱动 550 硬开 ck-attention → `CUDA driver version is insufficient`
4. `/` 只剩几 G 时模型加载/存盘失败 —— **磁盘比显存更常是瓶颈**
5. ComfyUI 占满显存 → 同机其它任务 CUDA OOM（提交前查显存、排队）
6. 15 秒档显存时间约 3 倍，手拉大尺寸直接 OOM
7. 同种子命中缓存，误以为「优化生效了」
8. 关机即失盘：自训 LoRA 和数据集要定期拉回本地

---

## 8. 关于本文

- 数据来自一台 A100 40G 上的一次调优记录，**不是基准测试**；欢迎用你自己的数字反驳。
- 不包含模型权重、不包含任何服务器地址或凭证。
- 合规提示：MiniMax-H3 的许可有**地区限制**（部分国家/地区不可用），二次分发权重前请自行核对许可条款。
- 如果你也在 CUDA 12.4 的驱动上被 ComfyUI 的量化算子坑到，欢迎贴出你的 `quant_ops.py` 版本和计时，一起把这个判据做得更准。
