# MiniMax-H3 on a Single A100 40G: 57s → 25.5s for a 15-Second Clip

> English (this page) · [中文](README.zh.md)

> Hardware: one A100-PCIE-40G (sm80), Ubuntu 22.04, driver 550 / CUDA 12.4, ComfyUI running MiniMax-H3
> (a ~33B audio-video joint model). 15 s / 362 frames / 448×256 / 4 steps:
> **57 s before, 25.5 s after (2.24×)**, with equivalent output (Laplacian variance 351 → 413, composition consistent frame by frame).
>
> This write-up covers exactly two things: **why it was slow**, and **how to get the speed back**.
> No weights, no server addresses, no credentials.
> The numbers are single-machine, single-run measurements, not a benchmark. Different GPU, ComfyUI version,
> or quantization format will give different results — trust your own acceptance test.

---

## 1. TL;DR: the 3× slowdown is not the GPU

| Decision | What happens if you get it wrong |
|---|---|
| **INT8 matmuls must run on the Triton backend** | Silent fallback to eager (materialized INT32 accumulators, blockwise FP32 rescale): **~3× slower**, 57 s instead of 25.5 s, **with no error at all** |
| **Weights must match the architecture**: sm80 needs int8 / int8_convrot | Grab an nvfp4 / awq / fp8 build and it either fails or crawls (FP4 is Blackwell-only) |
| **Driver version caps which attention kernels you can enable** | On a CUDA 12.4 driver, anything compiled against CUDA 12.8 dies with `CUDA driver version is insufficient` |

So "same GPU, same weights, 25 s yesterday and 57 s today" is entirely normal. The only difference is that flag.

### Check whether your ComfyUI is silently degrading too

```bash
# 1) inspect how the quant backend is chosen (line numbers differ by version; grep the keywords)
grep -rn "triton\|ck\|eager" /path/to/ComfyUI/comfy/quant_ops.py | head -40

# 2) the most reliable test is a stopwatch: same params, different seed, run twice
#    still ~57 s on the second run  -> Triton not active
#    ~25 s on the second run        -> active
```

---

## 2. Hardware and prerequisites

| Item | This setup | Notes |
|---|---|---|
| GPU | A100-PCIE-**40G** (sm80) | No NVENC; video is encoded on CPU (<2 s at 448×256) |
| Driver | 550.127.08 / CUDA 12.4 | Triton path only; the ck/attention kernels need 570+ |
| torch | 2.8.0+cu128 | Runs fine on a 550 driver (CUDA minor-version compatibility) |
| RAM | 62 GB | The 25 G text encoder streams through; 32 GB is tight |
| Disk | system disk ≥150 GB | The H3 set is 52 GiB. **This bites you more often than VRAM.** |

**Where the A100 sits**: no FP4, no NVENC — its ceiling is roughly 20–25 s per 15 s clip. A 5090 32G (FP4 + VSA)
is a different class for this workload (Comfy's public reference: a 15.08 s clip in 23.51 s). Tuning closes the gap;
it does not cross generations.

---

## 3. Weights: 5 files, exact byte counts

ComfyUI-style layout. The `_comfyui_bf16` suffix marks the Comfy-Org repackaged build.

| Path | Bytes | ≈ |
|---|---|---|
| `diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors` | 20,970,379,616 | 19.5 GiB |
| `text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | 27,141,342,152 | 25.3 GiB |
| `vae/minimax_h3_video_vae_fp16.safetensors` | 5,207,808,496 | 4.85 GiB |
| `vae/minimax_h3_audio_vae_fp32.safetensors` | 605,254,808 | 577 MiB |
| `loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | 1,956,193,000 | 1.82 GiB |
| **Total** | **55,880,978,072** | **52.0 GiB** |

⚠️ **The easiest mistake to make**: the official blueprint
(`blueprints/Image to Video (MiniMax H3).json`) points its text encoder at
**`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`** — the FP4 build for Blackwell.
On an A100 you must switch it to the **int8_convrot** file manually.

Verify:

```bash
python3 verify_models.py models/     # exact sizes + flags stray nvfp4/awq files
```

**Three things not worth doing** (all measured here)
- 4B text encoder + ClipProj: 71 s vs 56 s — **slower** (encoding was only ~2 s of the total), and 5.7 GB wasted
- More steps for quality: 2 steps is garbage (extra hands, melted faces, lost texture); 4 steps is the floor
- Higher resolution to go "faster": 3× the pixels (448×256 → 768×448) costs 4.5× the time — attention scales superlinearly

---

## 4. The key change: wire Triton into systemd

```bash
mkdir -p /etc/systemd/system/comfyui.service.d
cat > /etc/systemd/system/comfyui.service.d/triton.conf <<'EOF'
[Service]
# in a drop-in, ExecStart must be cleared before it can be overridden
ExecStart=
ExecStart=/path/to/venv/bin/python3 /path/to/ComfyUI/main.py --listen 127.0.0.1 --port 8188 --enable-triton-backend
Environment=TRITON_CACHE_DIR=/root/.triton/cache
EOF
systemctl daemon-reload && systemctl restart comfyui
```

Two details:
- **Put `TRITON_CACHE_DIR` on persistent storage** so compiled kernels are reused; otherwise every restart
  pays the compile cost again.
- To A/B the slow path: delete the drop-in and restart.

### If your driver is 570+, there is more to squeeze

Check which attention switches your ComfyUI version actually has (**flag names change between versions — do not copy blindly**):

```bash
python3 main.py --help | grep -iE 'attention|triton|vsa|sol'
```

Known relationships: `--enable-triton-backend` is the main win (the 2.24× above);
`--use-ck-attention` and the sol/int8 kernels crash on a CUDA 12.4 driver and only become usable with a newer one,
worth maybe another 15–20%.

---

## 5. Measurements (15 s / 362 frames / A100 40G)

| Resolution | Steps | Time |
|---|---|---|
| 448×256 | 4 | **25.5 s** (57 s before) |
| 448×256 | 8 | 47 s |
| 768×448 | 4 | 114 s |

- ~4 s per step plus ~10 s fixed overhead
- **The first generation after a restart takes ~65 s** (kernel compilation), then it settles
- Same params + same seed hits the cache and returns in ~1 s — change the seed when timing
- 15 s = **362 frames** (seconds × 24, snapped to `17k+5`); 5 s = 122 frames. Time and VRAM scale ~3×.

### Acceptance criterion
~65 s on the first run after a restart is normal. **≤26 s on the second run (new seed) means you are on the fast path.**
If both runs take ~57 s, Triton is not active.

---

## 6. Workflow parameters (so you don't waste a run)

- Nodes: `MiniMaxH3ImageToVideo` (clip / vae / first_frame / last_frame / prompt / width / height / length) → `CreateVideo` (fps 24) → `SaveVideo`
- `length` is **frames, not seconds**; the default is width 1344 / height 768 — on 40 GB a 15 s clip at that size takes 3–4 minutes
- Sampling: `res_multistep` + `simple` scheduler; 4–8 steps with the turbo LoRA, 20 steps without
- For speed: 448×256–512×288, 4 steps, auto size. Do not hand-set 1344×768 — that OOMs.

---

## 7. Pitfalls, most common first

1. Triton backend not enabled → 3× slower, no error (this is what the whole write-up is about)
2. Grabbing nvfp4/awq weights that sm80 cannot run
3. Forcing ck-attention on a 550 driver → `CUDA driver version is insufficient`
4. A few GB left on `/` → model load/save failures. **Disk is the more frequent bottleneck.**
5. ComfyUI holding all VRAM → other jobs on the same box OOM (check VRAM before submitting, queue them)
6. The 15 s tier costs ~3× VRAM and time; hand-setting a large size OOMs immediately
7. Cache hits when the seed repeats, so you think your optimization worked
8. Releasing the instance wipes the disk: pull your trained LoRAs and datasets back to your own machine regularly

---

## 8. About this write-up

- The numbers come from one tuning session on one A100 40G. **Not a benchmark** — please contradict them with your own.
- No model weights, no server addresses, no credentials.
- License note: MiniMax-H3's terms have **regional restrictions** (unavailable in some countries/regions).
  Check the license before redistributing weights.
- If you also got bitten by ComfyUI's quant ops on a CUDA 12.4 driver, please share your `quant_ops.py` version
  and timings so the criterion can be sharpened.
