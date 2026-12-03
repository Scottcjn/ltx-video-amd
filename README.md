# LTX-Video on AMD: RDNA4 + a ROCm-orphaned MI50, working together

Getting **LTX-Video 2B** running on a two-GPU AMD box — an **RX 9060 XT 16GB (gfx1200/RDNA4)** and an **Instinct MI50 16GB (gfx906)** — and making both cards earn their keep in one pipeline. Every number here is measured, and every output clip is checked for real pixels (see `scripts/pixgate.sh` — this matters, read on).

## TL;DR

- **RDNA4 (gfx1200)** runs LTX diffusion on current wheels (torch 2.9.1+rocm6.4). Works out of the box once you clear three setup walls (below).
- **MI50 (gfx906) is NOT dead** — modern wheels just dropped its kernels. An old wheel (torch 2.6.0+rocm6.1) still ships them: **3.24 TFLOPS fp32 / 7.87 TFLOPS fp16** measured.
- **The MI50 renders LTX — but only in FP32.** In fp16/bf16 it outputs **pure black frames with no error** (no bf16 hardware → NaN). Force fp32 and it renders correctly, slower.
- **Split pipeline win:** run T5 text-encoding on the MI50, diffusion on the RDNA4 → the 768×768×161 prod spec drops from **17.1GB (GTT spill) to 9.3GB** on the RDNA4. Same box, two torch generations, cooperating over localhost.
- **Two lanes add:** both cards render simultaneously with near-zero cross-talk.

## The three setup walls (each cost real hours)

**1. torch sees ZERO GPUs while rocm-smi looks perfectly healthy.**
`rocm-smi` reads sysfs; PyTorch needs `/dev/kfd`, which is group-gated. If your user isn't in `render`/`video`, torch silently sees nothing — no error.
```
sudo usermod -aG render,video $USER   # then re-login
```

**2. ComfyUI's requirements silently break your ROCm torch.**
`pip install -r requirements.txt` pulls a CUDA-ABI torchaudio over your ROCm install. Pin all three from the ROCm index first:
```
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/rocm6.4
```

**3. gfx906 aborts modern wheels.**
torch ≥2.5 ships no gfx906 Tensile kernels; the first real matmul aborts the process (not an exception — a hard abort). Give the MI50 its own venv with torch 2.6.0+rocm6.1.

## The gfx906 precision wall — the important part

LTX-Video 2B ships bf16. gfx906 has **no bf16 hardware**. What happens:

| Precision | Result |
|-----------|--------|
| bf16 (default) | **BLACK frames** — NaN, no error, `RENDER_OK` lies |
| fp16 (`--force-fp16`) | **BLACK frames** — overflow to NaN. A trap. |
| **fp32 (`--fp32-unet`)** | **Real, correct video** — slower, but valid |

**This is why `scripts/pixgate.sh` exists and why you should use it.** A render can complete all sampling steps, write a structurally valid mp4, and report success — while every pixel is black. The gate extracts a frame and checks brightness range (YMAX−YMIN ≥ 12); anything flat is a FAILED render, not a success. Wire it into every render path. We learned this the hard way.

## The video-VAE decode wall

On gfx906, LTX **sampling** scales fine (704×704×121, peak 12.7GB VRAM), but the **video-VAE decode segfaults** at 121 frames (CPU-vae, fp16-vae, and GPU tiled fp32-vae all die). 25- and 49-frame decodes succeed. So gfx906 solo is good for **short clips (≤~49 frames @704²)**; its most reliable role is **T5 encode in the split pipeline**.

## Measured results

See `RESULTS.md` for the full table. Highlights (all pixel-gated REAL):

| Config | RDNA4 (gfx1200) | MI50 (gfx906, fp32) |
|--------|-----------------|---------------------|
| 512×320×25f | 20s | 50s (1.41 it/s) |
| 704×704×49f | ~150s (121f) | 156s |
| 768×768×161f | 280s, **17.1GB (GTT spill)** | VAE segfaults >49f |
| 768×768×161f **split** (MI50 T5 + RDNA4 diffusion) | **290s, 9.3GB, no spill** | — |

Dual-lane (both cards at once): RDNA4 6.22 s/it dual vs 6.30 solo; MI50 1.45 it/s dual vs 1.41 solo — **near-zero cross-talk.** Combined throughput ≈ 24 clips/hr (RDNA4 @704×121) + 180 clips/hr (MI50 @512×320×25) from one tower.

## Files

- `scripts/pixgate.sh` — the render-verification gate. Use it on every render.
- `scripts/t5_server.py` — the MI50 T5 encode server for the split pipeline (loads t5xxl on gfx906, serves CONDITIONING over HTTP).
- `RESULTS.md` — full measured table.

## Related

An earlier project got two mismatched AMD cards cooperating on **LLM inference** via a Vulkan layer-split (`vulkan-matmul`). This repo is the video-diffusion sibling of the same idea: mismatched AMD silicon, made to cooperate.

*If you've got a gfx906 gathering dust because modern wheels dropped it — it has at least one good job left in it (and probably two).*
