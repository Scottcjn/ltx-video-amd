# Measured Results — LTX-Video 2B on dual-AMD

Hardware: RX 9060 XT 16GB (gfx1200/RDNA4) + Instinct MI50 16GB (gfx906), one tower, 30GB system RAM.
Stack: Ubuntu 24.04.4, ROCm 6.3.3 (system), ComfyUI, LTX-Video 2B v0.9, t5xxl_fp8.
RDNA4 wheel: torch 2.9.1+rocm6.4. MI50 wheel: torch 2.6.0+rocm6.1 (last with gfx906 kernels).
All clips verified with pixgate.sh (brightness range ≥ 12). "BLACK" = completed but empty output.

## Compute (matmul microbench)
| Card | fp32 | fp16 |
|------|------|------|
| MI50 gfx906 | 3.24 TFLOPS | 7.87 TFLOPS |
| RX 9060 XT gfx1200 | ~3.9 TFLOPS fp32 | — |

## Render ladder (20 steps, LTX 2B)
| Config | Card | Precision | Wall | Peak VRAM | Pixel gate |
|--------|------|-----------|------|-----------|-----------|
| 512×320×25f | RDNA4 | fp16 | 20s | comfortable | REAL |
| 512×320×25f | MI50 | **bf16/fp16** | — | — | **BLACK** |
| 512×320×25f | MI50 | **fp32** | 50s (1.41 it/s) | — | REAL (range 210) |
| 704×704×121f | RDNA4 | fp16 | 150s | 9.7GB | REAL |
| 704×704×49f | MI50 | fp32 | 156s | — | REAL (range 235) |
| 704×704×121f | MI50 | fp32 | sampling OK (12.7GB) | — | **VAE decode segfaults** |
| 768×768×161f | RDNA4 | fp16 | 280s | **17.1GB (GTT spill)** | REAL |
| 768×768×161f **split** | MI50 T5 + RDNA4 | fp16 | 290s | **9.3GB (no spill)** | REAL (range 213) |

## Dual-lane (both cards simultaneously)
| Card / config | Solo | Dual | Slowdown |
|---------------|------|------|----------|
| RDNA4 704×704×121 | 6.30 s/it | 6.22 s/it | none |
| MI50 512×320×25 | 1.41 it/s | 1.45 it/s | none |

Combined throughput ≈ **24 clips/hr** (RDNA4 @704×121) + **180 clips/hr** (MI50 @512×320×25). Near-zero cross-talk; combined system RAM ~11GB.

## The boundary line (for the community record)
gfx906 executes LTX diffusion sampling correctly in fp32 (bf16/fp16 → silent NaN → black). The hard limit is the **video-VAE decode**, which segfaults above ~49 frames across all VAE modes. Net: gfx906 is a viable **short-clip solo renderer** and an excellent **T5-encode partner** in a split pipeline; it is not a drop-in long-clip diffusion card.
