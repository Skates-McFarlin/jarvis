# Deployment Runbook

## Qwen 3.5 9B Runtime Profile
The default local profile uses llama.cpp b12977 with Qwen3.5-9B-Q4_K_M.gguf at a 4,096-token context window, 1 parallel slot, FP16 K/V cache, and full GPU offload.
Fallback quantization is IQ4_XS when VRAM headroom drops below 900 MiB during desktop multitasking.

## Pre-Release Verification
Before tagging a desktop build, run the full unittest suite, verify cold-start latency under 3.0 seconds, and confirm peak VRAM stays under 7,200 MiB on RTX 4060 8 GB.
Never skip the offline cancellation test when changing HTTP streaming code.

## Rollback Procedure
If a runtime upgrade causes GPU offload regression or context truncation errors, pin back to b12977 and restore the previous `jarvis.toml` snapshot.
Keep the prior SQLite database backup in `.jarvis/backups/` for 14 days before cleanup.
