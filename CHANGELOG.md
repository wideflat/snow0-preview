# Changelog

The code in this repository is versioned with git tags. The model weights on Hugging Face did not change between these versions.

## v0.2.1 (2026-12-18)

### Added

- README section "Using a robot other than the Franka in LIBERO": what the model expects (action scale and frame, cameras, rate), what to match on another robot, what is not covered, and a statement that the released weights have not been evaluated on any other robot. Documentation only; code and weights are unchanged.

## v0.2.0 (2026-12-14)

### Added

- `--policy.compile_model=true`: inference with `torch.compile` and CUDA Graphs (needs `compile_mode='reduce-overhead'`, the value saved with the released weights).
- `--policy.inference_dtype=bfloat16`: inference in bf16. `forward` (training) refuses it.
- README section "Faster inference (optional)" with measured times, memory and the success rate.
- `results/rerun_compile_bf16_040000/` and `results/paired/paired_s700_compile_bf16_vs_default.json`.

### Changed

- **`--policy.dtype` is now an error.** With the LeRobot commit of the evaluation image (`b9cb121c`), `v0.1.0` accepted `--policy.dtype=bfloat16` and did nothing: the weights stayed float32. Use `inference_dtype`.

### Compatibility

- With both new options at their defaults, the actions are the same as with `v0.1.0` (checked on CPU with the released weights: largest difference 0).
- **A checkpoint saved with `v0.2.0` cannot be read by `v0.1.0`:** its `config.json` contains `compile_model` and `inference_dtype`, and `v0.1.0` fails with `DecodingError`. The released weights are unchanged and load with both versions.

## v0.1.0 (2026-12-11)

First public release.
