# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is Meta's **Llama 2** reference implementation — a Python package for loading and running inference with Llama 2 language models (7B/13B/70B). The repository is deprecated in favor of Llama 3.1 repos but remains functional.

### Project structure

- `llama/` — Core library: `model.py` (Transformer architecture), `generation.py` (inference logic), `tokenizer.py` (SentencePiece wrapper)
- `example_chat_completion.py`, `example_text_completion.py` — Example inference scripts
- `setup.py` + `requirements.txt` — Package definition with deps: `torch`, `fairscale`, `fire`, `sentencepiece`

### Dependencies

Install in editable mode from the repo root: `pip install -e .`

### Running inference

Actual model inference requires:
1. **NVIDIA GPU with CUDA** — the code uses `torch.cuda`, NCCL backend, and half-precision GPU tensors
2. **Model weights** — must be downloaded from Meta (requires license approval) via `download.sh`
3. **`torchrun`** distributed launcher — see `README.md` "Quick Start" section for usage

Cloud Agent VMs do not have GPUs. Inference scripts cannot be run end-to-end in this environment. CPU-based component testing (ModelArgs, RMSNorm, precompute_freqs_cis, apply_rotary_emb, repeat_kv, sample_top_p) is the practical validation approach.

### Linting / type checking

No linter config is included in the repo. `pyright` can be used for type checking:
```
pyright llama/ example_chat_completion.py example_text_completion.py
```
All 16 reported errors are pre-existing upstream issues (TypedDict access patterns, sentencepiece stubs, torch.cuda.HalfTensor typing). These are not bugs — the code runs correctly at runtime.

### Testing

No test suite exists in this repository. Validate changes by:
1. Verifying all imports succeed: `python3 -c "from llama import Llama, Dialog, ModelArgs, Transformer, Tokenizer"`
2. Running CPU-compatible component tests (see setup verification above)
3. Running `pyright` for type checking
