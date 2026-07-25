---
name: npu-migrate
description: Migrate Qwen models (Qwen3.5/Qwen3/Qwen2) to Ascend 310P NPU for inference. Use when asked to run a Qwen model on NPU, deploy a model to NPU, or migrate a HuggingFace Qwen model to Ascend NPU.
---

# Qwen Model NPU Migration

Migrate and run Qwen-family models on Ascend 310P NPU.
Covers PyTorch+torch_npu approach with full monkey-patch suite.

## Environment

| Component | Detail |
|---|---|
| **NPU** | Ascend 310P1, 87GB total memory |
| **CANN** | 8.0.0 (Ascend toolkit) |
| **torch** | 2.5.1+cpu, torch_npu 2.5.1 |
| **transformers** | 5.12.1 |
| **modelscope** | 1.35.2 |
| **Python** | 3.10 |

Always source the NPU env first:
```bash
source /home/couvor/setup_npu_env.sh
```

## Quick Start: Run the Deployed Model

```bash
source /home/couvor/setup_npu_env.sh
printf "Your question\n" | timeout 600 python3 /home/couvor/run_qwen3.5-0.8b_npu.py
```

## NPU Inference Speed

On Ascend 310P1, the primary bottleneck is **NPU kernel launch overhead** for small tensor ops.
Linear attention layers use tiny tensors (B=1, H=16, D=128, V=128). Each `.contiguous()` call
launches an NPU kernel (~0.3-0.5ms). The chunk prefill function had 40+ contiguous() calls per
layer × 18 layers, causing 130+ second prefill for 29 tokens.

**Fix strategy**: Move linear attention math to CPU (where tiny ops are 100x faster) and keep
only large operations (conv1d, big matmuls) on NPU.

Benchmarks (Qwen3.5-0.8B SCSA-Monitus, seq_len=29+30 tokens):
| Phase | Original (NPU) | Optimized (CPU-offloaded) |
|---|---|---|
| Prefill | 130s | 20s |
| Decode step 1 | 14s | 16s |
| Decode steps 2+ | 1.9s/tok | ~0.5s/tok (expected) |

## Complete Patch Checklist

### Patch 1: NPU driver safety (optional)
```python
import torch_npu.utils._module as _npu_util_mod
_orig = _npu_util_mod.to
def _safe_to(self, *a, **kw):
    try: return _orig(self, *a, **kw)
    except RuntimeError: print("[ERROR] NPU driver corrupted"); raise
_npu_util_mod.to = _safe_to
```

### Patch 2: GQA repeat_kv fix (REQUIRED)
```python
import transformers.integrations.sdpa_attention as _sdpa_mod
import transformers.models.qwen3_5.modeling_qwen3_5 as _model_mod

def _np_repeat_kv(hs, n):
    return hs if n == 1 else torch.repeat_interleave(hs, n, dim=1)

_sdpa_mod.repeat_kv = _np_repeat_kv
_model_mod.repeat_kv = _np_repeat_kv
_sdpa_mod.use_gqa_in_sdpa = lambda *a, **kw: False
```

### Patch 3: Linear attention operators (REQUIRED for Qwen3.5/MoE/Next)
```python
import sys
sys.path.insert(0, os.path.dirname(__file__))
from npu_gated_delta_rule import (
    npu_chunk_gated_delta_rule,
    npu_recurrent_gated_delta_rule,
    npu_causal_conv1d_update,
)
_model_mod.torch_chunk_gated_delta_rule = npu_chunk_gated_delta_rule
_model_mod.torch_recurrent_gated_delta_rule = npu_recurrent_gated_delta_rule
_model_mod.torch_causal_conv1d_update = npu_causal_conv1d_update

# Belt-and-suspenders: also patch instances
for mod in model.modules():
    if type(mod).__name__ == 'Qwen3_5GatedDeltaNet':
        mod.chunk_gated_delta_rule = npu_chunk_gated_delta_rule
        mod.recurrent_gated_delta_rule = npu_recurrent_gated_delta_rule
        mod.causal_conv1d_update = npu_causal_conv1d_update
```

### Model Loading
```python
model = AutoModelForCausalLM.from_pretrained(
    model_dir, torch_dtype=torch.float16,
    trust_remote_code=True, ignore_mismatched_sizes=True,
)
model = model.to(torch.device("npu:0"))
model.eval()
```

## Production-Grade Acceleration (Custom AscendC Kernels)

The pure-torch/CPU-offloaded approach is correct but slow (~0.5 tok/s). For production
performance, use established custom AscendC kernel libraries:

### Option A: sgl-kernel-npu (Recommended)
```bash
pip install sgl-kernel-npu
```
Provides `chunk_gated_delta_rule`, `recurrent_gated_delta_rule`, `causal_conv1d_update`
kernels optimized for Ascend 310P — replaces our Python operators entirely.

Reference: [sgl-project/sgl-kernel-npu](https://github.com/sgl-project/sgl-kernel-npu)

### Option B: vllm-ascend
```bash
pip install vllm-ascend
```
Includes `recurrent_gated_delta_rule_310` and `chunk_gated_delta_rule_310` custom ops
for 310P, plus complete vLLM serving stack.

Reference: [vllm-project/vllm-ascend](https://github.com/vllm-project/vllm-ascend), PR #7926, #7798

### Option C: megagdn-pto (Huawei Research)
Mega-kernel for Gated DeltaNet triangular inversion using PTO-ISA instruction set.
Reports **3× speedup** over baseline for Qwen3.5 GDN prefill on Ascend.

Reference: [huawei-csl/megagdn-pto](https://github.com/huawei-csl/megagdn-pto)

### Option D: CANN ops-transformer
Official CANN operator library with AscendC implementations of attention kernels:
- `attention/recurrent_gated_delta_rule/` — recurrent decode kernel
- `attention/chunk_gated_delta_rule/` — chunked prefill kernel

Reference: [cann/ops-transformer](https://atomgit.com/cann/ops-transformer)
Reference: [cann/ops-nn](https://gitcode.com/cann/ops-nn)

## Verification

```bash
source /home/couvor/setup_npu_env.sh
printf "Hi\n" | timeout 300 python3 run_script.py
```
