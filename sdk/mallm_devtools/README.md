# `mallm-devtools` Standalone Zero-Dependency SDK (`v2.1.0`)

A pure Python (`>=3.10`, **zero external runtime dependencies**) developer tools SDK for inference engineering, speculative decoding design, anti-reward-hacking benchmarking, and same-host-stratified campaign ledgers. Runs cleanly inside any `vLLM 0.34.0`, `vLLM 0.35.0+`, or bare CPU container without importing `torch`, `torch_npu`, or `vllm`.

## Install in Any Container (Editable, Zero Network/Deps)

```bash
pip install --no-build-isolation --no-deps -e sdk/mallm_devtools
mallm --version
mallm selftest
```

## Onboard Any New Model in `<35` Lines of JSON

```bash
mallm profiles load sdk/mallm_devtools/profiles/example_hybrid_model.json
# Or auto-load on startup via environment variable:
export MALLM_PROFILE_PATHS=/path/to/my_model_profile.json
mallm profiles list
```

## Same-Host Experiment Campaign Ledger & Pareto Frontier

```bash
mallm campaign record --ledger campaign.jsonl --arm-id o5_dual_apc \
  --host-profile 320vcpu_a3_910c --image-ref quay.io/ascend/vllm-ascend@sha256:e0f475377da43058 \
  --topology 3P+1D --workload 16k_shared --tok-s-per-die 287.50 --tpot-ms 27.83 --mme-score 2198.46
mallm campaign frontier --ledger campaign.jsonl --host-profile 320vcpu_a3_910c --workload 16k_shared
mallm campaign export-md --ledger campaign.jsonl --host-profile 320vcpu_a3_910c
```
