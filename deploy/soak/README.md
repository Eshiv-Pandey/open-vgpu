# Multi-Tenant vLLM / SGLang Enterprise Soak & Acceptance Harness

Verify concurrent multi-tenant LLM serving isolation on shared NVIDIA GPUs under `open-vgpu` fractional VRAM/SM quotas:

1. **Interactive tenant (`vllm-interactive` / `sglang-interactive`):** low-latency streaming chat completions with strict p99 TTFT/ITL and `PodDisruptionBudget` protection.
2. **Batch tenant (`vllm-batch` / `sglang-batch`):** sustained token-throughput streaming completions.
3. **Adversarial tenant (`vllm-adversarial` / `sglang-adversarial`):** oversized OOM allocation pressure + mid-stream client aborts verifying 100% fault containment and zero cross-tenant blast radius.

## Deterministic CI Validation (No GPU Required)

```bash
python3 scripts/soak/run_multitenant_soak.py \
  --mode mock \
  --engine vllm \
  --duration-sec 6 \
  --out-json soak-acceptance-report.json \
  --out-md soak-acceptance-report.md

python3 scripts/soak/run_multitenant_soak.py --verify-report soak-acceptance-report.json
```

## Live NVIDIA Kubernetes Cluster Acceptance

```bash
# Deploy multi-tenant vLLM slices (or sglang-multitenant-deployment.yaml)
kubectl apply -f deploy/soak/vllm-multitenant-deployment.yaml

# Optional: create HMAC signing key secret for signed enterprise acceptance reports
kubectl -n open-vgpu-soak create secret generic open-vgpu-report-signing-key \
  --from-literal=signing.key="$(openssl rand -hex 32)"

# Run the acceptance soak Job
kubectl apply -f deploy/soak/soak-harness-job.yaml
kubectl -n open-vgpu-soak logs -f job/open-vgpu-multitenant-soak
```
