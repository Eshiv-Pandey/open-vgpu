#!/usr/bin/env bash
# End-to-end Multi-Node Kubernetes Resilience, Eviction, Drain, DaemonSet Restart &
# Clean Helm Upgrade/Rollback Verification Suite on a real 3-node Kind cluster (K8s 1.32 + DRA).
set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-open-vgpu-resilience}"
NAMESPACE="${NAMESPACE:-open-vgpu-system}"
WORKLOAD_NS="${WORKLOAD_NS:-open-vgpu-e2e}"
IMAGE_TAG="${IMAGE_TAG:-open-vgpu-k8s-plugin:ci-resilience}"
KIND_NODE_IMAGE="${KIND_NODE_IMAGE:-kindest/node:v1.32.2}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

log() { printf '\n[open-vgpu-k8s-e2e] %s\n' "$*"; }

cleanup() {
  local rc=$?
  if [[ "$rc" -ne 0 ]]; then
    log "FAILURE DETECTED (rc=$rc) — collecting cluster diagnostics"
    kubectl get nodes -o wide 2>/dev/null || true
    kubectl get pods -A -o wide 2>/dev/null || true
    kubectl get events -A --sort-by=.lastTimestamp 2>/dev/null | tail -n 40 || true
    kubectl -n "$NAMESPACE" logs -l app.kubernetes.io/name=open-vgpu --all-containers --tail=100 2>/dev/null || true
  fi
  if [[ "${KEEP_CLUSTER:-false}" != "true" ]]; then
    log "Deleting Kind cluster $CLUSTER_NAME"
    kind delete cluster --name "$CLUSTER_NAME" >/dev/null 2>&1 || true
  fi
  exit "$rc"
}
trap cleanup EXIT

for bin in docker kind kubectl helm; do
  command -v "$bin" >/dev/null 2>&1 || { echo "missing required tool: $bin" >&2; exit 1; }
done

log "1. Building production open-vgpu-k8s-plugin OCI image (with real libopenvgpu.so)"
docker build -f "$ROOT_DIR/integrations/k8s-device-plugin/Dockerfile" --target k8s-plugin -t "$IMAGE_TAG" "$ROOT_DIR"
docker pull debian:bookworm-slim >/dev/null

log "2. Booting 3-node Kind cluster ($CLUSTER_NAME: 1 control-plane + 2 workers, K8s 1.32 DRA enabled)"
kind delete cluster --name "$CLUSTER_NAME" >/dev/null 2>&1 || true
TMP_CFG="$(mktemp)"
cat > "$TMP_CFG" <<'YAML'
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
featureGates:
  DynamicResourceAllocation: true
runtimeConfig:
  "resource.k8s.io/v1beta1": "true"
nodes:
  - role: control-plane
  - role: worker
  - role: worker
YAML
kind create cluster --name "$CLUSTER_NAME" --image "$KIND_NODE_IMAGE" --config "$TMP_CFG" --wait 180s
rm -f "$TMP_CFG"

kind load docker-image "$IMAGE_TAG" --name "$CLUSTER_NAME"
kind load docker-image debian:bookworm-slim --name "$CLUSTER_NAME"

WORKERS=($(kubectl get nodes --selector='!node-role.kubernetes.io/control-plane' -o jsonpath='{.items[*].metadata.name}'))
if [[ "${#WORKERS[@]}" -lt 2 ]]; then
  echo "ERROR: expected at least 2 worker nodes, got ${#WORKERS[@]}" >&2
  exit 1
fi
WORKER1="${WORKERS[0]}"
WORKER2="${WORKERS[1]}"
log "Discovered Kind workers: $WORKER1, $WORKER2"

log "3. Staging test-only synthetic nvidia-smi & character device nodes inside ephemeral Kind workers"
for idx in 0 1; do
  w="${WORKERS[$idx]}"
  docker exec -i "$w" sh -s -- "$w" <<'EOS'
set -eu
node="$1"
mkdir -p /var/lib/open-vgpu-ci
printf '#!/bin/sh
echo "0, GPU-ci-%s-0, NVIDIA H100 80GB HBM3, 81920"
' "$node" > /var/lib/open-vgpu-ci/nvidia-smi
chmod 0755 /var/lib/open-vgpu-ci/nvidia-smi
for dev in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
  [ -e "$dev" ] || mknod -m 666 "$dev" c 1 3
done
EOS
  kubectl label node "$w" open-vgpu.ai/gpu-node=true --overwrite
done

wait_allocatable() {
  local node="$1"
  local want="$2"
  local deadline=$((SECONDS + 90))
  while (( SECONDS < deadline )); do
    local got
    got="$(kubectl get node "$node" -o jsonpath='{.status.allocatable.open-vgpu\.ai/gpu}' 2>/dev/null || true)"
    if [[ "$got" == "$want" ]]; then
      return 0
    fi
    sleep 2
  done
  echo "ERROR: node $node allocatable open-vgpu.ai/gpu expected '$want', got '$got'" >&2
  return 1
}

VALUES_FILE="$(mktemp)"
cat > "$VALUES_FILE" <<YAML
image:
  registry: ""
  repository: open-vgpu-k8s-plugin
  tag: ci-resilience
  pullPolicy: Never
slicesPerGPU: 4
reserveHeadroomMB: 1024
minReadySeconds: 2
podDisruptionBudget:
  enabled: true
  maxUnavailable: 1
metrics:
  enabled: true
  port: 9402
nodeSelector:
  open-vgpu.ai/gpu-node: "true"
cleanup:
  enabled: true
  nodeNames:
    - "$WORKER1"
    - "$WORKER2"
extraVolumes:
  - name: ci-nvidia-smi
    hostPath:
      path: /var/lib/open-vgpu-ci/nvidia-smi
      type: File
extraVolumeMounts:
  - name: ci-nvidia-smi
    mountPath: /usr/local/bin/nvidia-smi
    readOnly: true
YAML

log "4. Helm install v1 (slicesPerGPU=4, PDB, metrics, cleanup hook)"
helm install open-vgpu "$ROOT_DIR/charts/open-vgpu" \
  --namespace "$NAMESPACE" --create-namespace \
  -f "$VALUES_FILE" --wait --timeout 180s

kubectl -n "$NAMESPACE" rollout status daemonset/open-vgpu-device-plugin --timeout=120s
kubectl -n "$NAMESPACE" get pdb open-vgpu-device-plugin
for w in "$WORKER1" "$WORKER2"; do
  docker exec "$w" test -f /opt/open-vgpu/lib/libopenvgpu.so
  wait_allocatable "$w" "4"
done
log "Verified: both workers staged libopenvgpu.so and advertised open-vgpu.ai/gpu=4"

log "5. Multi-node pod scheduling, real LD_PRELOAD injection, priority preemption & eviction"
kubectl create namespace "$WORKLOAD_NS"
kubectl apply -f - <<YAML
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: open-vgpu-low
value: 100
globalDefault: false
preemptionPolicy: PreemptLowerPriority
---
apiVersion: scheduling.k8s.io/v1
kind: PriorityClass
metadata:
  name: open-vgpu-high
value: 100000
globalDefault: false
preemptionPolicy: PreemptLowerPriority
---
apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: vllm-tenant-pdb
  namespace: $WORKLOAD_NS
spec:
  minAvailable: 1
  selector:
    matchLabels:
      app: vllm-tenant
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-tenant
  namespace: $WORKLOAD_NS
spec:
  replicas: 2
  selector:
    matchLabels:
      app: vllm-tenant
  template:
    metadata:
      labels:
        app: vllm-tenant
    spec:
      priorityClassName: open-vgpu-high
      terminationGracePeriodSeconds: 2
      affinity:
        podAntiAffinity:
          preferredDuringSchedulingIgnoredDuringExecution:
            - weight: 100
              podAffinityTerm:
                labelSelector:
                  matchLabels:
                    app: vllm-tenant
                topologyKey: kubernetes.io/hostname
      containers:
        - name: worker
          image: debian:bookworm-slim
          imagePullPolicy: Never
          command: ["/bin/sh", "-c", "env > /tmp/vgpu.env.tmp && mv /tmp/vgpu.env.tmp /tmp/vgpu.env && sleep 3600"]
          resources:
            limits:
              open-vgpu.ai/gpu: "1"
YAML

kubectl -n "$WORKLOAD_NS" rollout status deployment/vllm-tenant --timeout=120s
TENANT_NODES="$(kubectl -n "$WORKLOAD_NS" get pods -l app=vllm-tenant -o jsonpath='{.items[*].spec.nodeName}')"
log "vllm-tenant pods scheduled across nodes: $TENANT_NODES"
FIRST_POD="$(kubectl -n "$WORKLOAD_NS" get pods -l app=vllm-tenant -o jsonpath='{.items[0].metadata.name}')"
POD_ENV="$(kubectl -n "$WORKLOAD_NS" exec "$FIRST_POD" -- sh -ec 'for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s /tmp/vgpu.env ] && break; sleep 0.2; done; cat /tmp/vgpu.env')"
grep -q "LD_PRELOAD=/opt/open-vgpu/lib/libopenvgpu.so" <<<"$POD_ENV"
grep -q "VGPU_MEM_LIMIT_MB=20224" <<<"$POD_ENV"
grep -q "VGPU_SHARED=/dev/shm/open-vgpu-" <<<"$POD_ENV"
kubectl -n "$WORKLOAD_NS" exec "$FIRST_POD" -- test -r /opt/open-vgpu/lib/libopenvgpu.so
log "Verified: real Kubelet DevicePlugin injected LD_PRELOAD, VGPU_MEM_LIMIT_MB=20224 & VGPU_SHARED"

# Saturate all remaining free slices on WORKER1 with low-priority batch pods, then preempt with a 2-slice high-priority pod!
USED_ON_W1="$(kubectl -n "$WORKLOAD_NS" get pods -l app=vllm-tenant --field-selector "spec.nodeName=$WORKER1" --no-headers | wc -l | tr -d ' ')"
FREE_ON_W1=$((4 - USED_ON_W1))
log "WORKER1 currently hosts $USED_ON_W1 vllm-tenant pod(s); saturating remaining $FREE_ON_W1 slice(s) with low-priority batch pods"
for i in $(seq 1 "$FREE_ON_W1"); do
  kubectl apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata:
  name: batch-low-$i
  namespace: $WORKLOAD_NS
  labels:
    tier: batch-low
spec:
  priorityClassName: open-vgpu-low
  terminationGracePeriodSeconds: 1
  nodeSelector:
    kubernetes.io/hostname: $WORKER1
  containers:
    - name: batch
      image: debian:bookworm-slim
      imagePullPolicy: Never
      command: ["/bin/sh", "-c", "sleep 3600"]
      resources:
        limits:
          open-vgpu.ai/gpu: "1"
YAML
done
kubectl -n "$WORKLOAD_NS" wait --for=condition=Ready pod -l tier=batch-low --timeout=90s

kubectl apply -f - <<YAML
apiVersion: v1
kind: Pod
metadata:
  name: interactive-preemptor
  namespace: $WORKLOAD_NS
spec:
  priorityClassName: open-vgpu-high
  terminationGracePeriodSeconds: 1
  nodeSelector:
    kubernetes.io/hostname: $WORKER1
  containers:
    - name: interactive
      image: debian:bookworm-slim
      imagePullPolicy: Never
      command: ["/bin/sh", "-c", "env > /tmp/preempt.env.tmp && mv /tmp/preempt.env.tmp /tmp/preempt.env && sleep 3600"]
      resources:
        limits:
          open-vgpu.ai/gpu: "2"
YAML
kubectl -n "$WORKLOAD_NS" wait --for=condition=Ready pod/interactive-preemptor --timeout=90s
kubectl -n "$WORKLOAD_NS" exec interactive-preemptor -- sh -ec 'for _ in 1 2 3 4 5 6 7 8 9 10; do [ -s /tmp/preempt.env ] && break; sleep 0.2; done; grep -q "VGPU_MEM_LIMIT_MB=40448" /tmp/preempt.env'
log "Verified: Kubernetes priority preemption evicted low-priority pods and admitted 2-slice high-priority pod (40448 MiB)"

kubectl -n "$WORKLOAD_NS" delete pod -l tier=batch-low --ignore-not-found --wait=true
kubectl -n "$WORKLOAD_NS" delete pod interactive-preemptor --ignore-not-found --wait=true

log "6. Node drain ($WORKER1) & DaemonSet restart resilience ($WORKER2)"
kubectl drain "$WORKER1" --ignore-daemonsets --delete-emptydir-data --force --timeout=120s
kubectl -n "$WORKLOAD_NS" rollout status deployment/vllm-tenant --timeout=120s
REMAINING_ON_W1="$(kubectl -n "$WORKLOAD_NS" get pods -l app=vllm-tenant --field-selector "spec.nodeName=$WORKER1" --no-headers | wc -l | tr -d ' ')"
if [[ "$REMAINING_ON_W1" != "0" ]]; then
  echo "ERROR: $REMAINING_ON_W1 workload pod(s) remained on drained node $WORKER1" >&2
  exit 1
fi
READY_REPS="$(kubectl -n "$WORKLOAD_NS" get deployment vllm-tenant -o jsonpath='{.status.readyReplicas}')"
if [[ "$READY_REPS" -lt 2 ]]; then
  echo "ERROR: expected 2 ready replicas after drain migration onto $WORKER2, got $READY_REPS" >&2
  exit 1
fi
log "Verified: node drain migrated workloads onto $WORKER2 with 0 pods left on $WORKER1 and PDB intact"

DS_POD_W2="$(kubectl -n "$NAMESPACE" get pods -l app.kubernetes.io/name=open-vgpu --field-selector "spec.nodeName=$WORKER2" -o jsonpath='{.items[0].metadata.name}')"
kubectl -n "$NAMESPACE" delete pod "$DS_POD_W2" --wait=true
kubectl -n "$NAMESPACE" rollout status daemonset/open-vgpu-device-plugin --timeout=120s
wait_allocatable "$WORKER2" "4"
log "Verified: DaemonSet pod restart on $WORKER2 recovered & re-registered cleanly with kubelet"

kubectl uncordon "$WORKER1"
wait_allocatable "$WORKER1" "4"

log "7. Helm upgrade (v1 -> v2 with webhook + DRA DeviceClass + slicesPerGPU=8) & clean helm rollback (v2 -> v1)"
helm upgrade open-vgpu "$ROOT_DIR/charts/open-vgpu" \
  --namespace "$NAMESPACE" \
  -f "$VALUES_FILE" \
  --set slicesPerGPU=8 \
  --set webhook.enabled=true \
  --set webhook.failurePolicy=Ignore \
  --set webhook.tlsSecretName="" \
  --set dra.enabled=true \
  --wait --timeout 180s

kubectl get mutatingwebhookconfiguration open-vgpu-mutating-webhook >/dev/null
kubectl -n "$NAMESPACE" get service open-vgpu-webhook >/dev/null
kubectl get deviceclass gpu.open-vgpu.ai >/dev/null
wait_allocatable "$WORKER1" "8"
wait_allocatable "$WORKER2" "8"
log "Verified: Helm v2 upgrade active (webhook, DRA DeviceClass, slicesPerGPU=8)"

helm rollback open-vgpu 1 --namespace "$NAMESPACE" --wait --timeout 180s
kubectl -n "$NAMESPACE" rollout status daemonset/open-vgpu-device-plugin --timeout=120s
wait_allocatable "$WORKER1" "4"
wait_allocatable "$WORKER2" "4"

# Assert ZERO orphaned CRDs, DRA DeviceClasses/ResourceSlices, webhooks, or webhook services!
if kubectl get mutatingwebhookconfiguration open-vgpu-mutating-webhook >/dev/null 2>&1; then
  echo "ERROR: orphaned MutatingWebhookConfiguration survived helm rollback" >&2; exit 1
fi
if kubectl -n "$NAMESPACE" get service open-vgpu-webhook >/dev/null 2>&1; then
  echo "ERROR: orphaned webhook Service survived helm rollback" >&2; exit 1
fi
if kubectl get deviceclass gpu.open-vgpu.ai >/dev/null 2>&1; then
  echo "ERROR: orphaned DRA DeviceClass survived helm rollback" >&2; exit 1
fi
DRA_SLICES="$((kubectl get resourceslices -o jsonpath='{range .items[?(@.spec.driver=="gpu.open-vgpu.ai")]}{.metadata.name}{"\n"}{end}' 2>/dev/null || true) | sed '/^$/d' | wc -l | tr -d ' ')"
if [[ "$DRA_SLICES" != "0" ]]; then
  echo "ERROR: $DRA_SLICES orphaned DRA ResourceSlice(s) survived helm rollback" >&2; exit 1
fi
OVG_CRDS="$((kubectl get crd -o name 2>/dev/null || true) | { grep -i open-vgpu || true; } | wc -l | tr -d ' ')"
if [[ "$OVG_CRDS" != "0" ]]; then
  echo "ERROR: $OVG_CRDS orphaned open-vgpu CRD(s) found" >&2; exit 1
fi
log "Verified: clean helm rollback left ZERO orphaned webhooks, DRA classes/slices, or CRDs"

log "8. Clean helm uninstall & zero orphaned host LD_PRELOAD / SHM artifacts"
kubectl delete namespace "$WORKLOAD_NS" --wait=true --timeout=120s
kubectl delete priorityclass open-vgpu-low open-vgpu-high --ignore-not-found

# Plant simulated stale SHM artifacts on both workers to prove post-delete cleanup removes them too!
for w in "$WORKER1" "$WORKER2"; do
  docker exec "$w" sh -ec 'echo stale > /dev/shm/open-vgpu-ci-stale.shm'
done

helm uninstall open-vgpu --namespace "$NAMESPACE" --wait --timeout 180s
rm -f "$VALUES_FILE"

for w in "$WORKER1" "$WORKER2"; do
  if docker exec "$w" test -e /opt/open-vgpu/lib/libopenvgpu.so; then
    echo "ERROR: orphaned /opt/open-vgpu/lib/libopenvgpu.so remained on $w after helm uninstall" >&2
    exit 1
  fi
  STALE_COUNT="$(docker exec "$w" sh -c 'ls -1 /dev/shm/open-vgpu-*.shm 2>/dev/null | wc -l' | tr -d ' ')"
  if [[ "$STALE_COUNT" != "0" ]]; then
    echo "ERROR: $STALE_COUNT stale /dev/shm/open-vgpu-*.shm file(s) remained on $w" >&2
    exit 1
  fi
done
REMAINING_OBJ="$((kubectl -n "$NAMESPACE" get daemonset,pdb,service,job,pod --no-headers 2>/dev/null || true) | wc -l | tr -d ' ')"
if [[ "$REMAINING_OBJ" != "0" ]]; then
  echo "ERROR: $REMAINING_OBJ orphaned K8s object(s) remained in $NAMESPACE after helm uninstall" >&2
  exit 1
fi

log "ALL MULTI-NODE KUBERNETES RESILIENCE, DRAIN, DAEMONSET RESTART & CLEAN ROLLBACK CHECKS PASSED"
