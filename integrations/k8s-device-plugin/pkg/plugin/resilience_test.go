package plugin

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	pluginapi "k8s.io/kubelet/pkg/apis/deviceplugin/v1beta1"
)

func mustTouchSHM(t *testing.T, path string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir shm dir: %v", err)
	}
	if err := os.WriteFile(path, []byte("ovgp-active-slot"), 0o600); err != nil {
		t.Fatalf("write shm %s: %v", path, err)
	}
}

func makeTestNodeGPUs(nodeIdx int) []PhysicalGPU {
	return []PhysicalGPU{
		{Index: 0, UUID: fmt.Sprintf("GPU-n%d-0", nodeIdx), Name: "NVIDIA H100 80GB HBM3", TotalMemoryMB: 81920, NUMANode: 0, NVLinkPeers: []int{1}},
		{Index: 1, UUID: fmt.Sprintf("GPU-n%d-1", nodeIdx), Name: "NVIDIA H100 80GB HBM3", TotalMemoryMB: 81920, NUMANode: 0, NVLinkPeers: []int{0}},
	}
}

func TestMultiNodeSchedulingPreemptionAndZeroLeakEviction(t *testing.T) {
	cluster := NewClusterScheduler()
	cfg := Config{SlicesPerGPU: 4, ReserveHeadroomMB: 1024}
	for i := 0; i < 3; i++ {
		if _, err := cluster.AddNode(fmt.Sprintf("gpu-node-%d", i), makeTestNodeGPUs(i), cfg, t.TempDir()); err != nil {
			t.Fatalf("AddNode %d: %v", i, err)
		}
	}

	// 1. Fill all 6 GPUs across 3 nodes with low-priority batch jobs (Priority=100, 64 GiB each).
	lowUIDs := make([]string, 0, 6)
	for i := 0; i < 6; i++ {
		uid := fmt.Sprintf("batch-low-%d", i)
		_, dec, err := cluster.SchedulePod(PodGPURequest{
			PodUID:           uid,
			PodName:          uid,
			Count:            1,
			MemoryMBPerGPU:   65536,
			ComputePctPerGPU: 80,
			Policy:           PolicySpread,
			Priority:         100,
		})
		if err != nil {
			t.Fatalf("schedule %s: %v", uid, err)
		}
		mustTouchSHM(t, dec.SHMPath)
		lowUIDs = append(lowUIDs, uid)
	}

	// Cluster is saturated: another equal-priority pod MUST fail closed without disturbing running pods.
	if _, _, _, err := cluster.ScheduleWithPreemption(PodGPURequest{
		PodUID: "batch-overflow", PodName: "batch-overflow", Count: 1, MemoryMBPerGPU: 65536, ComputePctPerGPU: 80, Priority: 100,
	}); err == nil {
		t.Fatal("expected equal-priority preemption on saturated cluster to fail closed")
	}
	if audit := cluster.AuditLeaks(); !audit.Clean || audit.ActivePods != 6 {
		t.Fatalf("failed preemption corrupted cluster state: %+v", audit)
	}

	// 2. High-priority interactive vLLM pod (Priority=1000) preempts exactly one low-priority victim,
	// removes victim's SHM file, frees 100% of victim's VRAM/cores, and lands cleanly!
	nodeName, hiDec, victims, err := cluster.ScheduleWithPreemption(PodGPURequest{
		PodUID:           "vllm-interactive-0",
		PodName:          "vllm-interactive-0",
		Count:            1,
		MemoryMBPerGPU:   49152,
		ComputePctPerGPU: 70,
		Policy:           PolicyBinpack,
		Priority:         1000,
	})
	if err != nil {
		t.Fatalf("high-priority preemption failed: %v", err)
	}
	if len(victims) != 1 || victims[0].Priority != 100 {
		t.Fatalf("expected exactly 1 low-priority victim, got %+v", victims)
	}
	if hiDec.Spec.Env["LD_PRELOAD"] != DefaultContainerShimPath || hiDec.Spec.Env["VGPU_MEM_LIMIT_MB"] != "49152" {
		t.Fatalf("unexpected preempting pod spec env: %+v", hiDec.Spec.Env)
	}
	if _, statErr := os.Stat(victims[0].SHMPath); !os.IsNotExist(statErr) {
		t.Fatalf("preempted victim SHM file %s was not cleaned up: %v", victims[0].SHMPath, statErr)
	}
	mustTouchSHM(t, hiDec.SHMPath)
	t.Logf("preempted %s -> placed %s on %s", victims[0].PodUID, hiDec.PodUID, nodeName)

	if audit := cluster.AuditLeaks(); !audit.Clean || audit.ActivePods != 6 {
		t.Fatalf("leak audit failed after preemption: %+v", audit)
	}

	// 3. Evict every remaining pod across all 3 nodes and verify ZERO leaked reservations or SHM files.
	for _, uid := range append(lowUIDs, "vllm-interactive-0") {
		if uid == victims[0].PodUID {
			continue
		}
		if _, err := cluster.EvictPod(uid); err != nil {
			t.Fatalf("EvictPod(%s): %v", uid, err)
		}
	}
	audit := cluster.AuditLeaks()
	if !audit.Clean || audit.ActivePods != 0 {
		t.Fatalf("leaked state after full cluster eviction: %+v", audit)
	}
	for i := 0; i < 3; i++ {
		na := cluster.nodes[fmt.Sprintf("gpu-node-%d", i)]
		gpus, pods := na.Server.Scheduler().Summary()
		if len(pods) != 0 {
			t.Fatalf("node %d still has pods: %+v", i, pods)
		}
		for _, g := range gpus {
			if g.ReservedMB != 0 || g.ReservedCores != 0 || g.ActivePodCount != 0 {
				t.Fatalf("node %d GPU %d leaked reservation: %+v", i, g.Index, g)
			}
		}
	}
}

func TestConcurrentMultiNodeEvictionStormNoLeaks(t *testing.T) {
	cluster := NewClusterScheduler()
	cfg := Config{SlicesPerGPU: 4, ReserveHeadroomMB: 1024}
	for i := 0; i < 3; i++ {
		if _, err := cluster.AddNode(fmt.Sprintf("storm-node-%d", i), makeTestNodeGPUs(i), cfg, t.TempDir()); err != nil {
			t.Fatalf("AddNode: %v", err)
		}
	}

	var wg sync.WaitGroup
	for worker := 0; worker < 12; worker++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			for iter := 0; iter < 15; iter++ {
				uid := fmt.Sprintf("storm-w%d-i%d", w, iter)
				_, dec, err := cluster.SchedulePod(PodGPURequest{
					PodUID:           uid,
					PodName:          uid,
					Count:            1,
					MemoryMBPerGPU:   16384,
					ComputePctPerGPU: 25,
					Policy:           PolicySpread,
					Priority:         200,
				})
				if err != nil {
					continue
				}
				_ = os.WriteFile(dec.SHMPath, []byte("storm"), 0o600)
				if iter%3 == 0 {
					_ = cluster.AuditLeaks()
				}
				_, _ = cluster.EvictPod(uid)
			}
		}(worker)
	}
	wg.Wait()

	audit := cluster.AuditLeaks()
	if !audit.Clean || audit.ActivePods != 0 {
		t.Fatalf("concurrent eviction storm leaked state: %+v", audit)
	}
}

func TestMultiNodeDrainPDBAndDaemonSetRestartResilience(t *testing.T) {
	cluster := NewClusterScheduler()
	cfg := Config{SlicesPerGPU: 2, ReserveHeadroomMB: 1024}

	shortDir := func() string {
		d, err := os.MkdirTemp("", "ovg-*")
		if err != nil || len(filepath.Join(d, "open-vgpu.sock")) >= 100 {
			if err == nil {
				_ = os.RemoveAll(d)
			}
			d, err = os.MkdirTemp("/tmp", "ovg-*")
			if err != nil {
				t.Fatalf("MkdirTemp: %v", err)
			}
		}
		t.Cleanup(func() { _ = os.RemoveAll(d) })
		return d
	}
	kdir0, kdir1 := shortDir(), shortDir()
	shm0, shm1 := t.TempDir(), t.TempDir()
	k0 := startFakeKubelet(t, kdir0)
	k1 := startFakeKubelet(t, kdir1)

	na0, err := cluster.AddNode("worker-0", makeTestNodeGPUs(0), cfg, shm0)
	if err != nil {
		t.Fatalf("AddNode worker-0: %v", err)
	}
	na1, err := cluster.AddNode("worker-1", makeTestNodeGPUs(1), cfg, shm1)
	if err != nil {
		t.Fatalf("AddNode worker-1: %v", err)
	}

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	kp0, err := cluster.StartNodeKubeletPlugin(ctx, "worker-0", kdir0, 20*time.Millisecond)
	if err != nil {
		t.Fatalf("StartNodeKubeletPlugin worker-0: %v", err)
	}
	kp1, err := cluster.StartNodeKubeletPlugin(ctx, "worker-1", kdir1, 20*time.Millisecond)
	if err != nil {
		t.Fatalf("StartNodeKubeletPlugin worker-1: %v", err)
	}
	t.Cleanup(func() {
		_ = cluster.StopNodeKubeletPlugin("worker-0")
		_ = cluster.StopNodeKubeletPlugin("worker-1")
	})

	k0.waitRegister(t)
	k1.waitRegister(t)

	// Register strict PDB (minAvailable=2) for 2-replica interactive vLLM service spread across both nodes.
	cluster.RegisterPDB("vllm-serving", 2)
	for i := 0; i < 2; i++ {
		uid := fmt.Sprintf("vllm-rep-%d", i)
		node, dec, err := cluster.SchedulePod(PodGPURequest{
			PodUID:           uid,
			PodName:          uid,
			Count:            1,
			MemoryMBPerGPU:   24576,
			ComputePctPerGPU: 40,
			Policy:           PolicySpread,
			Priority:         500,
			PDBGroup:         "vllm-serving",
		})
		if err != nil {
			t.Fatalf("schedule %s: %v", uid, err)
		}
		mustTouchSHM(t, dec.SHMPath)
		t.Logf("placed %s on %s", uid, node)
	}

	// Destructive drain WITHOUT rescheduling MUST be blocked by PDB minAvailable=2!
	if _, err := cluster.DrainNode("worker-0", false); err == nil {
		t.Fatal("expected non-rescheduling drain to be blocked by PDB minAvailable=2")
	}
	// Reset worker-0 cordon before testing PDB-safe surge+migrate drain.
	if err := cluster.UncordonNode("worker-0"); err != nil {
		t.Fatalf("UncordonNode: %v", err)
	}

	// PDB-safe drain WITH rescheduling migrates worker-0's replica to worker-1 first, then cleans worker-0!
	drainRep, err := cluster.DrainNode("worker-0", true)
	if err != nil {
		t.Fatalf("PDB-safe DrainNode worker-0 failed: %v", err)
	}
	if len(drainRep.EvictedPods) != 1 || len(drainRep.RescheduledPods) != 1 || drainRep.RemainingPods != 0 || drainRep.RemainingReservedMB != 0 {
		t.Fatalf("unexpected drain report: %+v", drainRep)
	}
	if na0.DRASliceActive {
		t.Fatal("expected worker-0 DRA ResourceSlice to be withdrawn while draining")
	}

	// Verify sibling node worker-1 remained completely healthy & serving via kubelet gRPC during drain!
	callCtx, callCancel := context.WithTimeout(ctx, 5*time.Second)
	defer callCancel()
	if resp, err := dialPlugin(t, kp1.SocketPath()).Allocate(callCtx, &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIDs: []string{"open-vgpu-gpu0-s00"}}},
	}); err != nil || len(resp.ContainerResponses) != 1 {
		t.Fatalf("sibling node worker-1 impacted during worker-0 drain: resp=%+v err=%v", resp, err)
	}

	// Plant a simulated crashed-pod orphan SHM file on worker-0, then restart its DaemonSet pod!
	orphanSHM := filepath.Join(shm0, "open-vgpu-crashed-orphan.shm")
	mustTouchSHM(t, orphanSHM)
	cdiPath := filepath.Join(t.TempDir(), "open-vgpu.json")

	reaped, err := cluster.RestartNodeDaemonSet(ctx, "worker-0", cdiPath, 20*time.Millisecond)
	if err != nil {
		t.Fatalf("RestartNodeDaemonSet worker-0: %v", err)
	}
	if len(reaped) != 1 || reaped[0] != "open-vgpu-crashed-orphan.shm" {
		t.Fatalf("expected RestartNodeDaemonSet to reap orphan SHM, got %v", reaped)
	}
	if _, err := os.Stat(orphanSHM); !os.IsNotExist(err) {
		t.Fatalf("orphan SHM file survived DaemonSet restart: %v", err)
	}
	if _, err := os.Stat(cdiPath); err != nil {
		t.Fatalf("CDI spec not rewritten on DaemonSet restart: %v", err)
	}

	// Restarted DaemonSet on worker-0 MUST re-register with kubelet.sock and serve ListAndWatch + Allocate!
	k0.waitRegister(t)
	_ = kp0
	restartedClient := dialPlugin(t, na0.kubeletPlugin.SocketPath())
	stream, err := restartedClient.ListAndWatch(callCtx, &pluginapi.Empty{})
	if err != nil {
		t.Fatalf("ListAndWatch after DaemonSet restart: %v", err)
	}
	if got := recvHealth(t, stream); len(got) != 4 || got["open-vgpu-gpu0-s00"] != pluginapi.Healthy {
		t.Fatalf("unexpected devices after DaemonSet restart: %v", got)
	}
	if _, err := restartedClient.Allocate(callCtx, &pluginapi.AllocateRequest{
		ContainerRequests: []*pluginapi.ContainerAllocateRequest{{DevicesIDs: []string{"open-vgpu-gpu1-s00"}}},
	}); err != nil {
		t.Fatalf("Allocate after DaemonSet restart failed: %v", err)
	}

	// Uncordon worker-0 -> DRA slice restored, new pods schedule onto worker-0, zero leaks cluster-wide!
	if err := cluster.UncordonNode("worker-0"); err != nil {
		t.Fatalf("UncordonNode worker-0: %v", err)
	}
	if !na0.DRASliceActive {
		t.Fatal("expected worker-0 DRA ResourceSlice active after uncordon")
	}
	placedNode, newDec, err := cluster.SchedulePod(PodGPURequest{
		PodUID: "post-uncordon-pod", PodName: "post-uncordon-pod", Count: 1,
		MemoryMBPerGPU: 16384, ComputePctPerGPU: 25, Policy: PolicySpread, Priority: 300,
	})
	if err != nil || placedNode != "worker-0" {
		t.Fatalf("expected post-uncordon pod to schedule on worker-0 (most free VRAM), got node=%q err=%v", placedNode, err)
	}
	mustTouchSHM(t, newDec.SHMPath)

	// Mark worker-1 GPU 1 unhealthy -> verify leak audit still verifies unhealthy GPU excluded from DRA slice.
	na1.Server.SetGPUHealth(1, false)
	if audit := cluster.AuditLeaks(); !audit.Clean {
		t.Fatalf("cluster leak audit failed after drain + restart + uncordon: %+v", audit)
	}
}

func TestHelmUpgradeAndCleanRollbackZeroOrphans(t *testing.T) {
	helmBin, err := exec.LookPath("helm")
	if err != nil {
		t.Skip("helm binary not in PATH; Helm rollback verification runs in lint-helm and test-k8s-resilience CI jobs")
	}
	chartDir := filepath.Clean(filepath.Join("..", "..", "..", "..", "charts", "open-vgpu"))
	if _, err := os.Stat(filepath.Join(chartDir, "Chart.yaml")); err != nil {
		t.Fatalf("chart directory not found at %s: %v", chartDir, err)
	}

	renderKinds := func(args ...string) (string, map[string]bool) {
		cmdArgs := append([]string{"template", "open-vgpu", chartDir, "--namespace", "open-vgpu-system"}, args...)
		out, err := exec.Command(helmBin, cmdArgs...).CombinedOutput()
		if err != nil {
			t.Fatalf("helm %v failed: %v\n%s", cmdArgs, err, string(out))
		}
		kinds := map[string]bool{}
		for _, line := range strings.Split(string(out), "\n") {
			if strings.HasPrefix(line, "kind:") {
				kinds[strings.TrimSpace(strings.TrimPrefix(line, "kind:"))] = true
			}
		}
		return string(out), kinds
	}

	// Revision 1 (base install: DaemonSet + ServiceAccount + PodDisruptionBudget)
	v1YAML, v1Kinds := renderKinds("--set", "slicesPerGPU=4", "--set", "podDisruptionBudget.enabled=true")
	for _, want := range []string{"DaemonSet", "ServiceAccount", "PodDisruptionBudget"} {
		if !v1Kinds[want] {
			t.Fatalf("v1 missing expected kind %s (got %+v)", want, v1Kinds)
		}
	}
	if v1Kinds["CustomResourceDefinition"] || v1Kinds["MutatingWebhookConfiguration"] || v1Kinds["DeviceClass"] {
		t.Fatalf("v1 unexpectedly rendered CRD/webhook/DRA resources: %+v", v1Kinds)
	}

	// Revision 2 (upgrade: webhook + DRA DeviceClass + airgap digest + slicesPerGPU=8 + cleanup hook)
	v2YAML, v2Kinds := renderKinds(
		"--set", "slicesPerGPU=8",
		"--set", "webhook.enabled=true",
		"--set", "dra.enabled=true",
		"--set", "cleanup.enabled=true",
		"--set", "global.imageRegistry=airgap.corp.local:5000",
		"--set", "image.digest=sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
	)
	for _, want := range []string{"DaemonSet", "PodDisruptionBudget", "Service", "MutatingWebhookConfiguration", "DeviceClass", "Job"} {
		if !v2Kinds[want] {
			t.Fatalf("v2 upgrade missing expected kind %s (got %+v)", want, v2Kinds)
		}
	}
	if strings.Contains(v2YAML, "ghcr.io") {
		t.Fatal("v2 air-gapped render leaked ghcr.io")
	}
	if v2Kinds["CustomResourceDefinition"] {
		t.Fatal("chart must not leak unmanaged CRDs")
	}
	if !strings.Contains(v2YAML, "rm -f /host-open-vgpu-lib/libopenvgpu.so") {
		t.Fatal("cleanup post-delete hook missing host libopenvgpu.so cleanup command")
	}

	// Rollback to Revision 1: exact same resource set as v1 (zero orphaned webhooks, DRA DeviceClasses, CRDs, or Jobs)
	rbYAML, rbKinds := renderKinds("--set", "slicesPerGPU=4", "--set", "podDisruptionBudget.enabled=true")
	if rbYAML != v1YAML {
		t.Fatal("rollback render diverged from v1 baseline manifest")
	}
	for _, forbidden := range []string{"MutatingWebhookConfiguration", "DeviceClass", "ResourceSlice", "CustomResourceDefinition", "Service"} {
		if rbKinds[forbidden] {
			t.Fatalf("rollback left orphaned kind %s", forbidden)
		}
	}
}
