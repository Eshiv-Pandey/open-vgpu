package plugin

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

// NodeAgent tracks one Kubernetes GPU worker node's open-vgpu runtime state:
// its Server, Scheduler, KubeletPlugin DaemonSet lifecycle, cordoned/draining flags,
// DRA ResourceSlice publication, and host SHM directory.
type NodeAgent struct {
	Name           string
	GPUs           []PhysicalGPU
	Config         Config
	Server         *Server
	SHMDir         string
	Cordoned       bool
	Draining       bool
	DRASliceActive bool

	kubeletDir    string
	kubeletPlugin *KubeletPlugin
	kubeletCancel context.CancelFunc
	kubeletDone   chan error
}

// PDBPolicy defines a minimum available replica count for a workload group.
type PDBPolicy struct {
	Group        string
	MinAvailable int
}

// DrainReport summarizes a node drain operation and verifies zero leaked state.
type DrainReport struct {
	NodeName            string
	EvictedPods         []string
	RescheduledPods     map[string]string // podUID -> target node
	SHMFilesCleaned     []string
	RemainingReservedMB uint64
	RemainingPods       int
}

// LeakAuditReport verifies cluster-wide reservation accounting, SHM hygiene, and DRA slice cleanliness.
type LeakAuditReport struct {
	Clean                 bool
	LeakedGPUReservations []string
	StaleSHMFiles         []string
	StaleDRASlices        []string
	ActivePods            int
}

// ClusterScheduler coordinates multi-node GPU scheduling, priority preemption, eviction,
// PodDisruptionBudget-aware node drains, DaemonSet restarts, and leak audits.
type ClusterScheduler struct {
	mu       sync.RWMutex
	nodes    map[string]*NodeAgent
	nodeList []string
	podNode  map[string]string
	pdbs     map[string]PDBPolicy
}

// NewClusterScheduler creates an empty multi-node open-vgpu cluster coordinator.
func NewClusterScheduler() *ClusterScheduler {
	return &ClusterScheduler{
		nodes:   map[string]*NodeAgent{},
		podNode: map[string]string{},
		pdbs:    map[string]PDBPolicy{},
	}
}

// AddNode registers a GPU worker node into the cluster.
func (c *ClusterScheduler) AddNode(name string, gpus []PhysicalGPU, cfg Config, shmDir string) (*NodeAgent, error) {
	if strings.TrimSpace(name) == "" {
		return nil, errors.New("node name is required")
	}
	alloc, err := NewAllocator(gpus, cfg)
	if err != nil {
		return nil, fmt.Errorf("node %s allocator: %w", name, err)
	}
	srv := NewServer(alloc)
	if shmDir == "" {
		shmDir = DefaultSHMDir
	}
	srv.Scheduler().SetSHMDir(shmDir)

	gpusCopy := make([]PhysicalGPU, len(gpus))
	copy(gpusCopy, gpus)
	na := &NodeAgent{
		Name:           name,
		GPUs:           gpusCopy,
		Config:         cfg,
		Server:         srv,
		SHMDir:         shmDir,
		DRASliceActive: true,
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if _, exists := c.nodes[name]; exists {
		return nil, fmt.Errorf("node %q already registered", name)
	}
	c.nodes[name] = na
	c.nodeList = append(c.nodeList, name)
	sort.Strings(c.nodeList)
	return na, nil
}

// StartNodeKubeletPlugin starts the kubelet v1beta1 DevicePlugin gRPC server on nodeName.
func (c *ClusterScheduler) StartNodeKubeletPlugin(ctx context.Context, nodeName, kubeletDir string, poll time.Duration) (*KubeletPlugin, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	na, ok := c.nodes[nodeName]
	if !ok {
		return nil, fmt.Errorf("unknown node %q", nodeName)
	}
	return c.startKubeletLocked(ctx, na, kubeletDir, poll), nil
}

func (c *ClusterScheduler) startKubeletLocked(ctx context.Context, na *NodeAgent, kubeletDir string, poll time.Duration) *KubeletPlugin {
	kp := NewKubeletPlugin(na.Server, kubeletDir)
	if poll > 0 {
		kp.poll = poll
	}
	kctx, cancel := context.WithCancel(ctx)
	done := make(chan error, 1)
	go func() { done <- kp.Run(kctx) }()
	na.kubeletDir = kubeletDir
	na.kubeletPlugin = kp
	na.kubeletCancel = cancel
	na.kubeletDone = done
	return kp
}

// StopNodeKubeletPlugin cleanly stops a node's KubeletPlugin and waits for socket removal.
func (c *ClusterScheduler) StopNodeKubeletPlugin(nodeName string) error {
	c.mu.Lock()
	na, ok := c.nodes[nodeName]
	if !ok {
		c.mu.Unlock()
		return fmt.Errorf("unknown node %q", nodeName)
	}
	cancel := na.kubeletCancel
	done := na.kubeletDone
	na.kubeletCancel = nil
	na.kubeletDone = nil
	c.mu.Unlock()

	if cancel == nil {
		return nil
	}
	cancel()
	select {
	case err := <-done:
		return err
	case <-time.After(10 * time.Second):
		return fmt.Errorf("timed out waiting for kubelet plugin on %s to stop", nodeName)
	}
}

// RegisterPDB registers a PodDisruptionBudget minimum available replica floor for group.
func (c *ClusterScheduler) RegisterPDB(group string, minAvailable int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.pdbs[group] = PDBPolicy{Group: group, MinAvailable: minAvailable}
}

func (c *ClusterScheduler) pdbActiveCountLocked(group string) int {
	if group == "" {
		return 0
	}
	count := 0
	for _, name := range c.nodeList {
		_, pods := c.nodes[name].Server.Scheduler().Summary()
		for _, p := range pods {
			if p.PDBGroup == group {
				count++
			}
		}
	}
	return count
}

func (c *ClusterScheduler) canDisruptLocked(group string, pendingEvictions int) bool {
	if group == "" {
		return true
	}
	pdb, ok := c.pdbs[group]
	if !ok {
		return true
	}
	active := c.pdbActiveCountLocked(group)
	return active-pendingEvictions >= pdb.MinAvailable
}

// SchedulePod places req onto the best eligible healthy uncordoned node according to req.Policy.
func (c *ClusterScheduler) SchedulePod(req PodGPURequest) (string, PodScheduleDecision, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.schedulePodLocked(req, "")
}

func (c *ClusterScheduler) schedulePodLocked(req PodGPURequest, excludeNode string) (string, PodScheduleDecision, error) {
	if req.PodUID == "" {
		return "", PodScheduleDecision{}, errors.New("pod_uid is required")
	}
	if existingNode, ok := c.podNode[req.PodUID]; ok {
		_, pods := c.nodes[existingNode].Server.Scheduler().Summary()
		for _, p := range pods {
			if p.PodUID == req.PodUID {
				return existingNode, p, nil
			}
		}
	}

	type nodeScore struct {
		name      string
		freeTotal uint64
		usedTotal uint64
	}
	var cands []nodeScore
	for _, name := range c.nodeList {
		if name == excludeNode {
			continue
		}
		na := c.nodes[name]
		if na.Cordoned || na.Draining {
			continue
		}
		gpus, _ := na.Server.Scheduler().Summary()
		var freeSum, usedSum uint64
		healthyCount := 0
		for _, g := range gpus {
			if g.Healthy {
				healthyCount++
				freeSum += g.FreeMB
				usedSum += g.ReservedMB
			}
		}
		if healthyCount == 0 {
			continue
		}
		cands = append(cands, nodeScore{name: name, freeTotal: freeSum, usedTotal: usedSum})
	}

	sort.Slice(cands, func(i, j int) bool {
		if req.Policy == PolicySpread {
			if cands[i].freeTotal != cands[j].freeTotal {
				return cands[i].freeTotal > cands[j].freeTotal
			}
			return cands[i].name < cands[j].name
		}
		// PolicyBinpack prefers most-utilized node with capacity.
		if cands[i].usedTotal != cands[j].usedTotal {
			return cands[i].usedTotal > cands[j].usedTotal
		}
		return cands[i].name < cands[j].name
	})

	for _, cand := range cands {
		dec, err := c.nodes[cand.name].Server.Scheduler().SchedulePod(req)
		if err == nil {
			c.podNode[req.PodUID] = cand.name
			return cand.name, dec, nil
		}
	}
	return "", PodScheduleDecision{}, fmt.Errorf("no eligible node has GPU capacity for pod %q", req.PodUID)
}

// ScheduleWithPreemption places req normally if capacity exists, otherwise preempts the minimal
// set of strictly lower-priority pods on a single eligible node while honoring PDB policies.
func (c *ClusterScheduler) ScheduleWithPreemption(req PodGPURequest) (string, PodScheduleDecision, []PodScheduleDecision, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if node, dec, err := c.schedulePodLocked(req, ""); err == nil {
		return node, dec, nil, nil
	}

	for _, name := range c.nodeList {
		na := c.nodes[name]
		if na.Cordoned || na.Draining {
			continue
		}
		evictedByGroup := map[string]int{}
		canEvict := func(v PodScheduleDecision) bool {
			if v.PDBGroup == "" {
				return true
			}
			next := evictedByGroup[v.PDBGroup] + 1
			if !c.canDisruptLocked(v.PDBGroup, next) {
				return false
			}
			evictedByGroup[v.PDBGroup] = next
			return true
		}
		dec, victims, err := na.Server.Scheduler().PreemptAndSchedule(req, canEvict)
		if err == nil {
			for _, v := range victims {
				delete(c.podNode, v.PodUID)
			}
			c.podNode[req.PodUID] = name
			return name, dec, victims, nil
		}
	}
	return "", PodScheduleDecision{}, nil, fmt.Errorf("cluster preemption failed for pod %q (priority=%d)", req.PodUID, req.Priority)
}

// EvictPod evicts a pod from its owning node, releases all GPU reservations, and removes its SHM state.
func (c *ClusterScheduler) EvictPod(podUID string) (string, error) {
	c.mu.Lock()
	nodeName, ok := c.podNode[podUID]
	if !ok {
		c.mu.Unlock()
		return "", fmt.Errorf("pod %q not found in cluster", podUID)
	}
	na := c.nodes[nodeName]
	released, _, err := na.Server.Scheduler().ReleasePodAndCleanup(podUID)
	if err != nil {
		c.mu.Unlock()
		return nodeName, err
	}
	if released {
		delete(c.podNode, podUID)
	}
	c.mu.Unlock()
	return nodeName, nil
}

// DrainNode cordons nodeName, withdraws its DRA ResourceSlice, safely migrates or evicts active pods
// while honoring PodDisruptionBudgets, cleans all SHM files, and asserts zero leaked GPU reservations.
func (c *ClusterScheduler) DrainNode(nodeName string, reschedule bool) (DrainReport, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	na, ok := c.nodes[nodeName]
	if !ok {
		return DrainReport{}, fmt.Errorf("unknown node %q", nodeName)
	}
	na.Cordoned = true
	na.Draining = true
	na.DRASliceActive = false

	report := DrainReport{
		NodeName:        nodeName,
		RescheduledPods: map[string]string{},
	}

	_, pods := na.Server.Scheduler().Summary()
	for _, p := range pods {
		req, hasReq := na.Server.Scheduler().PodRequest(p.PodUID)
		if reschedule && hasReq {
			// Surge-before-evict: schedule replacement onto a healthy sibling node BEFORE
			// releasing the pod on the draining node so PDB minAvailable never dips!
			replacementReq := req
			replacementReq.PodUID = p.PodUID + "-migrated"
			targetNode, _, err := c.schedulePodLocked(replacementReq, nodeName)
			if err != nil {
				// If migration fails and PDB prohibits eviction, fail closed and stop drain!
				if !c.canDisruptLocked(p.PDBGroup, 1) {
					return report, fmt.Errorf("drain %s blocked by PDB %q: could not reschedule %s (%v)", nodeName, p.PDBGroup, p.PodUID, err)
				}
			} else {
				report.RescheduledPods[p.PodUID] = targetNode
			}
		} else if !c.canDisruptLocked(p.PDBGroup, 1) {
			return report, fmt.Errorf("drain %s blocked by PDB %q for pod %s", nodeName, p.PDBGroup, p.PodUID)
		}

		if _, cleaned, err := na.Server.Scheduler().ReleasePodAndCleanup(p.PodUID); err != nil {
			return report, fmt.Errorf("evict %s during drain %s: %w", p.PodUID, nodeName, err)
		} else if cleaned {
			report.SHMFilesCleaned = append(report.SHMFilesCleaned, filepath.Base(p.SHMPath))
		}
		delete(c.podNode, p.PodUID)
		report.EvictedPods = append(report.EvictedPods, p.PodUID)
	}

	stale, err := na.Server.Scheduler().ReapStaleSHM()
	if err != nil {
		return report, fmt.Errorf("reap stale shm on %s: %w", nodeName, err)
	}
	report.SHMFilesCleaned = append(report.SHMFilesCleaned, stale...)
	sort.Strings(report.SHMFilesCleaned)

	gpus, remPods := na.Server.Scheduler().Summary()
	for _, g := range gpus {
		report.RemainingReservedMB += g.ReservedMB
	}
	report.RemainingPods = len(remPods)
	return report, nil
}

// UncordonNode returns a drained node to schedulable capacity and restores DRA slice advertisement.
func (c *ClusterScheduler) UncordonNode(nodeName string) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	na, ok := c.nodes[nodeName]
	if !ok {
		return fmt.Errorf("unknown node %q", nodeName)
	}
	na.Cordoned = false
	na.Draining = false
	na.DRASliceActive = true
	return nil
}

// RestartNodeDaemonSet cleanly restarts a node's open-vgpu DaemonSet pod:
// stops the running KubeletPlugin (removing its Unix socket), constructs a fresh Server &
// KubeletPlugin preserving GPU inventory, reaps orphaned SHM files, re-writes CDI specs,
// and re-registers with kubelet.sock without disturbing sibling nodes.
func (c *ClusterScheduler) RestartNodeDaemonSet(ctx context.Context, nodeName, cdiPath string, poll time.Duration) ([]string, error) {
	if err := c.StopNodeKubeletPlugin(nodeName); err != nil {
		return nil, err
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	na, ok := c.nodes[nodeName]
	if !ok {
		return nil, fmt.Errorf("unknown node %q", nodeName)
	}
	if na.kubeletPlugin != nil {
		if _, err := os.Stat(na.kubeletPlugin.SocketPath()); !errors.Is(err, os.ErrNotExist) {
			return nil, fmt.Errorf("stale kubelet plugin socket remained after stop on %s", nodeName)
		}
	}

	// Preserve existing pods still tracked on this node across DaemonSet restart (or none if drained).
	_, existingPods := na.Server.Scheduler().Summary()
	existingReqs := make([]PodGPURequest, 0, len(existingPods))
	for _, p := range existingPods {
		if r, ok := na.Server.Scheduler().PodRequest(p.PodUID); ok {
			existingReqs = append(existingReqs, r)
		}
	}

	alloc, err := NewAllocator(na.GPUs, na.Config)
	if err != nil {
		return nil, fmt.Errorf("rebuild allocator on %s: %w", nodeName, err)
	}
	srv := NewServer(alloc)
	srv.Scheduler().SetSHMDir(na.SHMDir)
	for _, r := range existingReqs {
		if _, err := srv.Scheduler().SchedulePod(r); err != nil {
			return nil, fmt.Errorf("reconcile pod %s after restart on %s: %w", r.PodUID, nodeName, err)
		}
	}
	reaped, err := srv.Scheduler().ReapStaleSHM()
	if err != nil {
		return nil, fmt.Errorf("reap stale shm on restart %s: %w", nodeName, err)
	}
	if cdiPath != "" {
		if err := srv.WriteCDISpec(cdiPath); err != nil {
			return nil, fmt.Errorf("rewrite CDI on restart %s: %w", nodeName, err)
		}
	}
	na.Server = srv
	if na.kubeletDir != "" {
		c.startKubeletLocked(ctx, na, na.kubeletDir, poll)
	}
	return reaped, nil
}

// AuditLeaks inspects every node in the cluster for reservation drift, leaked GPU memory/cores,
// orphaned open-vgpu-*.shm files, or stale DRA ResourceSlice entries.
func (c *ClusterScheduler) AuditLeaks() LeakAuditReport {
	c.mu.RLock()
	defer c.mu.RUnlock()

	rep := LeakAuditReport{Clean: true}
	for _, name := range c.nodeList {
		na := c.nodes[name]
		gpus, pods := na.Server.Scheduler().Summary()
		rep.ActivePods += len(pods)

		expectedMem := map[int]uint64{}
		expectedCores := map[int]int{}
		expectedPods := map[int]int{}
		activeSHM := map[string]struct{}{}
		for _, p := range pods {
			if p.SHMPath != "" {
				activeSHM[filepath.Clean(p.SHMPath)] = struct{}{}
			}
			for i, idx := range p.GPUIndices {
				expectedMem[idx] += p.MemoryMBPerGPU[i]
				expectedCores[idx] += p.ComputePctPerGPU
				expectedPods[idx]++
			}
		}

		for _, g := range gpus {
			if g.ReservedMB != expectedMem[g.Index] || g.ReservedCores != expectedCores[g.Index] || g.ActivePodCount != expectedPods[g.Index] {
				rep.Clean = false
				rep.LeakedGPUReservations = append(rep.LeakedGPUReservations,
					fmt.Sprintf("%s/gpu%d: reservedMB=%d(want %d) cores=%d(want %d) pods=%d(want %d)",
						name, g.Index, g.ReservedMB, expectedMem[g.Index], g.ReservedCores, expectedCores[g.Index], g.ActivePodCount, expectedPods[g.Index]))
			}
		}

		if entries, err := os.ReadDir(na.SHMDir); err == nil {
			for _, ent := range entries {
				fn := ent.Name()
				if ent.IsDir() || !strings.HasPrefix(fn, "open-vgpu-") || !strings.HasSuffix(fn, ".shm") {
					continue
				}
				full := filepath.Clean(filepath.Join(na.SHMDir, fn))
				if _, live := activeSHM[full]; !live {
					rep.Clean = false
					rep.StaleSHMFiles = append(rep.StaleSHMFiles, name+"/"+fn)
				}
			}
		}

		if na.Draining && na.DRASliceActive {
			rep.Clean = false
			rep.StaleDRASlices = append(rep.StaleDRASlices, name+":dra-slice-active-while-draining")
		}
		if na.DRASliceActive {
			slice := na.Server.BuildDRAResourceSlice(name)
			specMap, _ := slice["spec"].(map[string]any)
			devs, _ := specMap["devices"].([]map[string]any)
			unhealthyUUIDs := map[string]bool{}
			for _, g := range gpus {
				if !g.Healthy {
					unhealthyUUIDs[g.UUID] = true
				}
			}
			for _, d := range devs {
				basic, _ := d["basic"].(map[string]any)
				attrs, _ := basic["attributes"].(map[string]any)
				uuidMap, _ := attrs["uuid"].(map[string]any)
				u, _ := uuidMap["string"].(string)
				if unhealthyUUIDs[u] {
					rep.Clean = false
					rep.StaleDRASlices = append(rep.StaleDRASlices, name+":unhealthy-gpu-in-dra-slice:"+u)
				}
			}
		}
	}
	return rep
}
