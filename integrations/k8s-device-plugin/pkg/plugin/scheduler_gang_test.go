package plugin

import (
	"reflect"
	"testing"
	"time"
)

func newGangTestScheduler(t *testing.T) *Scheduler {
	t.Helper()
	sched, err := NewScheduler([]PhysicalGPU{
		{Index: 0, UUID: "GPU-0", TotalMemoryMB: 4096},
		{Index: 1, UUID: "GPU-1", TotalMemoryMB: 4096},
	}, 0, DefaultHostShimPath)
	if err != nil {
		t.Fatalf("NewScheduler: %v", err)
	}
	sched.SetReservationTTL(0)
	return sched
}

func TestScheduleGangRollbackPreservesExistingReservations(t *testing.T) {
	for _, tc := range []struct {
		name          string
		count         int
		existingFirst bool
	}{
		{"single-gpu-existing-first", 1, true},
		{"single-gpu-existing-last", 1, false},
		{"multi-gpu-existing-first", 2, true},
		{"multi-gpu-existing-last", 2, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sched := newGangTestScheduler(t)
			existing := PodGPURequest{PodUID: "existing", Count: tc.count, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
			for _, req := range []PodGPURequest{
				existing,
				{PodUID: "unrelated", Count: 1, MemoryMBPerGPU: 512, ComputePctPerGPU: 10},
			} {
				if _, err := sched.SchedulePod(req); err != nil {
					t.Fatalf("SchedulePod(%s): %v", req.PodUID, err)
				}
			}
			beforeGPUs, beforePods := sched.Summary()
			members := []PodGPURequest{
				existing,
				{PodUID: "new", Count: tc.count, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25},
				{PodUID: "too-large", Count: 1, MemoryMBPerGPU: 8192},
			}
			if !tc.existingFirst {
				members[0], members[1] = members[1], members[0]
			}
			if admitted, err := sched.ScheduleGang("gang", 3, members); err == nil || len(admitted) != 0 {
				t.Fatalf("expected failed admission, got admitted=%+v err=%v", admitted, err)
			}
			afterGPUs, afterPods := sched.Summary()
			if !reflect.DeepEqual(beforeGPUs, afterGPUs) || !reflect.DeepEqual(beforePods, afterPods) {
				t.Fatalf("rollback changed existing reservations:\nbefore GPUs=%+v pods=%+v\nafter GPUs=%+v pods=%+v", beforeGPUs, beforePods, afterGPUs, afterPods)
			}
			if sched.ReleasePod("new") {
				t.Fatal("failed gang retained its new reservation")
			}
			if _, ok := sched.reservedAt["new"]; ok {
				t.Fatal("failed gang retained its new reservation timestamp")
			}
		})
	}
}

func TestScheduleGangDuplicateMembersDoNotSatisfyMinimum(t *testing.T) {
	for _, existing := range []bool{false, true} {
		name := "new-pod"
		if existing {
			name = "existing-pod"
		}
		t.Run(name, func(t *testing.T) {
			sched := newGangTestScheduler(t)
			req := PodGPURequest{PodUID: "repeated", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
			if existing {
				if _, err := sched.SchedulePod(req); err != nil {
					t.Fatalf("SchedulePod: %v", err)
				}
			}
			beforeGPUs, beforePods := sched.Summary()
			if admitted, err := sched.ScheduleGang("gang", 2, []PodGPURequest{req, req}); err == nil || len(admitted) != 0 {
				t.Fatalf("duplicate UID satisfied minMember=2: admitted=%+v err=%v", admitted, err)
			}
			afterGPUs, afterPods := sched.Summary()
			if !reflect.DeepEqual(beforeGPUs, afterGPUs) || !reflect.DeepEqual(beforePods, afterPods) {
				t.Fatalf("failed duplicate gang changed reservations: GPUs=%+v pods=%+v", afterGPUs, afterPods)
			}
		})
	}
}

func TestScheduleGangUniqueMembersAndRetry(t *testing.T) {
	sched := newGangTestScheduler(t)
	a := PodGPURequest{PodUID: "a", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
	b := PodGPURequest{PodUID: "b", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
	members := []PodGPURequest{a, a, b, b}
	admitted, err := sched.ScheduleGang("gang", 2, members)
	if err != nil || len(admitted) != 2 {
		t.Fatalf("expected two unique members, got admitted=%+v err=%v", admitted, err)
	}
	for i, uid := range []string{"a", "b"} {
		if admitted[i].PodUID != uid || admitted[i].GangGroup != "gang" {
			t.Fatalf("unexpected member %d: %+v", i, admitted[i])
		}
	}
	beforeGPUs, beforePods := sched.Summary()
	if beforeGPUs[0].ReservedMB != 2048 || beforeGPUs[0].ReservedCores != 50 || beforeGPUs[0].ActivePodCount != 2 {
		t.Fatalf("unique members were not reserved exactly once: %+v", beforeGPUs)
	}
	retried, err := sched.ScheduleGang("gang", 2, members)
	if err != nil || !reflect.DeepEqual(admitted, retried) {
		t.Fatalf("retry changed decisions: admitted=%+v retried=%+v err=%v", admitted, retried, err)
	}
	afterGPUs, afterPods := sched.Summary()
	if !reflect.DeepEqual(beforeGPUs, afterGPUs) || !reflect.DeepEqual(beforePods, afterPods) {
		t.Fatalf("retry changed reservations: GPUs=%+v pods=%+v", afterGPUs, afterPods)
	}
	for _, dec := range admitted {
		if !sched.ReleasePod(dec.PodUID) {
			t.Fatalf("ReleasePod(%s) failed", dec.PodUID)
		}
	}
	for _, gpu := range sched.gpus {
		if gpu.reservedMB != 0 || gpu.reservedCores != 0 || gpu.activePodCount != 0 {
			t.Fatalf("release leaked a reservation: %+v", gpu)
		}
	}
}

func TestScheduleGangAdmitsAllFittingUniqueMembers(t *testing.T) {
	sched := newGangTestScheduler(t)
	existing := PodGPURequest{PodUID: "existing", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
	if _, err := sched.SchedulePod(existing); err != nil {
		t.Fatalf("SchedulePod: %v", err)
	}
	admitted, err := sched.ScheduleGang("gang", 2, []PodGPURequest{
		existing,
		{PodUID: "b", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25},
		{PodUID: "too-large", Count: 1, MemoryMBPerGPU: 8192},
		{PodUID: "c", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25},
		existing,
	})
	if err != nil || len(admitted) != 3 {
		t.Fatalf("expected all three fitting unique members, got admitted=%+v err=%v", admitted, err)
	}
	for i, uid := range []string{"existing", "b", "c"} {
		if admitted[i].PodUID != uid {
			t.Fatalf("unexpected member %d: %+v", i, admitted[i])
		}
	}
	gpus, pods := sched.Summary()
	if len(pods) != 3 || gpus[0].ReservedMB != 3072 || gpus[0].ReservedCores != 75 || gpus[0].ActivePodCount != 3 {
		t.Fatalf("partial admission changed reservation accounting: GPUs=%+v pods=%+v", gpus, pods)
	}
}

func TestScheduleGangRollbackReclaimsExpiredMember(t *testing.T) {
	sched := newGangTestScheduler(t)
	now := time.Unix(1_700_000_000, 0)
	sched.SetClock(func() time.Time { return now })
	sched.SetReservationTTL(10 * time.Minute)
	req := PodGPURequest{PodUID: "expired", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
	if _, err := sched.SchedulePod(req); err != nil {
		t.Fatalf("SchedulePod: %v", err)
	}
	now = now.Add(11 * time.Minute)
	if _, err := sched.ScheduleGang("gang", 2, []PodGPURequest{
		req,
		{PodUID: "too-large", Count: 1, MemoryMBPerGPU: 8192},
	}); err == nil {
		t.Fatal("expected gang admission to fail")
	}
	gpus, pods := sched.Summary()
	if len(pods) != 0 || len(sched.reservedAt) != 0 {
		t.Fatalf("rollback retained a replacement for an expired member: %+v", pods)
	}
	for _, gpu := range gpus {
		if gpu.ReservedMB != 0 || gpu.ReservedCores != 0 || gpu.ActivePodCount != 0 {
			t.Fatalf("rollback leaked a reservation: %+v", gpu)
		}
	}
}

func TestSchedulePodReplacesExpiredReservation(t *testing.T) {
	sched := newGangTestScheduler(t)
	now := time.Unix(1_700_000_000, 0)
	sched.SetClock(func() time.Time { return now })
	sched.SetReservationTTL(time.Minute)
	req := PodGPURequest{PodUID: "same", Count: 1, MemoryMBPerGPU: 1024, ComputePctPerGPU: 25}
	if _, err := sched.SchedulePod(req); err != nil {
		t.Fatalf("SchedulePod: %v", err)
	}
	now = now.Add(time.Minute)
	req.MemoryMBPerGPU = 2048
	req.ComputePctPerGPU = 50
	dec, err := sched.SchedulePod(req)
	if err != nil || len(dec.MemoryMBPerGPU) != 1 || dec.MemoryMBPerGPU[0] != 2048 || dec.ComputePctPerGPU != 50 {
		t.Fatalf("expired reservation was not replaced: decision=%+v err=%v", dec, err)
	}
	gpus, pods := sched.Summary()
	if len(pods) != 1 || gpus[0].ReservedMB != 2048 || gpus[0].ReservedCores != 50 || gpus[0].ActivePodCount != 1 {
		t.Fatalf("replacement changed reservation accounting: GPUs=%+v pods=%+v", gpus, pods)
	}
}
