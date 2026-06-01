# gpu-orchestrator

A Python controller that watches a job queue and submits GPU training jobs to Kubernetes — with OOM detection, automatic memory doubling on OOM retry, and back-pressure based on queue depth.

## What It Does

```
Job Queue          Orchestrator              Kubernetes
   │                    │                        │
   │── dequeue ─────────►                        │
   │                    │── build_k8s_job() ─────►
   │                    │   (gpu resource req)    │
   │                    │                        │── GPU device plugin ──►
   │                    │                        │   Allocate(/dev/nvidia0)
   │                    │◄── watch job status ───│
   │                    │                        │
   │                    │── OOMKilled? ───────────│
   │                    │   double memory_mib    │
   │◄── re-enqueue ─────│   re-submit            │
```

## Key Concepts Demonstrated

**GPU resource requests in Kubernetes**

```yaml
resources:
  requests:
    nvidia.com/gpu: "1"
  limits:
    nvidia.com/gpu: "1"
```

The `nvidia.com/gpu` extended resource is advertised by the [NVIDIA device plugin](https://github.com/NVIDIA/k8s-device-plugin) DaemonSet. When the kubelet schedules a pod with this resource, it calls the device plugin's `Allocate()` RPC, which binds `/dev/nvidia0`, `/dev/nvidiactl`, and CUDA libraries into the container. GPU requests must equal limits — Kubernetes doesn't support fractional GPU allocation at the kubelet level (that requires MIG or time-slicing configuration).

**OOM detection**

GPU training jobs frequently OOM when batch size or model size exceeds GPU VRAM. This happens at two levels:
1. **GPU OOM**: CUDA throws `RuntimeError: CUDA out of memory` — the job exits non-zero but is NOT OOMKilled by the kernel
2. **CPU OOM**: The cgroup memory controller kills the process (exit code 137, reason `OOMKilled`) when the container exceeds `memory.max`

This orchestrator detects CPU OOM via `pod.status.containerStatuses[].state.terminated.reason == "OOMKilled"` and doubles the memory allocation on retry.

**Shared memory for DataLoader**

PyTorch's multi-process DataLoader uses `/dev/shm` to share tensors between workers. The default Docker `/dev/shm` is 64MiB — too small for any real workload. The job template mounts an `emptyDir` with `medium: Memory` to give containers a configurable shared memory size.

**Node taints and tolerations**

GPU nodes are tainted `gpu=true:NoSchedule` to prevent non-GPU workloads from stealing GPU node capacity. Training jobs must explicitly tolerate this taint. The orchestrator sets this in every generated job spec.

## Run It

```bash
# Install dependencies
pip install kubernetes

# Demo mode (no real cluster needed — simulates job submission)
python orchestrator/gpu_orchestrator.py --demo

# With a real cluster
python orchestrator/gpu_orchestrator.py \
  --kubeconfig ~/.kube/config \
  --namespace gpu-jobs \
  --max-parallel 4

# Apply Kubernetes RBAC first
kubectl apply -f k8s/namespace-rbac.yaml

# Submit a job manually
kubectl apply -f k8s/templates/gpu-training-job.yaml

# Watch job status
kubectl get jobs -n gpu-jobs -w

# Check GPU allocation
kubectl describe node <gpu-node> | grep -A5 "Allocated resources"

# Watch for OOM events
kubectl get events -n gpu-jobs --field-selector reason=OOMKilling -w
```

## Project Structure

```
gpu-orchestrator/
├── orchestrator/
│   └── gpu_orchestrator.py    # core orchestrator: queue, k8s submit, OOM handling
├── k8s/
│   ├── namespace-rbac.yaml    # namespace, RBAC, resource quota
│   └── templates/
│       └── gpu-training-job.yaml   # annotated example job spec
└── scripts/
    └── simulate.py            # local simulation — runs without a real cluster
```

## What I Learned Building This

- GPU requests in Kubernetes go through a device plugin RPC chain, not the normal resource scheduler. Understanding `Allocate()` explains why GPU requests must equal limits and why you can't do fractional GPU allocation without MIG.
- The difference between GPU OOM (CUDA error, exit non-zero) and CPU OOM (kernel SIGKILL, exit 137) — they require different retry strategies.
- Why `/dev/shm` matters for multi-process training and how to size it correctly.
- Node taints + tolerations are the mechanism that prevents non-GPU workloads from landing on expensive GPU nodes.
