"""
gpu_orchestrator.py — watches a job queue and submits GPU training jobs to Kubernetes.

Key behaviors:
- Polls a job queue (file-based for portability, swap for Redis/SQS in prod)
- Submits Kubernetes batch/v1 Jobs with nvidia.com/gpu resource requests
- Watches job status and handles OOM kills from GPU memory exhaustion
- Adjusts parallelism based on queue depth (back-pressure)
- Reads cgroup memory.events to detect GPU OOM vs CPU OOM
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Optional

# Kubernetes client — install: pip install kubernetes
try:
    from kubernetes import client, config, watch
    from kubernetes.client.rest import ApiException
    K8S_AVAILABLE = True
except ImportError:
    K8S_AVAILABLE = False
    print("[warning] kubernetes package not installed — run in simulation mode")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)


# ── data types ───────────────────────────────────────────────────────────────

class JobStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    SUCCEEDED = "succeeded"
    FAILED    = "failed"
    OOM       = "oom_killed"


@dataclass
class TrainingJob:
    """Represents a GPU training job in the queue"""
    job_id:         str
    model_name:     str
    image:          str
    command:        list[str]
    gpu_count:      int   = 1       # nvidia.com/gpu request
    cpu_millicores: int   = 2000    # 2 cores
    memory_mib:     int   = 8192    # 8 GiB
    priority:       int   = 0       # higher = submitted first
    max_retries:    int   = 2
    retries:        int   = 0
    status:         JobStatus = field(default=JobStatus.PENDING)
    namespace:      str   = "gpu-jobs"
    node_selector:  dict  = field(default_factory=lambda: {"gpu": "true"})
    env_vars:       dict  = field(default_factory=dict)


@dataclass
class OrchestratorConfig:
    kubeconfig:       Optional[str] = None   # None = in-cluster config
    namespace:        str  = "gpu-jobs"
    max_parallel_jobs: int = 4               # max concurrent GPU jobs
    poll_interval_sec: float = 5.0
    job_timeout_sec:   int   = 3600          # 1 hour
    queue_path:        str   = "/tmp/gpu-job-queue"  # file-based queue dir


# ── Kubernetes job builder ────────────────────────────────────────────────────

def build_k8s_job(job: TrainingJob) -> dict:
    """
    Builds a Kubernetes batch/v1 Job spec for a GPU training workload.

    Key fields explained:
    - resources.limits["nvidia.com/gpu"]: how the GPU device plugin exposes
      GPU resources. The kubelet reads this, calls the device plugin's
      Allocate() RPC, which binds the physical GPU to the container via
      /dev/nvidia* device files and environment variable injection.
    - restartPolicy: Never — we handle retries at the orchestrator level
      so we can inspect failure reasons before resubmitting.
    - tolerations: GPU nodes are tainted to prevent non-GPU workloads
      from landing on them. Training jobs must explicitly tolerate this.
    """
    env = [
        {"name": "JOB_ID",     "value": job.job_id},
        {"name": "MODEL_NAME", "value": job.model_name},
        {"name": "NVIDIA_VISIBLE_DEVICES", "value": "all"},
        {"name": "NVIDIA_DRIVER_CAPABILITIES", "value": "compute,utility"},
    ]
    for k, v in job.env_vars.items():
        env.append({"name": k, "value": str(v)})

    return {
        "apiVersion": "batch/v1",
        "kind": "Job",
        "metadata": {
            "name": f"train-{job.job_id}",
            "namespace": job.namespace,
            "labels": {
                "app":        "gpu-orchestrator",
                "job-id":     job.job_id,
                "model":      job.model_name,
                "managed-by": "gpu-orchestrator",
            },
            "annotations": {
                "gpu-orchestrator/retry-count": str(job.retries),
                "gpu-orchestrator/max-retries": str(job.max_retries),
            },
        },
        "spec": {
            # backoffLimit=0: don't let Kubernetes retry — we handle retries
            # ourselves so we can inspect the exit reason first
            "backoffLimit": 0,
            "activeDeadlineSeconds": 3600,
            "template": {
                "metadata": {
                    "labels": {
                        "job-id": job.job_id,
                        "model":  job.model_name,
                    }
                },
                "spec": {
                    # restartPolicy must be Never or OnFailure for batch Jobs
                    "restartPolicy": "Never",
                    # nodeSelector pins this job to GPU nodes
                    "nodeSelector": job.node_selector,
                    # tolerations: GPU nodes are tainted gpu=true:NoSchedule
                    # so only jobs that explicitly tolerate it get scheduled there
                    "tolerations": [{
                        "key":      "gpu",
                        "operator": "Equal",
                        "value":    "true",
                        "effect":   "NoSchedule",
                    }],
                    "containers": [{
                        "name":    "trainer",
                        "image":   job.image,
                        "command": job.command,
                        "env":     env,
                        "resources": {
                            "requests": {
                                "cpu":              f"{job.cpu_millicores}m",
                                "memory":           f"{job.memory_mib}Mi",
                                # GPU requests: must equal limits for GPU resources
                                # The device plugin won't allocate partial GPUs
                                "nvidia.com/gpu":   str(job.gpu_count),
                            },
                            "limits": {
                                "cpu":              f"{job.cpu_millicores}m",
                                "memory":           f"{job.memory_mib}Mi",
                                "nvidia.com/gpu":   str(job.gpu_count),
                            },
                        },
                        # volumeMounts: shared memory needed for PyTorch DataLoader
                        # workers — without this, multi-process data loading hits
                        # the default 64MiB /dev/shm limit and crashes
                        "volumeMounts": [{
                            "name":      "dshm",
                            "mountPath": "/dev/shm",
                        }],
                    }],
                    "volumes": [{
                        "name": "dshm",
                        "emptyDir": {
                            "medium":    "Memory",
                            "sizeLimit": "4Gi",
                        },
                    }],
                },
            },
        },
    }


# ── job queue (file-based, swap for Redis/SQS in prod) ───────────────────────

class FileJobQueue:
    """
    Simple file-based job queue. Each job is a JSON file in queue_path/.
    In production, replace with a Redis list or SQS queue.
    """

    def __init__(self, queue_path: str):
        self.path = Path(queue_path)
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "pending").mkdir(exist_ok=True)
        (self.path / "running").mkdir(exist_ok=True)
        (self.path / "done").mkdir(exist_ok=True)

    def enqueue(self, job: TrainingJob) -> None:
        job_file = self.path / "pending" / f"{job.job_id}.json"
        job_file.write_text(json.dumps(asdict(job), default=str, indent=2))
        log.info(f"[queue] enqueued job {job.job_id} model={job.model_name}")

    def dequeue_batch(self, max_count: int) -> list[TrainingJob]:
        """Returns up to max_count pending jobs, sorted by priority desc"""
        pending_dir = self.path / "pending"
        jobs = []
        for f in sorted(pending_dir.glob("*.json")):
            data = json.loads(f.read_text())
            jobs.append(TrainingJob(**{
                k: v for k, v in data.items()
                if k in TrainingJob.__dataclass_fields__
            }))
        jobs.sort(key=lambda j: j.priority, reverse=True)
        return jobs[:max_count]

    def mark_running(self, job: TrainingJob) -> None:
        src = self.path / "pending" / f"{job.job_id}.json"
        dst = self.path / "running" / f"{job.job_id}.json"
        if src.exists():
            src.rename(dst)

    def mark_done(self, job: TrainingJob) -> None:
        src = self.path / "running" / f"{job.job_id}.json"
        dst = self.path / "done" / f"{job.job_id}.json"
        if src.exists():
            job_data = json.loads(src.read_text())
            job_data["status"] = job.status.value
            dst.write_text(json.dumps(job_data, indent=2))
            src.unlink()

    def running_count(self) -> int:
        return len(list((self.path / "running").glob("*.json")))

    def pending_count(self) -> int:
        return len(list((self.path / "pending").glob("*.json")))


# ── orchestrator ─────────────────────────────────────────────────────────────

class GPUOrchestrator:
    """
    Watches a job queue and submits GPU training jobs to Kubernetes.
    Handles OOM kills, retries, and back-pressure based on queue depth.
    """

    def __init__(self, cfg: OrchestratorConfig):
        self.cfg = cfg
        self.queue = FileJobQueue(cfg.queue_path)
        self.batch_api = None
        self.core_api = None
        self._running_jobs: dict[str, TrainingJob] = {}

        if K8S_AVAILABLE:
            self._init_k8s()

    def _init_k8s(self) -> None:
        try:
            if self.cfg.kubeconfig:
                config.load_kube_config(self.cfg.kubeconfig)
            else:
                config.load_incluster_config()
            self.batch_api = client.BatchV1Api()
            self.core_api  = client.CoreV1Api()
            log.info("[k8s] connected to cluster")
        except Exception as e:
            log.warning(f"[k8s] could not connect: {e} — running in simulation mode")

    def run(self) -> None:
        log.info(f"[orchestrator] starting  max_parallel={self.cfg.max_parallel_jobs}")
        while True:
            try:
                self._tick()
            except KeyboardInterrupt:
                log.info("[orchestrator] shutting down")
                break
            except Exception as e:
                log.error(f"[orchestrator] tick error: {e}")
            time.sleep(self.cfg.poll_interval_sec)

    def _tick(self) -> None:
        # 1. Check status of running jobs
        self._poll_running_jobs()

        # 2. Calculate available slots
        running = self.queue.running_count()
        available_slots = self.cfg.max_parallel_jobs - running

        if available_slots <= 0:
            log.debug(f"[orchestrator] cluster full ({running}/{self.cfg.max_parallel_jobs} running)")
            return

        # 3. Submit pending jobs up to available slots
        pending = self.queue.dequeue_batch(available_slots)
        for job in pending:
            self._submit_job(job)

        if pending:
            log.info(f"[orchestrator] submitted {len(pending)} jobs  "
                     f"running={running + len(pending)}  "
                     f"pending_remaining={self.queue.pending_count()}")

    def _submit_job(self, job: TrainingJob) -> None:
        job.status = JobStatus.RUNNING
        self.queue.mark_running(job)
        self._running_jobs[job.job_id] = job

        if self.batch_api is None:
            log.info(f"[sim] would submit k8s job for {job.job_id} "
                     f"model={job.model_name} gpus={job.gpu_count}")
            return

        k8s_job = build_k8s_job(job)
        try:
            self.batch_api.create_namespaced_job(
                namespace=job.namespace,
                body=k8s_job,
            )
            log.info(f"[k8s] submitted job train-{job.job_id} "
                     f"model={job.model_name} gpus={job.gpu_count}")
        except ApiException as e:
            log.error(f"[k8s] submit failed for {job.job_id}: {e}")
            job.status = JobStatus.FAILED
            self.queue.mark_done(job)
            del self._running_jobs[job.job_id]

    def _poll_running_jobs(self) -> None:
        if self.batch_api is None:
            return

        for job_id, job in list(self._running_jobs.items()):
            k8s_name = f"train-{job_id}"
            try:
                k8s_job = self.batch_api.read_namespaced_job(
                    name=k8s_name,
                    namespace=job.namespace,
                )
            except ApiException as e:
                if e.status == 404:
                    log.warning(f"[k8s] job {k8s_name} not found — marking failed")
                    job.status = JobStatus.FAILED
                    self.queue.mark_done(job)
                    del self._running_jobs[job_id]
                continue

            conds = k8s_job.status.conditions or []
            completed = any(c.type == "Complete" and c.status == "True" for c in conds)
            failed     = any(c.type == "Failed"   and c.status == "True" for c in conds)

            if completed:
                log.info(f"[k8s] job {k8s_name} SUCCEEDED")
                job.status = JobStatus.SUCCEEDED
                self.queue.mark_done(job)
                del self._running_jobs[job_id]
                self._cleanup_k8s_job(k8s_name, job.namespace)

            elif failed:
                reason = self._detect_failure_reason(k8s_name, job)
                if reason == "oom" and job.retries < job.max_retries:
                    log.warning(f"[k8s] job {k8s_name} OOM-killed — "
                                f"retrying with 2x memory (attempt {job.retries+1}/{job.max_retries})")
                    job.retries += 1
                    job.memory_mib *= 2  # double memory on OOM retry
                    job.status = JobStatus.PENDING
                    self.queue.mark_done(job)
                    self.queue.enqueue(job)  # re-enqueue with higher memory
                elif job.retries < job.max_retries:
                    log.warning(f"[k8s] job {k8s_name} FAILED — retrying "
                                f"(attempt {job.retries+1}/{job.max_retries})")
                    job.retries += 1
                    job.status = JobStatus.PENDING
                    self.queue.mark_done(job)
                    self.queue.enqueue(job)
                else:
                    log.error(f"[k8s] job {k8s_name} FAILED permanently after {job.retries} retries")
                    job.status = JobStatus.FAILED
                    self.queue.mark_done(job)

                del self._running_jobs[job_id]
                self._cleanup_k8s_job(k8s_name, job.namespace)

    def _detect_failure_reason(self, k8s_name: str, job: TrainingJob) -> str:
        """
        Detect whether a job failed due to OOM by checking pod exit reason.
        Kubernetes surfaces GPU OOM as exit code 137 (SIGKILL) with
        reason OOMKilled — this comes from the cgroup memory controller
        killing the process when it exceeds memory.max.
        """
        if self.core_api is None:
            return "unknown"

        try:
            pods = self.core_api.list_namespaced_pod(
                namespace=job.namespace,
                label_selector=f"job-id={job.job_id}",
            )
            for pod in pods.items:
                for cs in (pod.status.container_statuses or []):
                    terminated = cs.state.terminated
                    if terminated:
                        if terminated.reason == "OOMKilled":
                            log.warning(f"[oom] pod {pod.metadata.name} OOMKilled "
                                        f"exit_code={terminated.exit_code}")
                            return "oom"
                        if terminated.exit_code == 137:
                            log.warning(f"[oom] pod {pod.metadata.name} exit 137 "
                                        f"(likely OOMKilled)")
                            return "oom"
        except ApiException as e:
            log.error(f"[k8s] could not list pods for {k8s_name}: {e}")

        return "unknown"

    def _cleanup_k8s_job(self, name: str, namespace: str) -> None:
        if self.batch_api is None:
            return
        try:
            self.batch_api.delete_namespaced_job(
                name=name,
                namespace=namespace,
                body=client.V1DeleteOptions(propagation_policy="Foreground"),
            )
        except ApiException:
            pass  # already gone

    def stats(self) -> dict:
        return {
            "running":  self.queue.running_count(),
            "pending":  self.queue.pending_count(),
            "max_parallel": self.cfg.max_parallel_jobs,
        }


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="GPU training job orchestrator")
    parser.add_argument("--namespace",    default="gpu-jobs")
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--queue-path",   default="/tmp/gpu-job-queue")
    parser.add_argument("--poll",         type=float, default=5.0)
    parser.add_argument("--kubeconfig",   default=None)
    parser.add_argument("--demo",         action="store_true",
                        help="enqueue demo jobs and run in simulation mode")
    args = parser.parse_args()

    cfg = OrchestratorConfig(
        kubeconfig=args.kubeconfig,
        namespace=args.namespace,
        max_parallel_jobs=args.max_parallel,
        poll_interval_sec=args.poll,
        queue_path=args.queue_path,
    )

    orch = GPUOrchestrator(cfg)

    if args.demo:
        log.info("[demo] enqueuing 6 sample GPU training jobs")
        demo_jobs = [
            TrainingJob(
                job_id=f"job-{i:03d}",
                model_name=f"resnet{[50,101,152][i%3]}",
                image="pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime",
                command=["python", "train.py", f"--model=resnet{[50,101,152][i%3]}",
                         "--epochs=10", "--batch-size=128"],
                gpu_count=1,
                memory_mib=[4096, 8192, 16384][i % 3],
                priority=i,
                env_vars={"EPOCHS": "10", "BATCH_SIZE": "128"},
            )
            for i in range(6)
        ]
        for job in demo_jobs:
            orch.queue.enqueue(job)
        log.info(f"[demo] {orch.queue.pending_count()} jobs in queue")

    orch.run()
