"""Run several train.py commands in parallel, one per GPU (e.g. Kaggle "GPU T4 x2").

Each GPU runs one job at a time (CUDA_VISIBLE_DEVICES is set per job). A job that has
not started by `deadline` is skipped, so a session never starts a run it cannot finish.
Console output of each job goes to <console_dir>/<name>.txt.
"""
import os
import subprocess
import time

SHOW = ("GPU:", "learning curve:", "run_id=", "epoch ", "early stopping", "wrote ", "skip:",
        "Error", "error", "Traceback")


def run_parallel(jobs, gpus, console_dir, deadline=None, poll=10, show=True):
    """jobs: list of (name, argv). gpus: list of GPU ids, or [None] for no GPU pinning.
    Returns {name: return code}, with None for jobs skipped because of the deadline."""
    os.makedirs(console_dir, exist_ok=True)
    queue, free, running, results = list(jobs), list(gpus), [], {}
    while queue or running:
        while queue and free:
            name, argv = queue.pop(0)
            if deadline is not None and time.time() > deadline:
                results[name] = None
                if show:
                    print(f"[not started: out of session time] {name}", flush=True)
                continue
            gpu = free.pop(0)
            env = dict(os.environ)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log_path = os.path.join(console_dir, f"{name}.txt")
            log = open(log_path, "w", encoding="utf-8")
            proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, env=env)
            running.append((name, gpu, proc, log, log_path))
            if show:
                print(f"[start gpu={gpu}] {name}", flush=True)
        still = []
        for name, gpu, proc, log, log_path in running:
            if proc.poll() is None:
                still.append((name, gpu, proc, log, log_path))
                continue
            log.close()
            free.append(gpu)
            results[name] = proc.returncode
            if show:
                print(f"[done rc={proc.returncode}] {name}", flush=True)
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    lines = [l.rstrip() for l in f if l.startswith(SHOW) or l.strip().startswith(SHOW)]
                for line in lines[-15:]:
                    print("    " + line, flush=True)
        running = still
        if running:
            time.sleep(poll)
    return results
