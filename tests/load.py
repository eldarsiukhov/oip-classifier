"""Reproducible closed-loop HTTP benchmark, no third-party client libraries."""
import argparse
import concurrent.futures
import datetime
import http.client
import json
import math
import os
import platform
import random
import threading
import time
from pathlib import Path

TARGET = os.getenv("TARGET", "127.0.0.1:8080")
PATH = "/v2/models/mnist/infer"
HEADERS = {"Content-Type": "application/json"}


def payloads():
    conn = http.client.HTTPConnection(TARGET, timeout=5)
    conn.request("GET", PATH.removesuffix("/infer"))
    model = json.loads(conn.getresponse().read())
    conn.close()
    info, = model["inputs"]
    rng = random.Random(42)
    for index in range(64):
        pixels = [round(rng.random(), 4) for _ in range(math.prod(info["shape"]))]
        yield json.dumps({"id": str(index), "inputs": [{**info, "data": pixels}]},
                         separators=(",", ":")).encode()


def run(concurrency, seconds, bodies):
    start = [0.0]
    barrier = threading.Barrier(concurrency, action=lambda: start.__setitem__(0, time.perf_counter()))

    def worker(offset):
        latencies, errors = [], []
        conn = http.client.HTTPConnection(TARGET, timeout=5)
        barrier.wait()
        i = offset
        while time.perf_counter() < start[0] + seconds:
            index = i % len(bodies)
            i += 1
            sent = time.perf_counter()
            try:
                conn.request("POST", PATH, bodies[index], HEADERS)
                res = conn.getresponse()
                data = json.loads(res.read())
                out, = data["outputs"]
                if not (res.status == 200 and data["id"] == str(index)
                        and data["model_name"] == "mnist" and out["name"] == "logits"
                        and out["datatype"] == "FP32" and out["shape"] == [1, 10]
                        and len(out["data"]) == 10 and all(map(math.isfinite, out["data"]))):
                    raise ValueError("unexpected response")
                latencies.append(1000 * (time.perf_counter() - sent))
            except Exception as exc:
                errors.append(str(exc)[:120])
                conn.close()
                time.sleep(0.01)
        conn.close()
        return latencies, errors, time.perf_counter()

    with concurrent.futures.ThreadPoolExecutor(concurrency) as pool:
        chunks = list(pool.map(worker, range(concurrency)))
    duration = max(c[2] for c in chunks) - start[0]
    times = sorted(t for c in chunks for t in c[0])
    errors = [e for c in chunks for e in c[1]]
    if not times:
        raise RuntimeError(errors[:3])
    return {"clients": concurrency, "seconds": round(duration, 3), "success": len(times),
            "errors": len(errors), "first_error": next(iter(errors), None),
            "rps": round(len(times) / duration, 1),
            **{f"p{p}_ms": round(times[math.ceil(p * len(times) / 100) - 1], 3)
               for p in (50, 95, 99, 100)}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 4, 16, 32])
    args = parser.parse_args()
    bodies = list(payloads())
    report = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "commit": os.getenv("GITHUB_SHA"), "arch": platform.machine(),
              "host_cpus": os.cpu_count(), "target": TARGET,
              "payload_bytes_mean": round(sum(map(len, bodies)) / len(bodies)),
              "warmup_seconds": args.warmup, "results": []}
    run(4, args.warmup, bodies)
    for clients in args.clients:
        stats = run(clients, args.seconds, bodies)
        print(stats, flush=True)
        report["results"].append(stats)
    Path("benchmark.json").write_text(json.dumps(report, indent=2) + "\n")
    if any(row["errors"] for row in report["results"]):
        raise SystemExit("Some requests failed")
