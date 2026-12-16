"""Send a fixed-rate stream of real HTTP prediction requests and summarize timings."""

import argparse
import csv
import hashlib
import json
import math
import platform
import statistics
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile


def samples(manifest: Path, archive: Path) -> list[tuple[str, bytes]]:
    """Choose one stable validation JPEG per class from the HW3 split."""
    with manifest.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selected = {}
    with ZipFile(archive) as images:
        for row in sorted(rows, key=lambda row: row["image_id"]):
            if (
                row["split"] == "validation"
                and row["format"] == "JPEG"
                and row["target_label"] not in selected
            ):
                selected[row["target_label"]] = (
                    row["image_id"],
                    images.read(row["archive_member"]),
                )
    if not selected:
        raise ValueError("No validation JPEGs found in the manifest")
    return [selected[label] for label in sorted(selected)]


def measure(
    url: str, payload: bytes, timeout: float, scheduled: float
) -> tuple[int | str, str, float, float, float | None, float | None]:
    request = Request(url, payload, headers={"Content-Type": "image/jpeg"}, method="POST")
    start = time.monotonic()
    try:
        try:
            response = urlopen(request, timeout=timeout)
        except HTTPError as error:
            response = error
        with response:
            code = response.status
            payload = response.read()
            elapsed = (time.monotonic() - start) * 1000
            status = json.loads(payload)["status"]
            processing = response.headers.get("X-Processing-Ms")
            inference = response.headers.get("X-Inference-Ms")
            return (
                code,
                status,
                elapsed,
                (start - scheduled) * 1000,
                None if processing is None else float(processing),
                None if inference is None else float(inference),
            )
    except (TimeoutError, URLError, OSError, ValueError, KeyError, TypeError) as error:
        elapsed = (time.monotonic() - start) * 1000
        return "error", type(error).__name__, elapsed, (start - scheduled) * 1000, None, None


def percentiles(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return {
        "p50": round(statistics.median(values), 3),
        "p95": round(ordered[math.ceil(0.95 * len(values)) - 1], 3),
        "p99": round(ordered[math.ceil(0.99 * len(values)) - 1], 3),
        "max": round(ordered[-1], 3),
    }


def rss_mib(pid: int) -> float | None:
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "rss="],
        capture_output=True,
        text=True,
        check=False,
    )
    value = result.stdout.strip()
    return int(value) / 1024 if result.returncode == 0 and value.isdigit() else None


def installed_version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--manifest", type=Path, default=Path("reports/eda/trashnet_manifest.csv"))
    parser.add_argument("--archive", type=Path, default=Path("data/raw/trashnet-resized.zip"))
    parser.add_argument("--rps", type=float, default=1)
    parser.add_argument("--seconds", type=float, default=600)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--server-pid", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        not all(
            math.isfinite(value) and value > 0 for value in (args.rps, args.seconds, args.timeout)
        )
        or args.workers < 1
        or args.warmup < 0
        or args.rps * args.seconds < 1
    ):
        parser.error("Use positive rate, duration, timeout and workers; warmup cannot be negative")

    cycle = samples(args.manifest, args.archive)
    base = args.base_url.rstrip("/")
    with urlopen(f"{base}/readyz", timeout=args.timeout) as response:
        readiness = json.load(response)
    url = f"{base}/predict"
    for i in range(args.warmup):
        result = measure(url, cycle[i % len(cycle)][1], args.timeout, time.monotonic())
        if result[0] != 200:
            raise RuntimeError(f"Warm-up failed: {result[:2]}")

    request_count = int(args.rps * args.seconds)
    started_at = datetime.now(UTC)
    memory = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = []
        start = time.monotonic()
        next_memory_sample = start
        for index in range(request_count):
            scheduled = start + index / args.rps
            time.sleep(max(0, scheduled - time.monotonic()))
            data = cycle[index % len(cycle)][1]
            pending.append(executor.submit(measure, url, data, args.timeout, scheduled))
            if args.server_pid is not None and scheduled >= next_memory_sample:
                sampled = rss_mib(args.server_pid)
                if sampled is not None:
                    memory.append(sampled)
                next_memory_sample = scheduled + 5
        results = [item.result() for item in pending]
        time.sleep(max(0, start + args.seconds - time.monotonic()))
        elapsed = time.monotonic() - start

    successes = [row for row in results if row[0] == 200]
    metrics = {
        "started_at_utc": started_at.isoformat(),
        "readiness": readiness,
        "environment": {
            "role": "client",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "fastapi": installed_version("fastapi"),
            "uvicorn": installed_version("uvicorn"),
            "torch": installed_version("torch"),
        },
        "profile": {
            "scheduled_rps": args.rps,
            "duration_s": args.seconds,
            "elapsed_s": round(elapsed, 3),
            "client_workers": args.workers,
            "timeout_s": args.timeout,
            "warmup": args.warmup,
            "payloads": [
                {"image_id": key, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                for key, data in cycle
            ],
        },
        "requests": len(results),
        "successful_rps": round(len(successes) / elapsed, 3),
        "http_status_counts": dict(Counter(str(row[0]) for row in results)),
        "response_status_counts": dict(Counter(row[1] for row in results)),
        "error_rate": (len(results) - len(successes)) / len(results),
        "loopback_ms_success": percentiles([row[2] for row in successes]),
        "dispatch_delay_ms_all": percentiles([row[3] for row in results]),
        "server_processing_ms_success": percentiles(
            [row[4] for row in successes if row[4] is not None]
        ),
        "model_inference_ms_success": percentiles(
            [row[5] for row in successes if row[5] is not None]
        ),
        "http_503_responses": sum(row[0] == 503 for row in results),
        "sampled_rss_mib": {"samples": len(memory), "max": round(max(memory), 2)}
        if memory
        else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
