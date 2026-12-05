"""Empirical latency, concurrency, batch throughput, and robustness benchmarking suite.

Boots the live FastAPI Uvicorn server on localhost, fires real unseen chronological test
transactions over HTTP, records end-to-end p50/p95/p99 latency and throughput, executes
edge-case & fallback stress tests, and generates charts + JSON telemetry.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BENCHMARK_REPORT_PATH, CHARTS_DIR, RAW_FEATURES
from src.data_pipeline import load_raw_dataset, temporal_train_val_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("benchmark")


def _wait_for_health(base_url: str, timeout_sec: float = 25.0) -> Dict:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            resp = httpx.get(f"{base_url}/health", timeout=2.0)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"FastAPI server did not become healthy at {base_url} within {timeout_sec}s.")


def _percentiles(values: List[float]) -> Dict[str, float]:
    arr = np.array(values, dtype=float)
    return {
        "count": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _row_to_payload(row_dict: Dict, txn_id: str) -> Dict:
    payload = {"transaction_id": txn_id}
    for col in RAW_FEATURES:
        payload[col] = float(row_dict[col])
    return payload


def run_benchmark(
    port: int = 8765,
    n_sequential: int = 300,
    n_concurrent_workers: int = 8,
    n_concurrent_per_worker: int = 50,
    n_batch_calls: int = 20,
    batch_size: int = 250,
) -> Dict:
    """Launch uvicorn, execute empirical benchmarks & edge-case tests, and save results."""
    df = load_raw_dataset()
    _, _, test_df, _ = temporal_train_val_test_split(df)
    sample_records = test_df[RAW_FEATURES].iloc[: max(n_sequential, batch_size, 500)].to_dict(orient="records")

    base_url = f"http://127.0.0.1:{port}"
    server_cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "serving.app:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]

    logger.info("Starting local FastAPI server on %s ...", base_url)
    proc = subprocess.Popen(
        server_cmd,
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        health_info = _wait_for_health(base_url)
        logger.info("Server healthy: %s", health_info)

        with httpx.Client(base_url=base_url, timeout=15.0) as client:
            # 1. Warmup (20 requests)
            for i in range(20):
                r = client.post("/predict", json=_row_to_payload(sample_records[i], f"warmup-{i}"))
                r.raise_for_status()

            # 2. Sequential Online Latency Profile (n_sequential requests)
            seq_e2e_ms: List[float] = []
            seq_server_ms: List[float] = []
            t_seq_start = time.perf_counter()
            for i in range(n_sequential):
                payload = _row_to_payload(sample_records[i % len(sample_records)], f"seq-{i}")
                t0 = time.perf_counter()
                resp = client.post("/predict", json=payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                resp.raise_for_status()
                body = resp.json()
                seq_e2e_ms.append(elapsed_ms)
                seq_server_ms.append(float(body["latency_ms"]))
            seq_total_sec = time.perf_counter() - t_seq_start
            seq_rps = n_sequential / seq_total_sec
            logger.info(
                "Sequential (%d reqs) | E2E p50=%.2fms p95=%.2fms p99=%.2fms | %.1f req/s",
                n_sequential,
                np.percentile(seq_e2e_ms, 50),
                np.percentile(seq_e2e_ms, 95),
                np.percentile(seq_e2e_ms, 99),
                seq_rps,
            )

            # 3. Concurrent Load Profile (workers x requests)
            total_conc = n_concurrent_workers * n_concurrent_per_worker
            conc_e2e_ms: List[float] = []
            conc_errors = 0

            def _worker(worker_id: int) -> List[float]:
                lats = []
                with httpx.Client(base_url=base_url, timeout=15.0) as w_client:
                    for j in range(n_concurrent_per_worker):
                        idx = (worker_id * n_concurrent_per_worker + j) % len(sample_records)
                        payload = _row_to_payload(sample_records[idx], f"conc-{worker_id}-{j}")
                        t0 = time.perf_counter()
                        r = w_client.post("/predict", json=payload)
                        dt = (time.perf_counter() - t0) * 1000.0
                        if r.status_code == 200:
                            lats.append(dt)
                return lats

            t_conc_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=n_concurrent_workers) as pool:
                futures = [pool.submit(_worker, w) for w in range(n_concurrent_workers)]
                for fut in as_completed(futures):
                    res_lats = fut.result()
                    conc_e2e_ms.extend(res_lats)
            conc_total_sec = time.perf_counter() - t_conc_start
            conc_errors = total_conc - len(conc_e2e_ms)
            conc_rps = len(conc_e2e_ms) / conc_total_sec
            logger.info(
                "Concurrent (%dx%d=%d reqs) | E2E p50=%.2fms p95=%.2fms p99=%.2fms | %.1f req/s | errors=%d",
                n_concurrent_workers,
                n_concurrent_per_worker,
                total_conc,
                np.percentile(conc_e2e_ms, 50),
                np.percentile(conc_e2e_ms, 95),
                np.percentile(conc_e2e_ms, 99),
                conc_rps,
                conc_errors,
            )

            # 4. Micro-Batch Throughput Benchmark
            batch_payload = {
                "transactions": [
                    _row_to_payload(sample_records[i % len(sample_records)], f"batch-{i}")
                    for i in range(batch_size)
                ]
            }
            batch_e2e_ms: List[float] = []
            t_batch_start = time.perf_counter()
            for _ in range(n_batch_calls):
                t0 = time.perf_counter()
                resp = client.post("/predict/batch", json=batch_payload)
                dt = (time.perf_counter() - t0) * 1000.0
                resp.raise_for_status()
                batch_e2e_ms.append(dt)
            batch_total_sec = time.perf_counter() - t_batch_start
            total_batch_records = n_batch_calls * batch_size
            batch_records_per_sec = total_batch_records / batch_total_sec
            logger.info(
                "Micro-Batch (%d calls x %d recs) | p50=%.2fms p95=%.2fms | %.0f records/sec",
                n_batch_calls,
                batch_size,
                np.percentile(batch_e2e_ms, 50),
                np.percentile(batch_e2e_ms, 95),
                batch_records_per_sec,
            )

            # 5. Robustness & Edge-Case Verification Matrix
            base_valid = _row_to_payload(sample_records[0], "edge-base")
            edge_cases = []

            # Case A: Missing 5 optional PCA features
            missing_payload = dict(base_valid)
            for k in ["V3", "V7", "V11", "V19", "V25"]:
                missing_payload[k] = None
            r_miss = client.post("/predict", json=missing_payload)
            edge_cases.append(
                {
                    "case": "Missing 5 PCA Features (Nulls)",
                    "expected_http": 200,
                    "actual_http": r_miss.status_code,
                    "scoring_mode": r_miss.json().get("scoring_mode"),
                    "warnings": r_miss.json().get("warnings", []),
                    "passed": r_miss.status_code == 200 and any("missing_features_imputed:5" in w for w in r_miss.json().get("warnings", [])),
                }
            )

            # Case B: Extreme Numeric Outlier ($500,000 + V14=-45)
            outlier_payload = dict(base_valid, Amount=500000.0, V14=-45.0)
            r_out = client.post("/predict", json=outlier_payload)
            edge_cases.append(
                {
                    "case": "Extreme Outlier (Amount=$500k, V14=-45)",
                    "expected_http": 200,
                    "actual_http": r_out.status_code,
                    "scoring_mode": r_out.json().get("scoring_mode"),
                    "warnings": r_out.json().get("warnings", []),
                    "passed": r_out.status_code == 200 and len(r_out.json().get("warnings", [])) >= 2,
                }
            )

            # Case C: Malformed Type (string for Amount)
            bad_type = dict(base_valid, Amount="not_a_number")
            r_bad = client.post("/predict", json=bad_type)
            edge_cases.append(
                {
                    "case": "Malformed Type (Amount='not_a_number')",
                    "expected_http": 422,
                    "actual_http": r_bad.status_code,
                    "scoring_mode": "rejected",
                    "warnings": [r_bad.json().get("error", "")],
                    "passed": r_bad.status_code == 422,
                }
            )

            # Case D: Negative Transaction Amount
            neg_amt = dict(base_valid, Amount=-125.0)
            r_neg = client.post("/predict", json=neg_amt)
            edge_cases.append(
                {
                    "case": "Negative Amount (Amount=-125.0)",
                    "expected_http": 422,
                    "actual_http": r_neg.status_code,
                    "scoring_mode": "rejected",
                    "warnings": [r_neg.json().get("error", "")],
                    "passed": r_neg.status_code == 422,
                }
            )

            # Case E: Unknown / Extra Field Injection
            extra_col = dict(base_valid, unauthorized_extra=999)
            r_ext = client.post("/predict", json=extra_col)
            edge_cases.append(
                {
                    "case": "Schema Drift (Unexpected Extra Field)",
                    "expected_http": 422,
                    "actual_http": r_ext.status_code,
                    "scoring_mode": "rejected",
                    "warnings": [r_ext.json().get("error", "")],
                    "passed": r_ext.status_code == 422,
                }
            )

            # Case F: Simulated Primary Model Failure -> Heuristic Fallback
            r_fb = client.post(
                "/predict",
                json=dict(base_valid, V14=-10.0, V17=-8.0),
                headers={"X-Simulate-Model-Failure": "true"},
            )
            edge_cases.append(
                {
                    "case": "Fault Injection -> Heuristic Fallback",
                    "expected_http": 200,
                    "actual_http": r_fb.status_code,
                    "scoring_mode": r_fb.json().get("scoring_mode"),
                    "warnings": r_fb.json().get("warnings", []),
                    "passed": r_fb.status_code == 200 and r_fb.json().get("scoring_mode") == "heuristic_fallback",
                }
            )

            metrics_snapshot = client.get("/metrics").json()

    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    # Plot latency distribution chart
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=220)
    seq_stats = _percentiles(seq_e2e_ms)
    conc_stats = _percentiles(conc_e2e_ms)

    ax1.hist(seq_e2e_ms, bins=30, color="#2563EB", alpha=0.80, edgecolor="white")
    ax1.axvline(seq_stats["p50_ms"], color="#059669", linestyle="--", linewidth=1.6, label=f"p50 = {seq_stats['p50_ms']:.2f} ms")
    ax1.axvline(seq_stats["p95_ms"], color="#D97706", linestyle="--", linewidth=1.6, label=f"p95 = {seq_stats['p95_ms']:.2f} ms")
    ax1.axvline(seq_stats["p99_ms"], color="#DC2626", linestyle=":", linewidth=1.8, label=f"p99 = {seq_stats['p99_ms']:.2f} ms")
    ax1.set_title(f"Online /predict Latency Distribution (n={n_sequential})")
    ax1.set_xlabel("End-to-End HTTP Latency (ms)")
    ax1.set_ylabel("Request Count")
    ax1.legend(loc="upper right", fontsize=8.3)

    categories = ["p50", "p95", "p99"]
    seq_vals = [seq_stats["p50_ms"], seq_stats["p95_ms"], seq_stats["p99_ms"]]
    conc_vals = [conc_stats["p50_ms"], conc_stats["p95_ms"], conc_stats["p99_ms"]]
    x = np.arange(len(categories))
    w = 0.34
    b1 = ax2.bar(x - w / 2, seq_vals, w, label=f"Sequential ({seq_rps:.0f} req/s)", color="#1D4ED8")
    b2 = ax2.bar(x + w / 2, conc_vals, w, label=f"{n_concurrent_workers}x Concurrent ({conc_rps:.0f} req/s)", color="#0EA5E9")
    ax2.axhline(50.0, color="#D97706", linestyle="--", linewidth=1.2, label="SLA Warning (50 ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.set_ylabel("End-to-End Latency (ms)")
    ax2.set_title("Latency Percentiles: Sequential vs. Concurrent Load")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax2.legend(loc="upper left", fontsize=8.0)

    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "latency_profile.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    report = {
        "health_snapshot": health_info,
        "sequential_online": {
            "e2e_http": seq_stats,
            "server_inference": _percentiles(seq_server_ms),
            "throughput_rps": round(seq_rps, 2),
        },
        "concurrent_load": {
            "workers": n_concurrent_workers,
            "total_requests": total_conc,
            "errors": conc_errors,
            "e2e_http": conc_stats,
            "throughput_rps": round(conc_rps, 2),
        },
        "micro_batch": {
            "batch_calls": n_batch_calls,
            "batch_size": batch_size,
            "total_records": total_batch_records,
            "e2e_http": _percentiles(batch_e2e_ms),
            "throughput_records_per_sec": round(batch_records_per_sec, 1),
        },
        "edge_case_matrix": edge_cases,
        "final_service_metrics": metrics_snapshot,
    }
    BENCHMARK_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved empirical benchmark report to %s", BENCHMARK_REPORT_PATH)
    return report


if __name__ == "__main__":
    run_benchmark()
