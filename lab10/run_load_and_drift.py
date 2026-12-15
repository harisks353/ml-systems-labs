import json
import os
import subprocess
import sys
import time
import urllib.request
import numpy as np
import pandas as pd


def wait_for_server(url: str, timeout: float = 20.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.3)
    raise RuntimeError("FastAPI server failed to start in time.")


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


if __name__ == "__main__":
    os.makedirs("lab10/results", exist_ok=True)
    os.makedirs("lab10/logs", exist_ok=True)
    if os.path.exists("lab10/logs/requests.jsonl"):
        os.remove("lab10/logs/requests.jsonl")

    py_exe = sys.executable
    locust_exe = os.path.join(os.path.dirname(py_exe), "locust.exe")

    server = subprocess.Popen(
        [py_exe, "-m", "uvicorn", "lab10.app.main:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "error"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    try:
        wait_for_server("http://127.0.0.1:8000/health")
        print("FastAPI server is live at http://127.0.0.1:8000")

        # =====================================================================
        # Task 4: Locust Load Test across Concurrency [1, 10, 50, 100]
        # =====================================================================
        print("\n=== Task 4: Locust Load Test (Concurrency: 1, 10, 50, 100) ===")
        concurrencies = [1, 10, 50, 100]
        load_rows = []

        for users in concurrencies:
            prefix = f"lab10/results/locust_u{users}"
            spawn_rate = min(users, 25)
            subprocess.run(
                [
                    locust_exe,
                    "-f", "lab10/locustfile.py",
                    "--headless",
                    "-u", str(users),
                    "-r", str(spawn_rate),
                    "-t", "8s",
                    "--host", "http://127.0.0.1:8000",
                    "--csv", prefix,
                    "--only-summary",
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            stats = pd.read_csv(f"{prefix}_stats.csv")
            agg = stats[stats["Name"] == "Aggregated"].iloc[0]
            load_rows.append({
                "Concurrency_Users": users,
                "Requests": int(agg["Request Count"]),
                "Failures": int(agg["Failure Count"]),
                "RPS": round(float(agg["Requests/s"]), 1),
                "p50_ms": round(float(agg["50%"]), 2),
                "p95_ms": round(float(agg["95%"]), 2),
                "p99_ms": round(float(agg["99%"]), 2),
            })

        df_load = pd.DataFrame(load_rows)
        df_load.to_csv("lab10/results/load_test_summary.csv", index=False)
        print(df_load.to_string(index=False))

        # =====================================================================
        # Task 6: Request Logging & Simulated Drift Detection (KS Test)
        # =====================================================================
        print("\n=== Task 6: Drift Detection Simulation (KS Test, alert if p < 0.01) ===")
        rng = np.random.default_rng(42)

        # Restart fresh server to isolate drift window cleanly
        server.terminate()
        server.wait(timeout=5)
        server = subprocess.Popen(
            [py_exe, "-m", "uvicorn", "lab10.app.main:app", "--host", "127.0.0.1", "--port", "8000", "--log-level", "error"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        wait_for_server("http://127.0.0.1:8000/health")

        # 1. Send 30 nominal requests (matching Fashion-MNIST normalized distribution ~ N(0.0, 0.25))
        for _ in range(30):
            img_nom = rng.normal(0.0, 0.25, size=(28, 28)).clip(-2.5, 2.5).astype(np.float32).tolist()
            post_json("http://127.0.0.1:8000/predict", {"image": img_nom})

        nominal_status = get_json("http://127.0.0.1:8000/drift")
        print("Phase 1 (30 Nominal Requests):", json.dumps(nominal_status))

        # 2. Simulate brightness shift drift (+1.5 mean shift) across 50 requests
        for _ in range(50):
            img_drift = rng.normal(1.5, 0.25, size=(28, 28)).clip(-2.5, 2.8).astype(np.float32).tolist()
            post_json("http://127.0.0.1:8000/predict", {"image": img_drift})

        drifted_status = get_json("http://127.0.0.1:8000/drift")
        print("Phase 2 (After +1.5 Mean Shift Drift):", json.dumps(drifted_status))

        with open("lab10/results/drift_report.json", "w", encoding="utf-8") as f:
            json.dump({"nominal": nominal_status, "drifted": drifted_status}, f, indent=2)

        # Show sample lines from logs/requests.jsonl
        with open("lab10/logs/requests.jsonl", "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        print(f"\nTotal logged requests in lab10/logs/requests.jsonl: {len(lines)}")
        print("First log entry:", lines[0])
        print("Last (drifted) log entry:", lines[-1])

    finally:
        server.terminate()
        server.wait(timeout=5)