#!/usr/bin/env python3
"""ONNX export and inference benchmark.

Usage:
    python scripts/export_and_benchmark.py
    python scripts/export_and_benchmark.py --model best_model_final_enhanced.pth
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import onnxruntime as ort
import pandas as pd

from src.config import Config
from src.export_onnx import export_to_onnx


def benchmark_onnx(onnx_path, n_runs=50):
    """Benchmark ONNX inference latency and throughput."""
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
    session = ort.InferenceSession(
        onnx_path, sess_options, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    test_configs = [
        (1, 3, 224, 224),
        (4, 3, 224, 224),
        (8, 3, 224, 224),
        (16, 3, 224, 224),
    ]

    print(f"\nLoading ONNX model from: {onnx_path}")
    print("-" * 70)
    print(f"{'Batch':<12} | {'Input Size':<18} | "
          f"{'Avg Latency (ms)':<18} | {'FPS (img/s)':<12}")
    print("-" * 70)

    results = []

    for shape in test_configs:
        dummy_input = np.random.randn(*shape).astype(np.float32)

        # Warmup
        for _ in range(10):
            session.run(None, {input_name: dummy_input})

        # Benchmark
        start_time = time.time()
        for _ in range(n_runs):
            session.run(None, {input_name: dummy_input})
        end_time = time.time()

        total_time = end_time - start_time
        avg_time_ms = (total_time / n_runs) * 1000
        fps = (shape[0] * n_runs) / total_time
        img_size_str = f"{shape[2]}x{shape[3]}"

        print(f"{shape[0]:<12} | {img_size_str:<18} | "
              f"{avg_time_ms:>13.2f} ms | {fps:>10.2f}")

        results.append({
            "Batch Size": shape[0],
            "Input Size (H,W)": img_size_str,
            "Avg Latency (ms)": round(avg_time_ms, 2),
            "FPS (img/s)": round(fps, 2),
        })

    print("-" * 70)

    df_results = pd.DataFrame(results)
    print("\n=== Benchmark Results ===")
    print(df_results.to_string(index=False))

    # Save
    csv_path = os.path.join(
        Config.OUTPUT_DIR, "onnx_benchmark_results.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n[OK] Results saved to: {csv_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="ONNX export & benchmark")
    parser.add_argument(
        "--model", default="best_model_final_enhanced.pth",
        help="Model checkpoint name (in output dir)")
    parser.add_argument(
        "--skip-export", action="store_true",
        help="Skip ONNX export (use existing .onnx file)")
    args = parser.parse_args()

    model_name = args.model
    ckpt_path = os.path.join(Config.OUTPUT_DIR, model_name)
    onnx_path = os.path.join(
        Config.OUTPUT_DIR, model_name.replace(".pth", ".onnx"))

    if not args.skip_export:
        if not os.path.exists(ckpt_path):
            print(f"[ERROR] Checkpoint not found: {ckpt_path}")
            print("  Available checkpoints in output dir:")
            for f in os.listdir(Config.OUTPUT_DIR):
                if f.endswith(".pth"):
                    print(f"    {f}")
            sys.exit(1)

        print(f"Exporting {ckpt_path} -> {onnx_path}")
        export_to_onnx(ckpt_path, onnx_path)
    else:
        if not os.path.exists(onnx_path):
            print(f"[ERROR] ONNX model not found: {onnx_path}")
            sys.exit(1)

    benchmark_onnx(onnx_path)


if __name__ == "__main__":
    main()
