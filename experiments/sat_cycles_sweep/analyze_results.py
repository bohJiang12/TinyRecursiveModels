"""
Analyze SAT cycles sweep experiment results and generate plots.

Usage:
    python analyze_results.py --checkpoint-base /path/to/checkpoints
    python analyze_results.py --checkpoint-base /path/to/checkpoints --output-dir ./results
"""

import argparse
import json
import os
import re
from glob import glob
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


# Experiment matrix
H_CYCLES_VALUES = [2, 3, 4]
L_CYCLES_VALUES = [4, 6, 8]


def find_latest_result(checkpoint_dir: str) -> Optional[Dict]:
    """Find the latest submission.json in a checkpoint directory."""
    pattern = os.path.join(checkpoint_dir, "evaluator_SAT_step_*/submission.json")
    result_files = glob(pattern)

    if not result_files:
        return None

    def extract_step(path: str) -> int:
        match = re.search(r"step_(\d+)", path)
        return int(match.group(1)) if match else 0

    latest_file = max(result_files, key=extract_step)

    with open(latest_file, "r") as f:
        return json.load(f)


def collect_results(checkpoint_base: str) -> Dict[Tuple[int, int], Dict]:
    """Collect results from all experiments."""
    results = {}

    for h in H_CYCLES_VALUES:
        for l in L_CYCLES_VALUES:
            exp_name = f"sat-trm-h{h}_l{l}"
            checkpoint_dir = os.path.join(checkpoint_base, exp_name)

            metrics = find_latest_result(checkpoint_dir)
            if metrics:
                results[(h, l)] = metrics
                print(f"Found H={h}, L={l}: token_acc={metrics.get('sat/token_accuracy', 'N/A'):.4f}")
            else:
                print(f"Missing H={h}, L={l}")

    return results


def plot_bar(results: Dict[Tuple[int, int], Dict], metric_key: str, title: str, ylabel: str, output_path: str):
    """Create a grouped bar chart."""
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(H_CYCLES_VALUES))
    width = 0.25
    colors = ["#2ecc71", "#3498db", "#9b59b6"]

    for i, l in enumerate(L_CYCLES_VALUES):
        values = [results.get((h, l), {}).get(metric_key, 0) for h in H_CYCLES_VALUES]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, values, width, label=f"L_cycles={l}", color=colors[i])

        for bar, val in zip(bars, values):
            if val > 0:
                ax.annotate(f"{val:.3f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    ax.set_xlabel("H_cycles", fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels([f"H={h}" for h in H_CYCLES_VALUES])
    ax.legend(title="L_cycles")
    ax.set_ylim(0, 1.0)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def plot_heatmap(results: Dict[Tuple[int, int], Dict], metric_key: str, title: str, output_path: str):
    """Create a heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))

    data = np.array([[results.get((h, l), {}).get(metric_key, np.nan) for l in L_CYCLES_VALUES] for h in H_CYCLES_VALUES])

    im = ax.imshow(data, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
    fig.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(len(L_CYCLES_VALUES)))
    ax.set_yticks(np.arange(len(H_CYCLES_VALUES)))
    ax.set_xticklabels([f"L={l}" for l in L_CYCLES_VALUES])
    ax.set_yticklabels([f"H={h}" for h in H_CYCLES_VALUES])
    ax.set_xlabel("L_cycles", fontsize=12)
    ax.set_ylabel("H_cycles", fontsize=12)
    ax.set_title(title, fontsize=14)

    for i, h in enumerate(H_CYCLES_VALUES):
        for j, l in enumerate(L_CYCLES_VALUES):
            val = data[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        color="white" if val < 0.5 else "black", fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Analyze SAT cycles sweep results")
    parser.add_argument("--checkpoint-base", type=str, required=True, help="Base directory for checkpoints")
    parser.add_argument("--output-dir", type=str, default=".", help="Directory to save plots")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Collecting results...")
    results = collect_results(args.checkpoint_base)

    if not results:
        print("No results found!")
        return

    print(f"\nFound {len(results)}/{len(H_CYCLES_VALUES) * len(L_CYCLES_VALUES)} experiments\n")

    # Generate plots
    plot_bar(results, "sat/token_accuracy", "Token Accuracy by H_cycles and L_cycles", "Token Accuracy",
             os.path.join(args.output_dir, "token_accuracy_bar.png"))
    plot_bar(results, "sat/satisfiability_rate", "Satisfiability Rate by H_cycles and L_cycles", "Satisfiability Rate",
             os.path.join(args.output_dir, "satisfiability_rate_bar.png"))
    plot_heatmap(results, "sat/token_accuracy", "Token Accuracy Heatmap",
                 os.path.join(args.output_dir, "token_accuracy_heatmap.png"))
    plot_heatmap(results, "sat/satisfiability_rate", "Satisfiability Rate Heatmap",
                 os.path.join(args.output_dir, "satisfiability_rate_heatmap.png"))

    print("\nDone!")


if __name__ == "__main__":
    main()
