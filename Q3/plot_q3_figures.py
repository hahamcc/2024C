"""Generate final paper figures for Question 3.

The script reads frozen Q3 JSON outputs only. It does not change the model
result files or run any optimizer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager


Q3_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = Q3_DIR / "output"
DEFAULT_EVALUATION = OUTPUT_DIR / "q3_final_evaluation_400.json"
DEFAULT_PLAN_SUMMARY = OUTPUT_DIR / "q3_final_plan_summary.json"
DEFAULT_FIGURE_DIR = OUTPUT_DIR / "figures"

SCHEME_LABELS = {
    "q2_final": "第二问方案",
    "q3_stage1_mean": "第三问最终方案",
    "q3_stage2_cvar": "第二阶段候选方案",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def setup_chinese_font() -> dict:
    """Configure a Chinese-capable matplotlib font when one is available."""
    candidates = [
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttf"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    ]
    chosen_path: str | None = None
    chosen_name = "DejaVu Sans"
    for path in candidates:
        if path.exists():
            font_manager.fontManager.addfont(str(path))
            chosen_path = str(path)
            chosen_name = font_manager.FontProperties(fname=str(path)).get_name()
            break

    plt.rcParams.update(
        {
            "font.sans-serif": [chosen_name, "Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.dpi": 140,
            "savefig.dpi": 300,
        }
    )
    return {"font_name": chosen_name, "font_path": chosen_path}


def extract_profit_data(evaluation: dict) -> dict[str, np.ndarray]:
    records = evaluation.get("scenario_profit_records", {})
    output: dict[str, np.ndarray] = {}
    for key in ("q2_final", "q3_stage1_mean", "q3_stage2_cvar"):
        rows = records.get(key)
        if rows is None:
            raise KeyError(f"Missing scenario_profit_records.{key}")
        if len(rows) != 400:
            raise ValueError(f"{key} must contain 400 records, got {len(rows)}")
        profits = np.array([float(row["profit_yuan"]) / 10000.0 for row in rows], dtype=float)
        if np.any(profits <= 0):
            raise ValueError(f"{key} contains non-positive profits")
        output[key] = profits
    return output


def extract_profit_metrics(evaluation: dict) -> dict:
    comparison = evaluation["comparisons"]["q3_stage1_minus_q2_final"]
    differences = comparison["metric_differences_yuan"]
    paired = comparison["paired_profit_difference"]
    return {
        "mean_diff_wan_yuan": differences["mean_profit_yuan"] / 10000.0,
        "worst_diff_wan_yuan": differences["worst_profit_yuan"] / 10000.0,
        "cvar20_diff_wan_yuan": differences["lower_tail_cvar_yuan"] / 10000.0,
        "q3_higher_count": int(paired["candidate_higher_count"]),
        "q2_higher_count": int(paired["reference_higher_count"]),
    }


def extract_main_crop_area_changes(plan_summary: dict) -> list[dict]:
    structure = plan_summary["q3_minus_q2_structure"]
    increases = structure["largest_total_crop_area_increases"][:3]
    decreases = structure["largest_total_crop_area_decreases"][:4]
    rows = increases + decreases
    required = {"crop_id", "crop_name", "q3_minus_q2_area_mu"}
    for row in rows:
        missing = required - row.keys()
        if missing:
            raise KeyError(f"Missing fields in crop area change row: {sorted(missing)}")
    return [
        {
            "crop_id": int(row["crop_id"]),
            "crop_name": str(row["crop_name"]),
            "q3_minus_q2_area_mu": float(row["q3_minus_q2_area_mu"]),
        }
        for row in rows
    ]


def plot_profit_distribution(profit_data: dict[str, np.ndarray], metrics: dict, output_base: Path) -> dict:
    fig, ax = plt.subplots(figsize=(9.4, 5.3))
    scheme_keys = ["q2_final", "q3_stage1_mean", "q3_stage2_cvar"]
    data = [profit_data[key] for key in scheme_keys]
    labels = [SCHEME_LABELS[key] for key in scheme_keys]
    colors = ["#9AA5B1", "#2563A6", "#D97706"]

    box = ax.boxplot(
        data,
        orientation="horizontal",
        tick_labels=labels,
        widths=0.5,
        patch_artist=True,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "#F59E0B", "markeredgecolor": "#7C2D12", "markersize": 6},
        medianprops={"color": "#111827", "linewidth": 1.5},
        whiskerprops={"color": "#4B5563", "linewidth": 1.1},
        capprops={"color": "#4B5563", "linewidth": 1.1},
    )
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)
        patch.set_edgecolor("#374151")

    ax.set_title("400个独立情景下不同方案利润分布", fontsize=15, pad=12)
    ax.set_xlabel("总利润（万元）", fontsize=11)
    ax.set_ylabel("")
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)

    note = (
        "Q3 - Q2：\n"
        f"平均利润 +{metrics['mean_diff_wan_yuan']:.2f} 万元\n"
        f"最差利润 +{metrics['worst_diff_wan_yuan']:.2f} 万元\n"
        f"CVaR(20%) +{metrics['cvar20_diff_wan_yuan']:.2f} 万元\n"
        f"逐情景更高：{metrics['q3_higher_count']}/400\n"
        "第二阶段为未采纳候选"
    )
    ax.text(
        0.985,
        0.05,
        note,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color="#111827",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#F9FAFB", "edgecolor": "#D1D5DB", "linewidth": 0.8},
    )
    fig.tight_layout()
    png = output_base.with_suffix(".png")
    pdf = output_base.with_suffix(".pdf")
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def plot_main_crop_area_change(crop_changes: list[dict], output_base: Path) -> dict:
    names = [row["crop_name"] for row in crop_changes]
    values = np.array([float(row["q3_minus_q2_area_mu"]) for row in crop_changes], dtype=float)
    colors = ["#2563A6" if value >= 0 else "#D97706" for value in values]

    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    x = np.arange(len(names))
    bars = ax.bar(x, values, color=colors, width=0.62, edgecolor="#374151", linewidth=0.5)

    ax.axhline(0, color="#111827", linewidth=1.0)
    ax.set_title("第三问方案相对第二问方案的主要作物面积变化", fontsize=15, pad=12)
    ax.set_xlabel("作物", fontsize=11)
    ax.set_ylabel("面积变化（亩，Q3 - Q2）", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=10)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    ax.set_axisbelow(True)

    y_span = max(abs(values.min()), abs(values.max()), 1.0)
    ax.set_ylim(values.min() - 0.18 * y_span, values.max() + 0.22 * y_span)
    for bar, value in zip(bars, values):
        va = "bottom" if value >= 0 else "top"
        offset = 0.025 * y_span if value >= 0 else -0.025 * y_span
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + offset,
            f"{value:+.2f}",
            ha="center",
            va=va,
            fontsize=9,
            color="#111827",
        )

    fig.tight_layout()
    png = output_base.with_suffix(".png")
    pdf = output_base.with_suffix(".pdf")
    fig.savefig(png, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png), "pdf": str(pdf)}


def build_manifest(args: argparse.Namespace, font_info: dict, profit_data: dict[str, np.ndarray], metrics: dict, crop_changes: list[dict], outputs: dict) -> dict:
    return {
        "artifact": "q3_paper_figures",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_hashes_sha256": {
            "evaluation_json": sha256_file(args.evaluation),
            "plan_summary_json": sha256_file(args.plan_summary),
        },
        "inputs": {
            "evaluation_json": str(args.evaluation),
            "plan_summary_json": str(args.plan_summary),
        },
        "font": font_info,
        "figures": outputs,
        "unit_conversion": {
            "profit_wan_yuan": "profit_yuan / 10000",
            "area_mu": "raw q3_minus_q2_area_mu",
        },
        "profit_distribution_validation": {
            key: {
                "record_count": int(values.size),
                "mean_profit_wan_yuan": float(np.mean(values)),
                "min_profit_wan_yuan": float(np.min(values)),
                "max_profit_wan_yuan": float(np.max(values)),
            }
            for key, values in profit_data.items()
        },
        "profit_key_metrics_q3_minus_q2_wan_yuan": metrics,
        "main_crop_area_change_total_mu": crop_changes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final Q3 paper figures.")
    parser.add_argument("--evaluation", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--plan-summary", type=Path, default=DEFAULT_PLAN_SUMMARY)
    parser.add_argument("--figure-dir", type=Path, default=DEFAULT_FIGURE_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.evaluation = args.evaluation.resolve()
    args.plan_summary = args.plan_summary.resolve()
    args.figure_dir = args.figure_dir.resolve()

    if not args.evaluation.exists():
        raise FileNotFoundError(args.evaluation)
    if not args.plan_summary.exists():
        raise FileNotFoundError(args.plan_summary)
    args.figure_dir.mkdir(parents=True, exist_ok=True)

    font_info = setup_chinese_font()
    evaluation = read_json(args.evaluation)
    plan_summary = read_json(args.plan_summary)

    profit_data = extract_profit_data(evaluation)
    metrics = extract_profit_metrics(evaluation)
    crop_changes = extract_main_crop_area_changes(plan_summary)

    outputs = {
        "profit_distribution_400": plot_profit_distribution(
            profit_data,
            metrics,
            args.figure_dir / "q3_profit_distribution_400",
        ),
        "main_crop_area_change": plot_main_crop_area_change(
            crop_changes,
            args.figure_dir / "q3_group_area_change",
        ),
    }
    manifest = build_manifest(args, font_info, profit_data, metrics, crop_changes, outputs)
    manifest_path = args.figure_dir / "q3_figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Generated Q3 figures:")
    for figure_name, paths in outputs.items():
        print(f"- {figure_name}: {paths['png']} ; {paths['pdf']}")
    print(f"- manifest: {manifest_path}")


if __name__ == "__main__":
    main()
