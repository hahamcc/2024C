"""绘制第二问三幅论文图：年度利润、两轮优化流程、收益—风险权衡。

运行方式（在 CODE 目录执行）：
    python Q2/plot_q2_figures.py

数据来自同目录 output/q2_result.json；图片输出到 output/figures。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


HERE = Path(__file__).resolve().parent
RESULT_PATH = HERE / "output" / "q2_result.json"
STAGE2_LOG_PATH = HERE / "output" / "q2_stage2.log"
FIGURE_DIR = HERE / "output" / "figures"

# 色盲友好且适合论文打印的协调配色。
COLORS = {
    "optimistic": "#238A8D",  # 青绿
    "baseline": "#3B5BA9",    # 靛蓝
    "pessimistic": "#D65F4A", # 朱红
    "stage1": "#3B5BA9",
    "stage2": "#E58B36",
    "dark": "#263238",
    "grid": "#CBD2D9",
    "soft_green": "#DDEFE8",
    "soft_blue": "#DFE8F5",
    "soft_orange": "#F8E5CF",
    "soft_gray": "#EEF1F4",
}


def configure_chinese_font() -> None:
    """优先使用常见中文字体，不依赖固定字体文件路径。"""
    installed = {font.name for font in fm.fontManager.ttflist}
    candidates = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"]
    selected = next((name for name in candidates if name in installed), "DejaVu Sans")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [selected, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_result() -> dict:
    if not RESULT_PATH.exists():
        raise FileNotFoundError("缺少 q2_result.json，请先运行 solve_q2.py")
    result = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
    if not result.get("validation", {}).get("all_basic_checks_pass"):
        raise ValueError("结果尚未通过基础约束核验，停止绘图")
    return result


def save_figure(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=360, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(COLORS["dark"])
    ax.spines["bottom"].set_color(COLORS["dark"])
    ax.tick_params(axis="both", labelsize=15, colors=COLORS["dark"], width=1.2)
    ax.grid(axis="y", color=COLORS["grid"], linewidth=1.0, linestyle="--", alpha=0.75)
    ax.set_axisbelow(True)


def plot_annual_profit(result: dict) -> None:
    years = np.asarray(result["years"], dtype=int)
    names = {
        "optimistic": "乐观情景",
        "baseline": "基准情景",
        "pessimistic": "悲观情景",
    }
    linestyles = {"optimistic": "-", "baseline": "--", "pessimistic": "-."}
    markers = {"optimistic": "o", "baseline": "s", "pessimistic": "^"}
    # 每个数据标签的纵向偏移经过人工分层，避免基准与悲观标签相互遮挡。
    label_offsets = {
        "optimistic": [8, 8, 8, 8, 8, 8, 8],
        "baseline": [8, 8, -12, -12, -12, 8, -12],
        "pessimistic": [-11, -11, 8, 8, 8, -11, 8],
    }

    fig, ax = plt.subplots(figsize=(15.2, 8.3), constrained_layout=True)
    all_values = []
    for scenario in ("optimistic", "baseline", "pessimistic"):
        annual = result["scenario_outputs"][scenario]["annual_summary"]
        values = np.asarray([row["profit_yuan"] / 10_000 for row in annual])
        all_values.extend(values.tolist())
        ax.plot(
            years,
            values,
            label=names[scenario],
            color=COLORS[scenario],
            linestyle=linestyles[scenario],
            linewidth=3.2,
            marker=markers[scenario],
            markersize=9,
            markerfacecolor="white",
            markeredgewidth=2.3,
            zorder=3,
        )
        for year, value, offset in zip(years, values, label_offsets[scenario], strict=True):
            ax.annotate(
                f"{value:.1f}",
                (year, value),
                xytext=(0, offset),
                textcoords="offset points",
                ha="center",
                va="bottom" if offset > 0 else "top",
                fontsize=12.5,
                fontweight="bold",
                color=COLORS[scenario],
            )

    padding = (max(all_values) - min(all_values)) * 0.10
    ax.set_ylim(min(all_values) - padding, max(all_values) + padding)
    ax.set_xticks(years)
    ax.set_xlabel("年份", fontsize=18, labelpad=8, color=COLORS["dark"])
    ax.set_ylabel("年度利润（万元）", fontsize=18, labelpad=10, color=COLORS["dark"])
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.00),
        ncol=3,
        frameon=False,
        fontsize=16,
        handlelength=3.2,
        columnspacing=2.5,
    )
    style_axes(ax)
    save_figure(fig, "q2_annual_profit_scenarios")


def rounded_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str,
                facecolor: str, fontsize: float = 14, edgecolor: str | None = None,
                linewidth: float = 1.6) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=linewidth,
        edgecolor=edgecolor or COLORS["dark"],
        facecolor=facecolor,
        transform=ax.transAxes,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        transform=ax.transAxes,
        ha="center", va="center",
        fontsize=fontsize,
        color=COLORS["dark"],
        linespacing=1.34,
        zorder=3,
    )


def arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float],
          connectionstyle: str = "arc3") -> None:
    patch = FancyArrowPatch(
        start,
        end,
        transform=ax.transAxes,
        arrowstyle="-|>",
        mutation_scale=20,
        linewidth=2.0,
        color=COLORS["dark"],
        connectionstyle=connectionstyle,
        shrinkA=2,
        shrinkB=2,
        zorder=1,
    )
    ax.add_patch(patch)


def plot_optimization_flow() -> None:
    fig, ax = plt.subplots(figsize=(15.6, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    rounded_box(
        ax, 0.025, 0.58, 0.135, 0.23,
        "2023年基础数据\n\n地块、作物、亩产量\n成本、价格、销量",
        COLORS["soft_gray"], fontsize=16,
    )

    # 联合情景参数采用统一外框和三种柔和底色，强调它们是完整压力路径而非独立抽样。
    outer = FancyBboxPatch(
        (0.195, 0.49), 0.26, 0.41,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.8, edgecolor=COLORS["dark"], facecolor="white",
        transform=ax.transAxes, zorder=1,
    )
    ax.add_patch(outer)
    ax.text(0.325, 0.865, "构造三条联合情景路径", transform=ax.transAxes,
            ha="center", va="center", fontsize=18, fontweight="bold")
    scenario_rows = [
        (0.755, COLORS["soft_green"], "乐观：销量↑、亩产量+10%\n一般菌类价格年降1%"),
        (0.635, COLORS["soft_blue"], "基准：中等销量、亩产量不变\n一般菌类价格年降3%"),
        (0.515, COLORS["soft_orange"], "悲观：销量↓、亩产量−10%\n一般菌类价格年降5%"),
    ]
    for y, color, text in scenario_rows:
        ax.add_patch(Rectangle((0.207, y), 0.236, 0.095, transform=ax.transAxes,
                               facecolor=color, edgecolor="none", zorder=2))
        ax.text(0.325, y + 0.0475, text, transform=ax.transAxes,
                ha="center", va="center", fontsize=14.2, linespacing=1.18, zorder=3)

    rounded_box(
        ax, 0.495, 0.58, 0.145, 0.23,
        "共同种植决策\n\n面积  $x_{ijts}$\n选择  $y_{ijts}$\n水稻模式  $r_{it}$",
        "#ECE6F5", fontsize=16.5,
    )
    rounded_box(
        ax, 0.68, 0.58, 0.135, 0.23,
        "第一轮\n\n最大化三情景\n等权综合利润\n" + r"$\max\,\bar{Z}$",
        COLORS["soft_blue"], fontsize=17,
    )
    rounded_box(
        ax, 0.85, 0.58, 0.125, 0.23,
        "获得基准\n\n第一轮综合利润\n" + r"$\bar{Z}^{*}$",
        COLORS["soft_gray"], fontsize=17,
    )

    rounded_box(
        ax, 0.70, 0.16, 0.255, 0.25,
        "第二轮风险优化\n\n" + r"$\bar{Z}\geq95\%\,\bar{Z}^{*}$" + "\n" + r"$\max\,Z^{P}$" + "（悲观利润）",
        COLORS["soft_orange"], fontsize=18,
    )
    rounded_box(
        ax, 0.42, 0.16, 0.215, 0.25,
        "最终共同种植方案\n\n2024—2030年\n地块—作物—季次面积",
        COLORS["soft_green"], fontsize=17.5,
    )
    rounded_box(
        ax, 0.08, 0.13, 0.275, 0.31,
        "三情景分别评价\n\n年度利润与七年总利润\n正常销量与滞销量\n约束满足情况与风险表现",
        "#F3E5EA", fontsize=17,
    )

    arrow(ax, (0.16, 0.695), (0.195, 0.695))
    arrow(ax, (0.455, 0.695), (0.495, 0.695))
    arrow(ax, (0.64, 0.695), (0.68, 0.695))
    arrow(ax, (0.815, 0.695), (0.85, 0.695))
    arrow(ax, (0.912, 0.58), (0.83, 0.41), connectionstyle="arc3,rad=-0.16")
    arrow(ax, (0.70, 0.285), (0.635, 0.285))
    arrow(ax, (0.42, 0.285), (0.355, 0.285))

    ax.text(0.505, 0.075, "始终沿用第一问的适宜性、轮作、豆类窗口、最小面积和每地块每季作物数约束",
            transform=ax.transAxes, ha="center", va="center", fontsize=15.8,
            color=COLORS["dark"], fontweight="bold")
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.012, top=0.90)
    save_figure(fig, "q2_two_round_optimization_flow")


def stage1_pessimistic_profit_wan() -> float:
    """第二轮热启动即第一轮方案；从求解日志读取其悲观目标值。"""
    if not STAGE2_LOG_PATH.exists():
        raise FileNotFoundError("缺少 q2_stage2.log，无法读取第一轮悲观利润")
    text = STAGE2_LOG_PATH.read_text(encoding="utf-8", errors="ignore")
    match = re.search(r"Loaded user MIP start with objective\s+(-?[0-9.eE+\-]+)", text)
    if not match:
        raise ValueError("q2_stage2.log 中未找到第一轮悲观利润热启动值")
    return abs(float(match.group(1))) / 10_000


def plot_risk_return_tradeoff(result: dict) -> None:
    stage1_mean = result["stage1"]["mean_profit_yuan"] / 10_000
    stage1_pess = stage1_pessimistic_profit_wan()
    stage2_mean = result["stage2"]["mean_profit_yuan"] / 10_000
    stage2_pess = result["stage2"]["pessimistic_profit_yuan"] / 10_000
    floor = result["stage2"]["mean_profit_floor_yuan"] / 10_000

    mean_delta = stage2_mean - stage1_mean
    pess_delta = stage2_pess - stage1_pess
    mean_pct = mean_delta / stage1_mean * 100
    pess_pct = pess_delta / stage1_pess * 100

    # 用断轴保留 95% 基准线与可行区域，同时压缩 3750—3850 的无信息区间。
    fig = plt.figure(figsize=(10.2, 5.1), constrained_layout=True)
    grid_spec = fig.add_gridspec(1, 2, width_ratios=(0.78, 4.7), wspace=0.045)
    ax_floor = fig.add_subplot(grid_spec[0, 0])
    ax = fig.add_subplot(grid_spec[0, 1], sharey=ax_floor)

    xmin = min(stage1_mean, stage2_mean) - 18
    xmax = max(stage1_mean, stage2_mean) + 18
    ymin = min(stage1_pess, stage2_pess) - 14
    ymax = max(stage1_pess, stage2_pess) + 19

    # 绿色区域表示满足综合利润保留约束；左侧窄轴专门保留 95% 下限。
    ax_floor.axvspan(floor, floor + 8, color=COLORS["soft_green"], alpha=0.52, zorder=0)
    ax.axvspan(xmin, xmax, color=COLORS["soft_green"], alpha=0.52, zorder=0)
    ax_floor.axvline(floor, color=COLORS["pessimistic"], linestyle=":", linewidth=2.8, zorder=2)
    ax_floor.text(
        floor + 0.7, ymax - 2.0,
        f"95%下限\n{floor:.1f}",
        fontsize=10.6, color=COLORS["pessimistic"], ha="left", va="top", fontweight="bold",
    )
    ax.text(
        0.985, 0.965, "绿色区域：满足综合利润保留约束",
        transform=ax.transAxes, fontsize=10.5, color="#357A65",
        ha="right", va="top", fontweight="bold",
    )

    ax.annotate(
        "",
        xy=(stage2_mean, stage2_pess),
        xytext=(stage1_mean, stage1_pess),
        arrowprops=dict(arrowstyle="-|>", color=COLORS["dark"], linewidth=2.6,
                        shrinkA=12, shrinkB=12, mutation_scale=22),
        zorder=3,
    )
    ax.scatter(stage1_mean, stage1_pess, s=190, marker="o", color=COLORS["stage1"],
               edgecolor="white", linewidth=2.0, zorder=4)
    ax.scatter(stage2_mean, stage2_pess, s=220, marker="D", color=COLORS["stage2"],
               edgecolor="white", linewidth=2.0, zorder=4)

    # 两轮说明紧贴各自数据点，并沿路径外侧错开，避免压住斜线箭头。
    ax.annotate(
        f"第一轮：收益优先\n综合利润 {stage1_mean:.1f} 万元\n悲观利润 ≈{stage1_pess:.1f} 万元",
        xy=(stage1_mean, stage1_pess), xytext=(-14, -8), textcoords="offset points",
        ha="right", va="top", fontsize=11.4,
        color=COLORS["stage1"], fontweight="bold", linespacing=1.30,
        zorder=5,
    )
    ax.annotate(
        f"第二轮：风险优化\n综合利润 {stage2_mean:.1f} 万元\n悲观利润 {stage2_pess:.1f} 万元",
        xy=(stage2_mean, stage2_pess), xytext=(-14, 10), textcoords="offset points",
        ha="right", va="bottom", fontsize=11.4,
        color=COLORS["stage2"], fontweight="bold", linespacing=1.30,
        zorder=5,
    )
    ax.text(
        0.72, 0.67,
        f"综合利润 {mean_delta:.1f}万元（{mean_pct:.2f}%）\n"
        f"悲观利润 +{pess_delta:.1f}万元（+{pess_pct:.2f}%）",
        transform=ax.transAxes, fontsize=10.5, ha="center", va="center", color=COLORS["dark"],
        bbox=dict(boxstyle="round,pad=0.34", facecolor="white", edgecolor=COLORS["grid"], linewidth=1.1),
        zorder=5,
    )

    ax_floor.set_xlim(floor - 7, floor + 8)
    ax.set_xlim(xmin, xmax)
    ax_floor.set_ylim(ymin, ymax)
    ax.set_ylim(ymin, ymax)
    ax_floor.set_xticks([floor])
    ax_floor.set_xticklabels([f"{floor:.0f}"])
    ax_floor.set_ylabel("悲观情景利润（万元）", fontsize=14.0, labelpad=6)
    fig.supxlabel("三情景综合利润（万元）", fontsize=14.0)

    for current_ax in (ax_floor, ax):
        current_ax.grid(axis="both", color=COLORS["grid"], linewidth=1.0, linestyle="--", alpha=0.7)
        current_ax.tick_params(axis="both", labelsize=11.2)
        current_ax.spines["top"].set_visible(False)
        current_ax.spines["right"].set_visible(False)
        current_ax.spines["left"].set_color(COLORS["dark"])
        current_ax.spines["bottom"].set_color(COLORS["dark"])
        current_ax.spines["left"].set_linewidth(1.4)
        current_ax.spines["bottom"].set_linewidth(1.4)

    ax_floor.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", left=False, labelleft=False)

    # 断轴符号明确说明中间区间被压缩，而非数据连续。
    break_size = 0.014
    break_kw = dict(color=COLORS["dark"], clip_on=False, linewidth=1.5)
    ax_floor.plot((1 - break_size, 1 + break_size), (-break_size, +break_size),
                  transform=ax_floor.transAxes, **break_kw)
    ax_floor.plot((1 - break_size, 1 + break_size), (1 - break_size, 1 + break_size),
                  transform=ax_floor.transAxes, **break_kw)
    ax.plot((-break_size, +break_size), (-break_size, +break_size),
            transform=ax.transAxes, **break_kw)
    ax.plot((-break_size, +break_size), (1 - break_size, 1 + break_size),
            transform=ax.transAxes, **break_kw)

    fig.text(
        0.995, 0.012,
        "注：第一轮悲观利润由第二轮热启动日志读取，图中以近似值标示。",
        ha="right", va="bottom", fontsize=8.5, color="#5C6770",
    )
    save_figure(fig, "q2_risk_return_tradeoff")


def main() -> None:
    configure_chinese_font()
    result = load_result()
    plot_annual_profit(result)
    plot_optimization_flow()
    plot_risk_return_tradeoff(result)
    print(f"已生成三幅PNG：{FIGURE_DIR}")


if __name__ == "__main__":
    main()
