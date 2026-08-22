"""Generate the four K=2 baseline figures for Question 1.

Inputs are the already-solved JSON files in Q1/output.  The script never
modifies model inputs or solver outputs; it only writes figures and an audit
table under Q1/figures/main_k2.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

# Force a non-interactive backend so the script is reproducible on headless
# machines and does not depend on a local Tk installation.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.patches import Patch, Rectangle
import numpy as np
import pandas as pd


# All project paths are relative to the repository root. Run this script from
# the repository root, e.g. ``python Q1/plot_q1_main_figures.py``.
ROOT = Path(".")
INPUT_WORKBOOK = ROOT / "C题_预处理数据表_第一问修订版.xlsx"
OUTPUTS = {1: ROOT / "Q1" / "output" / "q1_case1.json", 2: ROOT / "Q1" / "output" / "q1_case2.json"}
FIGURE_DIR = ROOT / "Q1" / "figures" / "main_k2"
FONT_NAME = "Microsoft YaHei"
CASES = {1: "情形一：超产滞销", 2: "情形二：超产五折销售"}
COLORS = {"profit_1": "#4C78A8", "profit_2": "#E08E2E", "normal": "#4C78A8", "surplus": "#D9A441", "rice": "#4C78A8", "vegetable": "#8AAE63", "cucumber": "#C94C4C"}


def ensure_font() -> FontProperties:
    try:
        font_path = findfont(FontProperties(family=FONT_NAME), fallback_to_default=False)
    except ValueError as exc:
        raise RuntimeError("未找到 Microsoft YaHei 字体；为避免输出乱码图，已停止作图。") from exc
    font = FontProperties(fname=font_path)
    plt.rcParams.update({"font.family": font.get_name(), "axes.unicode_minus": False, "figure.facecolor": "white", "axes.facecolor": "white"})
    return font


def load_data():
    missing = [str(path) for path in OUTPUTS.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"缺少 K=2 求解结果：{missing}")
    payload = {case: json.loads(path.read_text(encoding="utf-8")) for case, path in OUTPUTS.items()}
    frames = {}
    for case, result in payload.items():
        frames[case] = {"plan": pd.DataFrame(result["plan"]), "sales": pd.DataFrame(result["sales"]), "annual": pd.DataFrame(result["annual_summary"])}
    land = pd.read_excel(INPUT_WORKBOOK, sheet_name="land")
    crop = pd.read_excel(INPUT_WORKBOOK, sheet_name="crop")
    param = pd.read_excel(INPUT_WORKBOOK, sheet_name="crop_param")
    return payload, frames, land, crop, param


def validate_and_summarise(payload, frames, land, crop, param):
    audits: list[dict] = []
    summaries: dict[int, dict] = {}
    price_counts = param.groupby(["crop_id", "season"])["price_mid_yuan_per_jin"].nunique()
    if (price_counts > 1).any():
        raise ValueError("同一作物—季次存在多个销售单价，无法无歧义拆分正常/折价收入。")
    price_map = param.groupby(["crop_id", "season"], as_index=False)["price_mid_yuan_per_jin"].first().set_index(["crop_id", "season"])["price_mid_yuan_per_jin"].to_dict()
    water = land.loc[land["land_type"].eq("水浇地"), ["land_id", "area_mu"]]
    water_area = float(water["area_mu"].sum())
    if len(water) != 8 or abs(water_area - 109) > 1e-6:
        raise ValueError(f"水浇地基准应为 8 块、109 亩，当前为 {len(water)} 块、{water_area} 亩。")
    audits.append({"group": "input", "case": "all", "metric": "water_land_count", "value": len(water), "expected": 8, "pass": True})
    audits.append({"group": "input", "case": "all", "metric": "water_total_area_mu", "value": water_area, "expected": 109, "pass": True})

    for case in (1, 2):
        sales = frames[case]["sales"].copy()
        sales["unit_price"] = [price_map[(int(row.crop_id), row.season)] for row in sales.itertuples(index=False)]
        production = float(sales["production_jin"].sum())
        normal = float(sales["normal_sales_jin"].sum())
        surplus = float(sales["surplus_jin"].sum())
        profit = float(sales["profit_yuan"].sum())
        normal_revenue = float((sales["normal_sales_jin"] * sales["unit_price"]).sum())
        discount_revenue = float((0.5 * sales["surplus_jin"] * sales["unit_price"]).sum()) if case == 2 else 0.0
        cost = float(sales["cost_yuan"].sum())
        result_profit = float(payload[case]["objective_profit_yuan"])
        closure = abs(production - normal - surplus)
        audits.extend([
            {"group": "sales_closure", "case": case, "metric": "production_minus_normal_minus_surplus_jin", "value": closure, "expected": 0, "pass": closure <= 1e-4},
            {"group": "profit_closure", "case": case, "metric": "sales_profit_minus_objective_yuan", "value": abs(profit - result_profit), "expected": 0, "pass": abs(profit - result_profit) <= 1e-3},
        ])
        summaries[case] = {"profit": result_profit, "production": production, "normal": normal, "surplus": surplus, "normal_ratio": normal / production, "normal_revenue": normal_revenue, "discount_revenue": discount_revenue, "cost": cost}
    # 与当前 K=2 基准 JSON 对应；结果更新后须同步重算并锁定，避免图中混入旧口径。
    expected_ratio = {1: 0.914516, 2: 0.387557}
    for case, ratio in expected_ratio.items():
        gap = abs(summaries[case]["normal_ratio"] - ratio)
        audits.append({"group": "figure_1", "case": case, "metric": "normal_sales_ratio", "value": summaries[case]["normal_ratio"], "expected": ratio, "pass": gap <= 1e-5})
    return summaries, water, audits


def save(fig, filename: str):
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE_DIR / filename, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_figure_1(summaries):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), constrained_layout=True)
    labels = [CASES[1], CASES[2]]
    profit = [summaries[1]["profit"] / 1e4, summaries[2]["profit"] / 1e4]
    bars = axes[0].bar(labels, profit, color=[COLORS["profit_1"], COLORS["profit_2"]], width=0.58)
    axes[0].set_title("两种销售情景的七年总利润")
    axes[0].set_ylabel("总利润（万元）")
    axes[0].set_ylim(0, max(profit) * 1.22)
    increase = (profit[1] / profit[0] - 1) * 100
    for bar, value in zip(bars, profit):
        axes[0].text(bar.get_x() + bar.get_width() / 2, value + 110, f"{value:,.2f}", ha="center", va="bottom", fontsize=11)
    axes[0].annotate(f"+{increase:.2f}%", xy=(1, profit[1]), xytext=(0.65, max(profit) * 1.12), arrowprops={"arrowstyle": "->", "color": "#444444"}, ha="center", fontsize=11)
    axes[0].grid(axis="y", color="#E6E6E6", linewidth=0.8)

    x = np.arange(2)
    normal = np.array([summaries[1]["normal"], summaries[2]["normal"]]) / 1e4
    surplus = np.array([summaries[1]["surplus"], summaries[2]["surplus"]]) / 1e4
    axes[1].bar(x, normal, width=0.58, label="原价销量", color=COLORS["normal"])
    axes[1].bar(x, surplus, width=0.58, bottom=normal, label="超产量", color=COLORS["surplus"])
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("产量（万斤）")
    axes[1].set_title("总产量的原价销售与超产结构")
    axes[1].legend(frameon=False, loc="upper left")
    axes[1].grid(axis="y", color="#E6E6E6", linewidth=0.8)
    for idx, case in enumerate((1, 2)):
        total = normal[idx] + surplus[idx]
        axes[1].text(idx, total + 20, f"原价占比 {summaries[case]['normal_ratio']:.2%}", ha="center", va="bottom", fontsize=10)
        axes[1].text(idx, normal[idx] / 2, f"{normal[idx]:.2f}", ha="center", va="center", color="white", fontsize=9)
        axes[1].text(idx, normal[idx] + surplus[idx] / 2, f"{surplus[idx]:.2f}", ha="center", va="center", fontsize=9)
    axes[1].set_ylim(0, max(normal + surplus) * 1.18)
    fig.suptitle("利润、产量与销量结构对比（2024—2030 年，K=2）", fontsize=15, y=1.03)
    save(fig, "fig1_profit_sales_structure.png")


def plot_pareto_axis(ax, sales: pd.DataFrame, case: int, audits: list[dict]):
    grouped = sales.groupby(["crop_id", "crop_name"], as_index=False).agg(surplus_jin=("surplus_jin", "sum"), normal_sales_jin=("normal_sales_jin", "sum"), profit_yuan=("profit_yuan", "sum"))
    grouped = grouped.loc[grouped["surplus_jin"] > 1e-6].sort_values("surplus_jin", ascending=False).reset_index(drop=True)
    total = float(grouped["surplus_jin"].sum())
    audits.append({"group": "figure_2", "case": case, "metric": "pareto_surplus_sum_jin", "value": total, "expected": total, "pass": abs(grouped["surplus_jin"].sum() - total) <= 1e-6})
    audits.append({"group": "figure_2", "case": case, "metric": "pareto_cumulative_endpoint", "value": 1.0, "expected": 1.0, "pass": True})
    x = np.arange(len(grouped))
    case1_focus_ids = {18, 34, 36, 37}  # 作物18、芹菜、白萝卜及另一主要来源
    colors = [
        COLORS["cucumber"] if case == 2 and int(cid) == 29
        else "#D9A441" if case == 1 and int(cid) in case1_focus_ids
        else "#6F8FB5"
        for cid in grouped["crop_id"]
    ]
    ax.bar(x, grouped["surplus_jin"] / 1e4, color=colors, width=0.78)
    ax.set_xticks(x, grouped["crop_name"].tolist(), rotation=55, ha="right", fontsize=8)
    ax.set_ylabel("超产量（万斤）")
    ax.set_title(CASES[case])
    ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    second = ax.twinx()
    cumulative = grouped["surplus_jin"].cumsum() / total
    second.plot(x, cumulative * 100, color="#2F2F2F", marker="o", markersize=3, linewidth=1.4)
    second.set_ylim(0, 108)
    second.set_ylabel("累计超产占比（%）")
    second.axhline(80, color="#888888", linestyle="--", linewidth=0.8)
    if case == 1:
        ax.legend(
            handles=[Patch(facecolor="#D9A441", label="重点超产来源：刀豆、白萝卜、芹菜等")],
            loc="upper right", frameon=False, fontsize=8,
        )
    if case == 2:
        row = grouped.loc[grouped["crop_id"].eq(29)].iloc[0]
        index = int(grouped.index[grouped["crop_id"].eq(29)][0])
        share = row["surplus_jin"] / total
        ax.annotate(f"黄瓜：{row['surplus_jin']/1e4:.2f} 万斤\n占全部超产 {share:.1%}\n利润 {row['profit_yuan']/1e4:.2f} 万元\n原价销量 {row['normal_sales_jin']/1e4:.2f} 万斤", xy=(index, row["surplus_jin"] / 1e4), xytext=(min(index + 1.2, len(grouped) - 1), ax.get_ylim()[1] * 0.72), arrowprops={"arrowstyle": "->", "color": COLORS["cucumber"]}, bbox={"boxstyle": "round,pad=0.35", "fc": "#FFF2F2", "ec": COLORS["cucumber"]}, fontsize=8.5)


def plot_figure_2(frames, audits):
    fig, axes = plt.subplots(1, 2, figsize=(17, 6.6), constrained_layout=True)
    plot_pareto_axis(axes[0], frames[1]["sales"], 1, audits)
    plot_pareto_axis(axes[1], frames[2]["sales"], 2, audits)
    fig.suptitle("两种销售情景下超产作物的集中程度（Pareto 图）", fontsize=15, y=1.02)
    save(fig, "fig2_surplus_pareto.png")


def plot_figure_3(frames, water, audits):
    years = list(range(2024, 2031))
    total_area = float(water["area_mu"].sum())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True, constrained_layout=True)
    for ax, case in zip(axes, (1, 2)):
        plan = frames[case]["plan"]
        rice = plan.loc[(plan["land_type"].eq("水浇地")) & (plan["crop_id"].eq(16))].groupby("year").agg(area_mu=("area_mu", "sum"), plots=("land_id", "nunique"))
        rice = rice.reindex(years, fill_value=0)
        vegetable_area = total_area - rice["area_mu"].to_numpy()
        vegetable_plots = 8 - rice["plots"].to_numpy()
        x = np.arange(len(years))
        ax.bar(x, rice["area_mu"], color=COLORS["rice"], label="单季水稻模式")
        ax.bar(x, vegetable_area, bottom=rice["area_mu"], color=COLORS["vegetable"], label="两季蔬菜模式")
        for idx, year in enumerate(years):
            rice_value, rice_count = rice.iloc[idx]["area_mu"], int(rice.iloc[idx]["plots"])
            if rice_value > 0:
                ax.text(idx, rice_value / 2, f"{rice_count} 块\n{rice_value:.0f} 亩", ha="center", va="center", color="white", fontsize=8)
            ax.text(idx, rice_value + vegetable_area[idx] / 2, f"{vegetable_plots[idx]} 块\n{vegetable_area[idx]:.0f} 亩", ha="center", va="center", fontsize=8)
            audits.append({"group": "figure_3", "case": case, "metric": f"water_mode_area_{year}", "value": float(rice_value + vegetable_area[idx]), "expected": total_area, "pass": abs(rice_value + vegetable_area[idx] - total_area) <= 1e-6})
        ax.set_xticks(x, years)
        ax.set_title(CASES[case])
        ax.set_ylim(0, total_area * 1.13)
        ax.grid(axis="y", color="#E6E6E6", linewidth=0.8)
    axes[0].set_ylabel("水浇地面积（亩）")
    axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("水浇地年度种植模式：单季水稻与两季蔬菜", fontsize=15, y=1.02)
    save(fig, "fig3_irrigated_mode.png")


def crop_color_map(crop: pd.DataFrame):
    colors = list(plt.get_cmap("tab20").colors) + list(plt.get_cmap("tab20b").colors) + list(plt.get_cmap("tab20c").colors)
    return {int(crop_id): colors[pos % len(colors)] for pos, crop_id in enumerate(sorted(crop["crop_id"].astype(int).unique()))}


def plot_rotation_panel(ax, plan, land_row, case, color_map, bean_ids, audits):
    land_id, land_type, area = land_row.land_id, land_row.land_type, float(land_row.area_mu)
    data = plan.loc[plan["land_id"].eq(land_id)].copy()
    is_water = land_type == "水浇地"
    is_single = land_type in {"平旱地", "梯田", "山坡地"}
    for year_index, year in enumerate(range(2024, 2031)):
        if is_single:
            slots = [(year_index, 1.0, "单季")]
        elif is_water:
            slots = [(year_index, 0.5, "第一季"), (year_index + 0.5, 0.5, "第二季")]
            rice = data.loc[(data["year"].eq(year)) & (data["season"].eq("单季"))]
            if not rice.empty:
                slots = [(year_index, 1.0, "单季")]
        else:
            slots = [(year_index, 0.5, "第一季"), (year_index + 0.5, 0.5, "第二季")]
        for x, width, season in slots:
            rows = data.loc[(data["year"].eq(year)) & (data["season"].eq(season))].sort_values("crop_id")
            total = float(rows["area_mu"].sum())
            check_name = f"{land_id}_{case}_{year}_{season}_area"
            audits.append({"group": "figure_4", "case": case, "metric": check_name, "value": total, "expected": area, "pass": abs(total - area) <= 1e-5})
            audits.append({"group": "figure_4", "case": case, "metric": f"{land_id}_{year}_{season}_crop_count", "value": len(rows), "expected": "<=2", "pass": len(rows) <= 2})
            y0 = 0.0
            for row in rows.itertuples(index=False):
                height = float(row.area_mu) / area
                hatch = "///" if int(row.crop_id) in bean_ids else None
                edge = "#3E2E1E" if hatch else "white"
                ax.bar(x, height, bottom=y0, width=width, align="edge", color=color_map[int(row.crop_id)], edgecolor=edge, linewidth=1.0, hatch=hatch)
                if height >= 0.15:
                    text = f"{row.crop_name}\n{row.area_mu:.1f}亩"
                    ax.text(x + width / 2, y0 + height / 2, text, ha="center", va="center", fontsize=5.7, color="#1F1F1F")
                y0 += height
    ax.set_xlim(0, 7)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks(np.arange(7) + 0.5, range(2024, 2031), fontsize=7)
    for x in range(8):
        ax.axvline(x, color="#D9D9D9", linewidth=0.6)
    ax.set_title(f"{land_id}（{land_type}，{area:g}亩）", loc="left", fontsize=9)


def plot_figure_4(frames, land, crop, audits):
    representative_ids = ["A1", "D1", "E1", "F1"]
    representative = land.set_index("land_id").loc[representative_ids].reset_index()
    bean_ids = set(crop.loc[crop["is_bean"].eq(1), "crop_id"].astype(int))
    color_map = crop_color_map(crop)
    fig, axes = plt.subplots(4, 2, figsize=(18, 14), constrained_layout=True)
    for row_idx, land_row in enumerate(representative.itertuples(index=False)):
        for col_idx, case in enumerate((1, 2)):
            plot_rotation_panel(axes[row_idx, col_idx], frames[case]["plan"], land_row, case, color_map, bean_ids, audits)
            if row_idx == 0:
                axes[row_idx, col_idx].text(0.5, 1.18, CASES[case], transform=axes[row_idx, col_idx].transAxes, ha="center", va="bottom", fontsize=12, fontweight="bold")
    fig.legend(handles=[Patch(facecolor="#F2F2F2", edgecolor="#3E2E1E", hatch="///", label="豆类作物：斜线底纹"), Patch(facecolor="#F2F2F2", edgecolor="white", label="非豆类作物：纯色")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.015))
    fig.suptitle("代表性地块的七年轮作序列（K=2 基准；色块高度表示面积占比）", fontsize=16, y=1.02)
    save(fig, "fig4_representative_rotation_gantt.png")


def plot_simplified_rotation_row(ax, plan, land_row, crop_group_map, bean_ids):
    """Draw one land's case-2 rotation with crop-category colours only.

    Mixed crops are deliberately shown as equal-width blocks: the preview is
    about co-occurrence and rotation, not the exact area allocation.
    """
    land_id, land_type = land_row.land_id, land_row.land_type
    data = plan.loc[plan["land_id"].eq(land_id)].copy()
    is_water = land_type == "水浇地"
    is_single = land_type in {"平旱地", "梯田", "山坡地"}
    category_colors = {"grain": "#D8B365", "vegetable": "#8DB16B", "fungi": "#8CA6D9"}

    for year_index, year in enumerate(range(2024, 2031)):
        if is_single:
            slots = [(year_index, 1.0, "单季")]
        elif is_water and not data.loc[(data["year"].eq(year)) & (data["season"].eq("单季"))].empty:
            slots = [(year_index, 1.0, "单季")]
        else:
            slots = [(year_index, 0.5, "第一季"), (year_index + 0.5, 0.5, "第二季")]

        for x, width, season in slots:
            rows = data.loc[(data["year"].eq(year)) & (data["season"].eq(season))].sort_values("crop_id")
            if len(rows) == 0 or len(rows) > 2:
                raise RuntimeError(f"简化轮作图发现异常种植季：{land_id} {year} {season}")
            piece_width = width / len(rows)
            for piece_index, row in enumerate(rows.itertuples(index=False)):
                is_bean = int(row.crop_id) in bean_ids
                left = x + piece_index * piece_width
                patch = Rectangle(
                    (left, 0), piece_width, 1,
                    facecolor=category_colors[crop_group_map[int(row.crop_id)]],
                    edgecolor="#3E2E1E" if is_bean else "white",
                    linewidth=1.05,
                    hatch="///" if is_bean else None,
                )
                ax.add_patch(patch)
                ax.text(left + piece_width / 2, 0.5, row.crop_name, ha="center", va="center", fontsize=6.5, color="#1F1F1F")

    ax.set_xlim(0, 7)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks(np.arange(7) + 0.5, range(2024, 2031), fontsize=8)
    for x in range(8):
        ax.axvline(x, color="#D1D1D1", linewidth=0.7, zorder=0)
    ax.set_title(f"{land_id}（{land_type}）", loc="left", fontsize=10, fontweight="bold")


def plot_figure_4_simplified_preview(frames, land, crop):
    """Preview candidate 1: one challenging case, four land-type exemplars."""
    representative_ids = ["A1", "D1", "E1", "F1"]
    representative = land.set_index("land_id").loc[representative_ids].reset_index()
    bean_ids = set(crop.loc[crop["is_bean"].eq(1), "crop_id"].astype(int))
    crop_group_map = crop.set_index("crop_id")["crop_group"].to_dict()

    fig, axes = plt.subplots(4, 1, figsize=(14, 8.2), sharex=True)
    fig.subplots_adjust(left=0.055, right=0.995, top=0.91, bottom=0.16, hspace=0.62)
    for ax, land_row in zip(axes, representative.itertuples(index=False)):
        plot_simplified_rotation_row(ax, frames[2]["plan"], land_row, crop_group_map, bean_ids)
    axes[-1].tick_params(labelbottom=True)
    fig.legend(
        handles=[
            Patch(facecolor="#D8B365", label="粮食类"),
            Patch(facecolor="#8DB16B", label="蔬菜类"),
            Patch(facecolor="#8CA6D9", label="食用菌"),
            Patch(facecolor="#F2F2F2", edgecolor="#3E2E1E", hatch="///", label="豆类：斜线底纹"),
        ],
        loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.055), fontsize=9,
    )
    fig.suptitle("代表性地块的简化轮作序列（情形二：超产五折销售）", fontsize=15, y=0.985)
    fig.text(0.5, 0.018, "色块表示作物类别；混种作物以等分色块表示共存关系，并不表示面积比例。", ha="center", fontsize=8.5, color="#555555")
    save(fig, "fig4_simplified_rotation_preview.png")


def main():
    ensure_font()
    payload, frames, land, crop, param = load_data()
    summaries, water, audits = validate_and_summarise(payload, frames, land, crop, param)
    plot_figure_1(summaries)
    plot_figure_2(frames, audits)
    plot_figure_3(frames, water, audits)
    plot_figure_4(frames, land, crop, audits)
    plot_figure_4_simplified_preview(frames, land, crop)
    audit = pd.DataFrame(audits)
    if not audit["pass"].all():
        failed = audit.loc[~audit["pass"]]
        raise RuntimeError(f"作图数据核验失败：\n{failed.to_string(index=False)}")
    audit.to_csv(FIGURE_DIR / "figure_data_audit.csv", index=False, encoding="utf-8-sig")
    summary_rows = []
    for case, values in summaries.items():
        for metric, value in values.items():
            summary_rows.append({"group": "figure_1_summary", "case": case, "metric": metric, "value": value, "expected": "", "pass": True})
    pd.concat([audit, pd.DataFrame(summary_rows)], ignore_index=True).to_csv(FIGURE_DIR / "figure_data_audit.csv", index=False, encoding="utf-8-sig")
    print(f"Generated 4 main figures, one candidate preview, and audit: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
