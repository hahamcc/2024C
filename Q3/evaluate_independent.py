"""在未参与优化的新相关情景下，固定评价 Q2 与 Q3 的既有种植方案。

本脚本不创建 MILP 变量、不调用任何求解器，也不修改输入方案。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


Q3_DIR = Path(__file__).resolve().parent
CODE_ROOT = Q3_DIR.parents[0]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from Q2.solve_q2 import EPS, INPUT, YEARS  # noqa: E402
from Q3.solve_q3 import (  # noqa: E402
    ScenarioParameterMapper,
    apply_relations,
    build_relation_sets,
    generate_base_shocks,
    summarize_profit_distribution,
    validate_scenarios,
)


DEFAULT_Q2_RESULT = CODE_ROOT / "Q2" / "output" / "q2_result.json"
DEFAULT_Q3_FINAL = Q3_DIR / "output" / "q3_m0_cvar_final.json"
DEFAULT_OUTPUT = Q3_DIR / "output" / "q3_independent_evaluation.json"
METRIC_KEYS = (
    "mean_profit_yuan",
    "worst_profit_yuan",
    "lower_tail_cvar_yuan",
    "profit_standard_deviation_yuan",
    "profit_quantile_5pct_yuan",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


class FixedPlanEvaluator:
    """直接按第三问参数口径计算给定种植方案的情景利润。"""

    def __init__(self, positions) -> None:
        land = pd.read_excel(INPUT, sheet_name="land")
        crop = pd.read_excel(INPUT, sheet_name="crop")
        param = pd.read_excel(INPUT, sheet_name="crop_param")
        allowed = pd.read_excel(INPUT, sheet_name="allowed")
        demand = pd.read_excel(INPUT, sheet_name="demand_baseline")

        self.land_info = land.set_index("land_id").to_dict("index")
        self.crop_info = crop.set_index("crop_id").to_dict("index")
        self.param_info = param.set_index(["crop_id", "land_type", "season"]).to_dict("index")
        self.demand_info = {
            (int(row.crop_id), row.season): float(row.model_demand_jin)
            for row in demand.itertuples(index=False)
        }
        self.allowed_by_land_type: dict[tuple[str, str], set[int]] = defaultdict(set)
        for row in allowed.itertuples(index=False):
            self.allowed_by_land_type[(row.land_type, row.season)].add(int(row.crop_id))
        self.mapper = ScenarioParameterMapper(positions, self.demand_info, self.param_info, self.crop_info)
        self.scenarios = positions.base.scenario_names

    def validate_plan(self, name: str, plan: list[dict]) -> dict:
        errors: list[str] = []
        required = {"year", "season", "land_id", "land_type", "crop_id", "area_mu"}
        seen: set[tuple[str, int, str, int]] = set()
        for row_number, row in enumerate(plan, start=1):
            missing = required - set(row)
            if missing:
                errors.append(f"第 {row_number} 行缺少字段 {sorted(missing)}")
                continue
            try:
                year = int(row["year"])
                crop_id = int(row["crop_id"])
                area = float(row["area_mu"])
                land_id = str(row["land_id"])
                land_type = str(row["land_type"])
                season = str(row["season"])
            except (TypeError, ValueError):
                errors.append(f"第 {row_number} 行存在无法转换的关键字段")
                continue
            if year not in YEARS:
                errors.append(f"第 {row_number} 行年份 {year} 不在决策期")
            if land_id not in self.land_info:
                errors.append(f"第 {row_number} 行地块 {land_id} 不存在")
                continue
            if self.land_info[land_id]["land_type"] != land_type:
                errors.append(f"第 {row_number} 行地块类型与基础数据不一致")
            if crop_id not in self.crop_info:
                errors.append(f"第 {row_number} 行作物 {crop_id} 不存在")
            if crop_id not in self.allowed_by_land_type[(land_type, season)]:
                errors.append(f"第 {row_number} 行作物不适宜该地类和季次")
            if (crop_id, land_type, season) not in self.param_info:
                errors.append(f"第 {row_number} 行没有对应作物参数")
            if area < -EPS:
                errors.append(f"第 {row_number} 行面积为负")
            key = (land_id, crop_id, season, year)
            if key in seen:
                errors.append(f"第 {row_number} 行与前序种植记录重复")
            seen.add(key)
        return {
            "plan_name": name,
            "row_count": len(plan),
            "unique_combination_count": len(seen),
            "all_pass": not errors,
            "error_count": len(errors),
            "examples": errors[:20],
        }

    def evaluate(self, name: str, plan: list[dict], tail_fraction: float) -> dict:
        plan_validation = self.validate_plan(name, plan)
        if not plan_validation["all_pass"]:
            raise ValueError(f"方案 {name} 的输入校验未通过：{plan_validation['examples']}")

        scenario_outputs: dict[str, dict] = {}
        max_demand_excess = 0.0
        max_sales_closure_error = 0.0
        max_sales_optimality_error = 0.0
        max_profit_error = 0.0
        for scenario in self.scenarios:
            bucket = defaultdict(lambda: {"production": 0.0, "cost": 0.0})
            for row in plan:
                area = max(0.0, float(row["area_mu"]))
                if area <= EPS:
                    continue
                year = int(row["year"])
                crop_id = int(row["crop_id"])
                season = str(row["season"])
                land_type = str(row["land_type"])
                values = bucket[(year, crop_id, season)]
                values["production"] += self.mapper.yield_value(crop_id, land_type, season, year, scenario) * area
                values["cost"] += self.mapper.cost_value(crop_id, land_type, season, year, scenario) * area

            production = normal_sales_total = surplus = revenue = cost = profit = 0.0
            for (year, crop_id, season), values in bucket.items():
                demand = self.mapper.demand_value(crop_id, season, year, scenario)
                normal_sales = min(values["production"], demand)
                item_surplus = max(0.0, values["production"] - normal_sales)
                item_revenue = self.mapper.price_value_for_sales(crop_id, season, year, scenario) * normal_sales
                item_profit = item_revenue - values["cost"]
                production += values["production"]
                normal_sales_total += normal_sales
                surplus += item_surplus
                revenue += item_revenue
                cost += values["cost"]
                profit += item_profit
                max_demand_excess = max(max_demand_excess, normal_sales - demand)
                max_sales_closure_error = max(
                    max_sales_closure_error, abs(values["production"] - normal_sales - item_surplus)
                )
                max_sales_optimality_error = max(
                    max_sales_optimality_error, abs(normal_sales - min(values["production"], demand))
                )
            max_profit_error = max(max_profit_error, abs(profit - (revenue - cost)))
            scenario_outputs[scenario] = {
                "totals": {
                    "production_jin": round(production, 4),
                    "normal_sales_jin": round(normal_sales_total, 4),
                    "surplus_jin": round(surplus, 4),
                    "revenue_yuan": round(revenue, 4),
                    "cost_yuan": round(cost, 4),
                    "profit_yuan": round(profit, 4),
                    "surplus_rate": 0.0 if production <= EPS else round(surplus / production, 8),
                }
            }
        distribution = summarize_profit_distribution(scenario_outputs, tail_fraction)
        output_rows = [
            {"scenario": scenario, **output["totals"]}
            for scenario, output in scenario_outputs.items()
        ]
        numeric_validation = {
            "max_demand_excess_jin": round(max(0.0, max_demand_excess), 10),
            "max_sales_closure_error_jin": round(max_sales_closure_error, 10),
            "max_sales_optimality_error_jin": round(max_sales_optimality_error, 10),
            "max_profit_reconciliation_error_yuan": round(max_profit_error, 10),
        }
        numeric_validation["all_pass"] = bool(
            numeric_validation["max_demand_excess_jin"] <= 1e-3
            and numeric_validation["max_sales_closure_error_jin"] <= 1e-3
            and numeric_validation["max_sales_optimality_error_jin"] <= 1e-3
            and numeric_validation["max_profit_reconciliation_error_yuan"] <= 1e-3
        )
        return {
            "plan_validation": plan_validation,
            "numeric_validation": numeric_validation,
            "profit_distribution": distribution,
            "scenario_results": output_rows,
        }


def compare_performance(reference_name: str, reference: dict, candidate_name: str, candidate: dict) -> dict:
    reference_metrics = reference["profit_distribution"]
    candidate_metrics = candidate["profit_distribution"]
    reference_by_scenario = {row["scenario"]: row["profit_yuan"] for row in reference["scenario_results"]}
    candidate_by_scenario = {row["scenario"]: row["profit_yuan"] for row in candidate["scenario_results"]}
    deltas = np.asarray(
        [candidate_by_scenario[name] - reference_by_scenario[name] for name in sorted(reference_by_scenario)],
        dtype=float,
    )
    return {
        "candidate_minus_reference": f"{candidate_name} - {reference_name}",
        "metric_differences_yuan": {
            key: round(float(candidate_metrics[key]) - float(reference_metrics[key]), 4)
            for key in METRIC_KEYS
        },
        "paired_profit_difference": {
            "mean_yuan": round(float(deltas.mean()), 4),
            "minimum_yuan": round(float(deltas.min()), 4),
            "maximum_yuan": round(float(deltas.max()), 4),
            "candidate_higher_count": int(np.sum(deltas > 1e-4)),
            "reference_higher_count": int(np.sum(deltas < -1e-4)),
            "tie_count": int(np.sum(np.abs(deltas) <= 1e-4)),
        },
    }


def check_training_reproduction(q3_result: dict, tail_fraction: float) -> dict:
    training_seed = int(q3_result["seed"])
    training_scenario_count = int(q3_result["training_scenario_count"])
    crop_ids = tuple(range(1, 42))
    positions = apply_relations(
        generate_base_shocks(training_seed, training_scenario_count, crop_ids),
        build_relation_sets(crop_ids),
    )
    evaluator = FixedPlanEvaluator(positions)
    stage1 = evaluator.evaluate("q3_stage1_mean", q3_result["stage1_evaluation"]["plan"], tail_fraction)
    stage2 = evaluator.evaluate("q3_stage2_cvar", q3_result["plan"], tail_fraction)
    checks = {}
    for name, observed, expected in (
        ("stage1", stage1, q3_result["stage1_evaluation"]["profit_distribution"]),
        ("stage2", stage2, q3_result["stage2"]),
    ):
        metric_error = max(abs(float(observed["profit_distribution"][key]) - float(expected[key])) for key in METRIC_KEYS)
        expected_outputs = (
            q3_result["stage1_evaluation"]["scenario_outputs"] if name == "stage1" else q3_result["scenario_outputs"]
        )
        observed_outputs = {row["scenario"]: row["profit_yuan"] for row in observed["scenario_results"]}
        scenario_error = max(
            abs(observed_outputs[scenario] - float(output["totals"]["profit_yuan"]))
            for scenario, output in expected_outputs.items()
        )
        checks[name] = {
            "max_distribution_metric_error_yuan": round(metric_error, 8),
            "max_scenario_profit_error_yuan": round(scenario_error, 8),
            # 正式求解 JSON 按作物销售行先四舍五入再汇总；此处按全精度汇总后再输出。
            # 因而允许不超过 0.10 元的展示层累计舍入误差。
            "pass": bool(metric_error <= 0.10 and scenario_error <= 0.10),
        }
    return {
        "seed": training_seed,
        "scenario_count": training_scenario_count,
        "scenario_prefix": "s",
        "checks": checks,
        "all_pass": all(item["pass"] for item in checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="以新相关情景固定评价 Q2 与 Q3 方案（不重新优化）")
    parser.add_argument("--scenario-count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--tail-fraction", type=float, default=0.10)
    parser.add_argument("--q2-result", type=Path, default=DEFAULT_Q2_RESULT)
    parser.add_argument("--q3-final", type=Path, default=DEFAULT_Q3_FINAL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-training-reproduction", action="store_true")
    args = parser.parse_args()
    if args.scenario_count <= 0:
        parser.error("--scenario-count 必须为正")
    if not 0 < args.tail_fraction <= 1:
        parser.error("--tail-fraction 必须位于 (0, 1] 内")
    q2_path, q3_path = args.q2_result.resolve(), args.q3_final.resolve()
    q2_result, q3_result = read_json(q2_path), read_json(q3_path)
    if q3_result.get("model") != "correlated_scenario_two_round_cvar_milp_m0":
        raise ValueError("Q3 输入不是 M0 相关情景两轮 CVaR 结果")
    if int(q3_result.get("training_scenario_count", 0)) <= 0:
        raise ValueError("Q3 输入缺少有效训练情景数")
    if args.seed == int(q3_result["seed"]):
        parser.error("独立评价种子不得与该 Q3 方案的训练种子相同")
    if q3_result.get("risk_measure", {}).get("tail_fraction") != args.tail_fraction:
        raise ValueError("独立评价的 CVaR 尾部比例必须与正式 M0 结果一致")

    reproduction = None
    if not args.skip_training_reproduction:
        reproduction = check_training_reproduction(q3_result, args.tail_fraction)
        if not reproduction["all_pass"]:
            raise RuntimeError(f"训练情景复现失败：{reproduction}")

    crop_ids = tuple(range(1, 42))
    relations = build_relation_sets(crop_ids)
    positions = apply_relations(
        generate_base_shocks(args.seed, args.scenario_count, crop_ids, scenario_prefix="e"),
        relations,
    )
    scenario_validation = validate_scenarios(positions)
    evaluator = FixedPlanEvaluator(positions)
    performances = {
        "q2_final": evaluator.evaluate("q2_final", q2_result["plan"], args.tail_fraction),
        "q3_stage1_mean": evaluator.evaluate("q3_stage1_mean", q3_result["stage1_evaluation"]["plan"], args.tail_fraction),
        "q3_stage2_cvar": evaluator.evaluate("q3_stage2_cvar", q3_result["plan"], args.tail_fraction),
    }
    output = {
        "artifact": "q3_independent_fixed_plan_evaluation",
        "evaluator_version": "1.0",
        "evaluation_mode": "fixed_plan_no_milp_no_solver_no_reoptimization",
        "inputs": {
            "q2_result": {"path": str(q2_path), "sha256": sha256_file(q2_path)},
            "q3_final": {"path": str(q3_path), "sha256": sha256_file(q3_path)},
            "q3_solver_code": {"path": str(Q3_DIR / "solve_q3.py"), "sha256": sha256_file(Q3_DIR / "solve_q3.py")},
        },
        "evaluation_scenarios": {
            "seed": args.seed,
            "scenario_count": args.scenario_count,
            "scenario_prefix": "e",
            "tail_fraction": args.tail_fraction,
            "tail_count": max(1, int(np.ceil(args.tail_fraction * args.scenario_count))),
            "is_distinct_from_training_seed": True,
            "relation_weights": {"alpha": positions.alpha, "theta": positions.theta, "kappa": positions.kappa},
            "substitute_sets": {str(key): list(value) for key, value in relations.substitutes.items() if value},
            "complement_sets": {str(key): list(value) for key, value in relations.complements.items() if value},
            "boundaries": {
                "base_positions": "U(-1, 1)",
                "other_crop_demand_change": "[-5%, +5%]",
                "wheat_corn_demand_growth": "[+5%, +10%] annual compounded",
                "yield_change": "[-10%, +10%]",
                "cost_growth": "[+4%, +6%] annual compounded",
                "grain_price_change": "[-1%, +1%] annual compounded",
                "vegetable_price_growth": "[+4%, +6%] annual compounded",
                "ordinary_fungi_price_change": "[-5%, -1%] annual compounded",
                "morel_price_change": "-5% annual fixed",
            },
            "generation_validation": scenario_validation,
        },
        "training_reproduction": reproduction,
        "performances": performances,
        "comparisons": {
            "q3_cvar_minus_q2_final": compare_performance("q2_final", performances["q2_final"], "q3_stage2_cvar", performances["q3_stage2_cvar"]),
            "q3_cvar_minus_q3_stage1": compare_performance("q3_stage1_mean", performances["q3_stage1_mean"], "q3_stage2_cvar", performances["q3_stage2_cvar"]),
        },
        "interpretation_boundary": "该评价使用未参与优化的新模拟情景，用于比较模型内独立情景下的稳健性；不等同于真实历史样本外验证。",
    }
    all_checks = all(
        performance["plan_validation"]["all_pass"] and performance["numeric_validation"]["all_pass"]
        for performance in performances.values()
    )
    output["validation"] = {"all_fixed_plan_checks_pass": all_checks}
    output_path = args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"独立评价完成：{output_path}")
    print(f"固定方案校验：{all_checks}")
    print(f"Q3 CVaR 平均利润：{performances['q3_stage2_cvar']['profit_distribution']['mean_profit_yuan']:,.2f} 元")
    print(f"Q3 CVaR 最低 {args.tail_fraction:.0%} 平均利润：{performances['q3_stage2_cvar']['profit_distribution']['lower_tail_cvar_yuan']:,.2f} 元")


if __name__ == "__main__":
    main()
