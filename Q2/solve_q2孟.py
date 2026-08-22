"""第二问：三联合压力情景下的两轮多时期混合整数线性规划。

运行示例（从 CODE 目录或任意目录均可）：
    python Q2/solve_q2.py --solver gurobi

第一轮最大化乐观、基准、悲观三情景的等权综合利润；
第二轮保留至少 95% 的第一轮综合利润，并最大化悲观情景利润。
最终 JSON 由 q2_workbook.mjs 写入官方 result2.xlsx 模板。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from Q1.solve_q1 import ModelBuilder, SolverResult  # noqa: E402


INPUT = CODE_ROOT / "C题_预处理数据表_第一问修订版.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
Q1_WARM_START = CODE_ROOT / "Q1" / "output" / "q1_case1.json"
YEARS = list(range(2024, 2031))
SCENARIOS = ("optimistic", "baseline", "pessimistic")
SCENARIO_WEIGHT = 1.0 / len(SCENARIOS)
EPS = 1e-6

# 三条完整的联合压力路径；成本和蔬菜价格的 5% 年增长在参数函数中固定处理。
SCENARIO_PARAMETERS = {
    "optimistic": {
        "wheat_corn_growth": 0.10,
        "other_demand_change": 0.05,
        "yield_change": 0.10,
        "fungi_price_decline": 0.01,
    },
    "baseline": {
        "wheat_corn_growth": 0.075,
        "other_demand_change": 0.00,
        "yield_change": 0.00,
        "fungi_price_decline": 0.03,
    },
    "pessimistic": {
        "wheat_corn_growth": 0.05,
        "other_demand_change": -0.05,
        "yield_change": -0.10,
        "fungi_price_decline": 0.05,
    },
}


def read_sheet(name: str) -> pd.DataFrame:
    return pd.read_excel(INPUT, sheet_name=name)


class Q2Model:
    """复用第一问数据与农业约束，增加三套情景销售变量。"""

    def __init__(self) -> None:
        self.model = ModelBuilder()
        self.land = read_sheet("land")
        self.crop = read_sheet("crop")
        self.param = read_sheet("crop_param")
        self.allowed = read_sheet("allowed")
        self.initial = read_sheet("initial_state")
        self.last_crops = read_sheet("last_season_crops")
        self.demand = read_sheet("demand_baseline")
        self.settings = read_sheet("management_settings")

        self.land_info = self.land.set_index("land_id").to_dict("index")
        self.crop_info = self.crop.set_index("crop_id").to_dict("index")
        self.param_info = self.param.set_index(["crop_id", "land_type", "season"]).to_dict("index")
        self.allowed_by_land_type: dict[tuple[str, str], list[int]] = defaultdict(list)
        for row in self.allowed.itertuples(index=False):
            self.allowed_by_land_type[(row.land_type, row.season)].append(int(row.crop_id))
        self.max_crops = {
            (row.land_type, row.season): int(row.max_crops_per_plot_season)
            for row in self.allowed.drop_duplicates(["land_type", "season"]).itertuples(index=False)
        }
        self.demand_info = {
            (int(row.crop_id), row.season): float(row.model_demand_jin)
            for row in self.demand.itertuples(index=False)
        }
        self.bean_ids = {
            int(row.crop_id)
            for row in self.crop.itertuples(index=False)
            if int(row.is_bean) == 1
        }
        self.last_crop_ids: dict[str, set[int]] = defaultdict(set)
        for row in self.last_crops.itertuples(index=False):
            self.last_crop_ids[row.land_id].add(int(row.crop_id))
        self.bean_2023 = {
            row.land_id: float(row.bean_coverage_proxy_2023_mu)
            for row in self.initial.itertuples(index=False)
        }
        settings = self.settings.set_index("setting_id")["setting_value"].to_dict()
        self.min_abs = float(settings["min_fragment_abs_mu"])
        self.min_ratio = float(settings["min_fragment_ratio"])

        self.x: dict[tuple[str, int, str, int], int] = {}
        self.y: dict[tuple[str, int, str, int], int] = {}
        # 同一作物同一季次在各地块的售价一致，因此销售量按“情景—作物—季次—年份”汇总。
        # 这与逐地块设置销售量变量完全等价，但能删去约 2.8 万个冗余连续变量。
        self.u: dict[tuple[str, int, str, int], int] = {}
        self.rice_mode: dict[tuple[str, int], int] = {}
        self.combinations: list[tuple[str, int, str, int]] = []
        self.scenario_profit: dict[str, np.ndarray] = {}
        self.mean_profit = np.array([], dtype=float)
        self._build()

    def demand_value(self, crop_id: int, season: str, year: int, scenario: str) -> float:
        base = self.demand_info[(crop_id, season)]
        values = SCENARIO_PARAMETERS[scenario]
        if crop_id in {6, 7}:  # 小麦、玉米逐年复合增长
            return base * (1.0 + values["wheat_corn_growth"]) ** (year - 2023)
        # 其他作物每年均直接相对 2023 年季次容量变化，不连乘。
        return base * (1.0 + values["other_demand_change"])

    def yield_value(
        self,
        crop_id: int,
        land_type: str,
        season: str,
        scenario: str,
    ) -> float:
        base = float(self.param_info[(crop_id, land_type, season)]["yield_jin_per_mu"])
        return base * (1.0 + SCENARIO_PARAMETERS[scenario]["yield_change"])

    def cost_value(self, crop_id: int, land_type: str, season: str, year: int) -> float:
        base = float(self.param_info[(crop_id, land_type, season)]["cost_yuan_per_mu"])
        return base * 1.05 ** (year - 2023)

    def price_value(
        self,
        crop_id: int,
        land_type: str,
        season: str,
        year: int,
        scenario: str,
    ) -> float:
        base = float(self.param_info[(crop_id, land_type, season)]["price_mid_yuan_per_jin"])
        group = self.crop_info[crop_id]["crop_group"]
        k = year - 2023
        if group == "grain":
            return base
        if group == "vegetable":
            return base * 1.05**k
        if crop_id == 41:  # 羊肚菌每年固定下降 5%
            return base * 0.95**k
        decline = SCENARIO_PARAMETERS[scenario]["fungi_price_decline"]
        return base * (1.0 - decline) ** k

    def _build(self) -> None:
        self._create_variables()
        self._create_profit_vectors()
        self._add_linking_and_sales_constraints()
        self._add_land_use_constraints()
        self._add_rotation_constraints()
        self._add_bean_constraints()
        self._add_demand_constraints()
        # ModelBuilder 统一按最小化求解，故目标取综合利润的相反数。
        self.model.objective = (-self.mean_profit).tolist()

    def _create_variables(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            land_type = land_row.land_type
            area = float(land_row.area_mu)
            for season in ("单季", "第一季", "第二季"):
                for crop_id in self.allowed_by_land_type.get((land_type, season), []):
                    for year in YEARS:
                        item = (land_id, crop_id, season, year)
                        self.x[item] = self.model.add_variable(
                            f"x[{land_id},{crop_id},{season},{year}]", 0, area
                        )
                        self.y[item] = self.model.add_variable(
                            f"y[{land_id},{crop_id},{season},{year}]", 0, 1, integer=True
                        )
                        self.combinations.append(item)
            if land_type == "水浇地":
                for year in YEARS:
                    self.rice_mode[(land_id, year)] = self.model.add_variable(
                        f"rice_mode[{land_id},{year}]", 0, 1, integer=True
                    )
        for scenario in SCENARIOS:
            for year in YEARS:
                for crop_id, season in self.demand_info:
                    demand = self.demand_value(crop_id, season, year, scenario)
                    self.u[(scenario, crop_id, season, year)] = self.model.add_variable(
                        f"u[{scenario},{crop_id},{season},{year}]", 0, demand
                    )

    def _create_profit_vectors(self) -> None:
        size = len(self.model.names)
        self.scenario_profit = {
            scenario: np.zeros(size, dtype=float)
            for scenario in SCENARIOS
        }
        for land_id, crop_id, season, year in self.combinations:
            land_type = self.land_info[land_id]["land_type"]
            x_index = self.x[(land_id, crop_id, season, year)]
            cost = self.cost_value(crop_id, land_type, season, year)
            for scenario in SCENARIOS:
                self.scenario_profit[scenario][x_index] -= cost
        for (scenario, crop_id, season, year), u_index in self.u.items():
            land_type = next(
                item_land_type
                for item_crop, item_land_type, item_season in self.param_info
                if item_crop == crop_id and item_season == season
            )
            price = self.price_value(crop_id, land_type, season, year, scenario)
            self.scenario_profit[scenario][u_index] += price
        self.mean_profit = sum(self.scenario_profit.values()) * SCENARIO_WEIGHT

    def _add_linking_and_sales_constraints(self) -> None:
        for land_id, crop_id, season, year in self.combinations:
            area = float(self.land_info[land_id]["area_mu"])
            minimum = max(self.min_abs, self.min_ratio * area)
            x_index = self.x[(land_id, crop_id, season, year)]
            y_index = self.y[(land_id, crop_id, season, year)]
            self.model.add_constraint(
                {x_index: 1, y_index: -area}, upper=0, name="area_upper_link"
            )
            self.model.add_constraint(
                {x_index: -1, y_index: minimum}, upper=0, name="area_lower_link"
            )
        for (scenario, crop_id, season, year), u_index in self.u.items():
            coefficients = {u_index: 1.0}
            for land_id, item_crop, item_season, item_year in self.combinations:
                if item_crop == crop_id and item_season == season and item_year == year:
                    land_type = self.land_info[land_id]["land_type"]
                    x_index = self.x[(land_id, item_crop, item_season, item_year)]
                    coefficients[x_index] = -self.yield_value(
                        crop_id, land_type, season, scenario
                    )
            self.model.add_constraint(
                coefficients,
                upper=0,
                name=f"normal_sales_le_total_output_{scenario}",
            )

    def _variables_in_group(self, land_id: str, season: str, year: int, variable_map):
        land_type = self.land_info[land_id]["land_type"]
        return [
            variable_map[(land_id, crop_id, season, year)]
            for crop_id in self.allowed_by_land_type.get((land_type, season), [])
        ]

    def _add_fixed_group(self, land_id: str, season: str, year: int, area: float) -> None:
        x_group = self._variables_in_group(land_id, season, year, self.x)
        y_group = self._variables_in_group(land_id, season, year, self.y)
        self.model.add_constraint(
            {index: 1 for index in x_group}, lower=area, upper=area, name="must_fill"
        )
        maximum = self.max_crops[(self.land_info[land_id]["land_type"], season)]
        self.model.add_constraint({index: 1 for index in y_group}, upper=maximum, name="max_crops")

    def _add_land_use_constraints(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id, land_type = land_row.land_id, land_row.land_type
            area = float(land_row.area_mu)
            for year in YEARS:
                if land_type in {"平旱地", "梯田", "山坡地"}:
                    self._add_fixed_group(land_id, "单季", year, area)
                elif land_type in {"普通大棚", "智慧大棚"}:
                    self._add_fixed_group(land_id, "第一季", year, area)
                    self._add_fixed_group(land_id, "第二季", year, area)
                elif land_type == "水浇地":
                    r_index = self.rice_mode[(land_id, year)]
                    rice_x = self._variables_in_group(land_id, "单季", year, self.x)
                    first_x = self._variables_in_group(land_id, "第一季", year, self.x)
                    second_x = self._variables_in_group(land_id, "第二季", year, self.x)
                    rice_coefficients = {index: 1 for index in rice_x}
                    first_coefficients = {index: 1 for index in first_x}
                    second_coefficients = {index: 1 for index in second_x}
                    rice_coefficients[r_index] = -area
                    first_coefficients[r_index] = area
                    second_coefficients[r_index] = area
                    self.model.add_constraint(
                        rice_coefficients, lower=0, upper=0, name="water_rice_mode"
                    )
                    self.model.add_constraint(
                        first_coefficients, lower=area, upper=area, name="water_first_mode"
                    )
                    self.model.add_constraint(
                        second_coefficients, lower=area, upper=area, name="water_second_mode"
                    )
                    for item_season in ("单季", "第一季", "第二季"):
                        y_group = self._variables_in_group(land_id, item_season, year, self.y)
                        self.model.add_constraint(
                            {index: 1 for index in y_group},
                            upper=self.max_crops[(land_type, item_season)],
                            name="water_max_crops",
                        )

    def _add_rotation_constraints(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id, land_type = land_row.land_id, land_row.land_type
            if land_type in {"平旱地", "梯田", "山坡地"}:
                for crop_id in self.allowed_by_land_type[(land_type, "单季")]:
                    if crop_id in self.last_crop_ids[land_id]:
                        self.model.upper[self.y[(land_id, crop_id, "单季", 2024)]] = 0
                    for year in YEARS[:-1]:
                        self.model.add_constraint(
                            {
                                self.y[(land_id, crop_id, "单季", year)]: 1,
                                self.y[(land_id, crop_id, "单季", year + 1)]: 1,
                            },
                            upper=1,
                            name="strict_rotation_single",
                        )
            elif land_type == "智慧大棚":
                for crop_id in self.allowed_by_land_type[(land_type, "第一季")]:
                    if crop_id in self.last_crop_ids[land_id]:
                        self.model.upper[self.y[(land_id, crop_id, "第一季", 2024)]] = 0
                    for year in YEARS:
                        self.model.add_constraint(
                            {
                                self.y[(land_id, crop_id, "第一季", year)]: 1,
                                self.y[(land_id, crop_id, "第二季", year)]: 1,
                            },
                            upper=1,
                            name="strict_rotation_smart_within_year",
                        )
                    for year in YEARS[:-1]:
                        self.model.add_constraint(
                            {
                                self.y[(land_id, crop_id, "第二季", year)]: 1,
                                self.y[(land_id, crop_id, "第一季", year + 1)]: 1,
                            },
                            upper=1,
                            name="strict_rotation_smart_cross_year",
                        )
            elif land_type == "水浇地":
                if 16 in self.last_crop_ids[land_id]:
                    self.model.upper[self.rice_mode[(land_id, 2024)]] = 0
                for year in YEARS[:-1]:
                    self.model.add_constraint(
                        {
                            self.rice_mode[(land_id, year)]: 1,
                            self.rice_mode[(land_id, year + 1)]: 1,
                        },
                        upper=1,
                        name="strict_rotation_rice",
                    )
            # 普通大棚相邻实际季的合法作物集合互不重叠，适宜性已自动排除重茬。

    def _add_bean_constraints(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            area = float(land_row.area_mu)
            first_window: dict[int, float] = defaultdict(float)
            for item, index in self.x.items():
                item_land, crop_id, _season, year = item
                if item_land == land_id and crop_id in self.bean_ids and year in {2024, 2025}:
                    first_window[index] += 1
            self.model.add_constraint(
                dict(first_window),
                lower=area - self.bean_2023[land_id],
                name="bean_window_2023_2025",
            )
            for start in range(2024, 2029):
                coefficients: dict[int, float] = defaultdict(float)
                for item, index in self.x.items():
                    item_land, crop_id, _season, year = item
                    if item_land == land_id and crop_id in self.bean_ids and start <= year <= start + 2:
                        coefficients[index] += 1
                self.model.add_constraint(
                    dict(coefficients), lower=area, name=f"bean_window_{start}_{start + 2}"
                )

    def _add_demand_constraints(self) -> None:
        # 销量上限已直接作为汇总销售变量的上界；保留该方法名以对应论文中的约束组。
        return None

    def q1_binary_warm_start(self) -> dict[str, float] | None:
        """将第一问滞销主方案的0-1种植结构用作第一轮热启动。"""
        if not Q1_WARM_START.exists():
            return None
        try:
            previous = json.loads(Q1_WARM_START.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        start = {self.model.names[index]: 0.0 for index in self.y.values()}
        start.update({self.model.names[index]: 0.0 for index in self.rice_mode.values()})
        for row in previous.get("plan", []):
            item = (row["land_id"], int(row["crop_id"]), row["season"], int(row["year"]))
            if item in self.y and float(row["area_mu"]) > 1e-5:
                start[self.model.names[self.y[item]]] = 1.0
            if (
                self.land_info[row["land_id"]]["land_type"] == "水浇地"
                and row["season"] == "单季"
            ):
                start[self.model.names[self.rice_mode[(row["land_id"], int(row["year"]))]]] = 1.0
        return start

    def solve(
        self,
        solver: str,
        time_limit: float,
        mip_gap: float,
        warm_start: dict[str, float] | None,
        log_file: Path,
        mip_focus: int,
        threads: int,
    ) -> SolverResult:
        if solver == "highs":
            return self.model.solve_highs(time_limit, mip_gap)
        # Gurobi for Windows cannot reliably open a LogFile path containing Chinese
        # characters.  The project path contains “虚拟C盘”, so write to an ASCII
        # temporary location first and retain the requested project log afterwards.
        temporary_log = Path(tempfile.gettempdir()) / log_file.name
        result = self.model.solve_gurobi(
            time_limit=time_limit,
            mip_gap=mip_gap,
            warm_start=warm_start,
            log_file=temporary_log,
            mip_focus=mip_focus,
            threads=threads,
        )
        if temporary_log.exists():
            shutil.copy2(temporary_log, log_file)
        return result

    def configure_risk_round(self, mean_profit_star: float, retention: float) -> float:
        if not 0 < retention <= 1:
            raise ValueError("综合利润保留率必须满足 0 < retention <= 1")
        floor = retention * mean_profit_star
        coefficients = {
            index: float(value)
            for index, value in enumerate(self.mean_profit)
            if abs(value) > 1e-12
        }
        self.model.add_constraint(coefficients, lower=floor, name="mean_profit_retention")
        self.model.objective = (-self.scenario_profit["pessimistic"]).tolist()
        return floor

    def full_warm_start(self, solution: np.ndarray) -> dict[str, float]:
        return {
            name: float(value)
            for name, value in zip(self.model.names, solution, strict=True)
        }

    def extract_plan(self, solution: np.ndarray) -> list[dict]:
        plan = []
        for land_id, crop_id, season, year in self.combinations:
            value = max(0.0, float(solution[self.x[(land_id, crop_id, season, year)]]))
            if value <= 1e-5:
                continue
            plan.append(
                {
                    "year": year,
                    "season": season,
                    "land_id": land_id,
                    "land_type": self.land_info[land_id]["land_type"],
                    "crop_id": crop_id,
                    "crop_name": self.crop_info[crop_id]["crop_name"],
                    "area_mu": round(value, 6),
                }
            )
        return sorted(plan, key=lambda row: (row["year"], row["season"], row["land_id"], row["crop_id"]))

    def extract_scenario(self, solution: np.ndarray, scenario: str) -> dict:
        bucket = defaultdict(
            lambda: {"production": 0.0, "normal": 0.0, "revenue": 0.0, "cost": 0.0}
        )
        for land_id, crop_id, season, year in self.combinations:
            x_value = max(0.0, float(solution[self.x[(land_id, crop_id, season, year)]]))
            if x_value <= 1e-8:
                continue
            land_type = self.land_info[land_id]["land_type"]
            production = self.yield_value(crop_id, land_type, season, scenario) * x_value
            cost = self.cost_value(crop_id, land_type, season, year) * x_value
            values = bucket[(year, crop_id, season)]
            values["production"] += production
            values["cost"] += cost
        for (item_scenario, crop_id, season, year), u_index in self.u.items():
            if item_scenario != scenario:
                continue
            u_value = max(0.0, float(solution[u_index]))
            if u_value <= 1e-8 and (year, crop_id, season) not in bucket:
                continue
            land_type = next(
                item_land_type
                for item_crop, item_land_type, item_season in self.param_info
                if item_crop == crop_id and item_season == season
            )
            price = self.price_value(crop_id, land_type, season, year, scenario)
            values = bucket[(year, crop_id, season)]
            values["normal"] = u_value
            values["revenue"] = price * u_value

        sales = []
        annual = defaultdict(
            lambda: {
                "production_jin": 0.0,
                "normal_sales_jin": 0.0,
                "surplus_jin": 0.0,
                "revenue_yuan": 0.0,
                "cost_yuan": 0.0,
                "profit_yuan": 0.0,
            }
        )
        for (year, crop_id, season), values in sorted(bucket.items()):
            surplus = max(0.0, values["production"] - values["normal"])
            profit = values["revenue"] - values["cost"]
            row = {
                "year": year,
                "crop_id": crop_id,
                "crop_name": self.crop_info[crop_id]["crop_name"],
                "season": season,
                "demand_jin": round(self.demand_value(crop_id, season, year, scenario), 4),
                "production_jin": round(values["production"], 4),
                "normal_sales_jin": round(values["normal"], 4),
                "surplus_jin": round(surplus, 4),
                "revenue_yuan": round(values["revenue"], 4),
                "cost_yuan": round(values["cost"], 4),
                "profit_yuan": round(profit, 4),
            }
            sales.append(row)
            summary = annual[year]
            for name in summary:
                summary[name] += row[name]
        annual_rows = [
            {
                "year": year,
                **{name: round(value, 4) for name, value in annual[year].items()},
            }
            for year in YEARS
        ]
        totals = {
            name: round(sum(row[name] for row in annual_rows), 4)
            for name in (
                "production_jin",
                "normal_sales_jin",
                "surplus_jin",
                "revenue_yuan",
                "cost_yuan",
                "profit_yuan",
            )
        }
        totals["surplus_rate"] = (
            0.0
            if totals["production_jin"] <= EPS
            else totals["surplus_jin"] / totals["production_jin"]
        )
        return {
            "scenario": scenario,
            "parameters": SCENARIO_PARAMETERS[scenario],
            "totals": totals,
            "annual_summary": annual_rows,
            "sales": sales,
        }

    def validate(self, solution: np.ndarray, plan: list[dict], scenario_outputs: dict[str, dict]) -> dict:
        area_by_group = defaultdict(float)
        crop_count = defaultdict(int)
        min_area_violation = 0.0
        for row in plan:
            group = (row["land_id"], row["year"], row["season"])
            area_by_group[group] += row["area_mu"]
            crop_count[group] += 1
            area = float(self.land_info[row["land_id"]]["area_mu"])
            minimum = max(self.min_abs, self.min_ratio * area)
            min_area_violation = max(min_area_violation, minimum - row["area_mu"])

        area_error = 0.0
        max_crop_excess = 0
        for land_row in self.land.itertuples(index=False):
            for year in YEARS:
                if land_row.land_type == "水浇地":
                    rice = solution[self.rice_mode[(land_row.land_id, year)]] > 0.5
                    active = ["单季"] if rice else ["第一季", "第二季"]
                elif land_row.land_type in {"平旱地", "梯田", "山坡地"}:
                    active = ["单季"]
                else:
                    active = ["第一季", "第二季"]
                for season in active:
                    area_error = max(
                        area_error,
                        abs(area_by_group[(land_row.land_id, year, season)] - land_row.area_mu),
                    )
                    maximum = self.max_crops[(land_row.land_type, season)]
                    max_crop_excess = max(
                        max_crop_excess,
                        crop_count[(land_row.land_id, year, season)] - maximum,
                    )

        rotation_violations = 0
        for land_row in self.land.itertuples(index=False):
            land_id, land_type = land_row.land_id, land_row.land_type
            if land_type in {"平旱地", "梯田", "山坡地"}:
                for crop_id in self.allowed_by_land_type[(land_type, "单季")]:
                    values = [solution[self.y[(land_id, crop_id, "单季", year)]] > 0.5 for year in YEARS]
                    rotation_violations += int(crop_id in self.last_crop_ids[land_id] and values[0])
                    rotation_violations += sum(int(values[k] and values[k + 1]) for k in range(len(values) - 1))
            elif land_type == "智慧大棚":
                for crop_id in self.allowed_by_land_type[(land_type, "第一季")]:
                    first = [solution[self.y[(land_id, crop_id, "第一季", year)]] > 0.5 for year in YEARS]
                    second = [solution[self.y[(land_id, crop_id, "第二季", year)]] > 0.5 for year in YEARS]
                    rotation_violations += int(crop_id in self.last_crop_ids[land_id] and first[0])
                    rotation_violations += sum(int(first[k] and second[k]) for k in range(len(YEARS)))
                    rotation_violations += sum(int(second[k] and first[k + 1]) for k in range(len(YEARS) - 1))
            elif land_type == "水浇地":
                rice = [solution[self.rice_mode[(land_id, year)]] > 0.5 for year in YEARS]
                rotation_violations += int(16 in self.last_crop_ids[land_id] and rice[0])
                rotation_violations += sum(int(rice[k] and rice[k + 1]) for k in range(len(rice) - 1))

        min_bean_slack = np.inf
        for land_row in self.land.itertuples(index=False):
            land_id, area = land_row.land_id, float(land_row.area_mu)
            first_total = self.bean_2023[land_id]
            for (item_land, crop_id, _season, year), index in self.x.items():
                if item_land == land_id and crop_id in self.bean_ids and year in {2024, 2025}:
                    first_total += solution[index]
            min_bean_slack = min(min_bean_slack, first_total - area)
            for start in range(2024, 2029):
                total = sum(
                    solution[index]
                    for (item_land, crop_id, _season, year), index in self.x.items()
                    if item_land == land_id
                    and crop_id in self.bean_ids
                    and start <= year <= start + 2
                )
                min_bean_slack = min(min_bean_slack, total - area)

        scenario_checks = {}
        for scenario, output in scenario_outputs.items():
            demand_excess = max(
                [row["normal_sales_jin"] - row["demand_jin"] for row in output["sales"]] + [0]
            )
            sales_closure = max(
                [
                    abs(row["production_jin"] - row["normal_sales_jin"] - row["surplus_jin"])
                    for row in output["sales"]
                ]
                + [0]
            )
            vector_profit = float(self.scenario_profit[scenario] @ solution)
            reported_profit = float(output["totals"]["profit_yuan"])
            scenario_checks[scenario] = {
                "max_demand_excess_jin": round(max(0.0, demand_excess), 8),
                "max_sales_closure_error_jin": round(sales_closure, 8),
                "profit_reconciliation_error_yuan": round(abs(vector_profit - reported_profit), 6),
                "pass": bool(
                    demand_excess <= 1e-3
                    and sales_closure <= 1e-3
                    and abs(vector_profit - reported_profit) <= 1e-2
                ),
            }

        profits = [scenario_outputs[name]["totals"]["profit_yuan"] for name in SCENARIOS]
        monotonic = profits[0] + 1e-3 >= profits[1] and profits[1] + 1e-3 >= profits[2]
        basic_pass = bool(
            area_error <= 1e-4
            and max_crop_excess <= 0
            and min_area_violation <= 1e-4
            and rotation_violations == 0
            and min_bean_slack >= -1e-4
            and all(item["pass"] for item in scenario_checks.values())
            and monotonic
        )
        return {
            "max_active_area_error_mu": round(max(0.0, area_error), 8),
            "max_crop_count_excess": int(max_crop_excess),
            "max_min_area_violation_mu": round(max(0.0, min_area_violation), 8),
            "strict_rotation_violation_count": int(rotation_violations),
            "minimum_bean_window_slack_mu": round(float(min_bean_slack), 8),
            "scenario_checks": scenario_checks,
            "profit_order_optimistic_ge_baseline_ge_pessimistic": bool(monotonic),
            "all_basic_checks_pass": basic_pass,
        }


def solver_metadata(result: SolverResult) -> dict:
    return {
        "solver": result.solver_name,
        "success": bool(result.success),
        "status": int(result.status),
        "message": result.message,
        "mip_gap": result.mip_gap,
        "mip_dual_bound": result.mip_dual_bound,
        "runtime_seconds": result.runtime_seconds,
        "node_count": result.node_count,
        "solution_count": result.solution_count,
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def named_solution(model: Q2Model, solution: np.ndarray) -> dict[str, float]:
    """将暖启动按变量名保存，避免模型重建后依赖变量创建顺序。"""
    return {
        name: float(value)
        for name, value in zip(model.model.names, solution, strict=True)
    }


def warm_start_by_name(named_values: dict[str, float], model: Q2Model) -> dict[str, float]:
    """为新建模型恢复同名变量的取值；不存在的变量按 0 处理。"""
    return {name: float(named_values.get(name, 0.0)) for name in model.model.names}


def scenario_profit_summary(model: Q2Model, solution: np.ndarray) -> dict[str, float]:
    return {
        scenario: float(model.scenario_profit[scenario] @ solution)
        for scenario in SCENARIOS
    }


def evaluate_solution(model: Q2Model, solution: np.ndarray) -> dict:
    """提取任一轮方案的完整可审计结果。"""
    plan = model.extract_plan(solution)
    scenario_outputs = {
        scenario: model.extract_scenario(solution, scenario)
        for scenario in SCENARIOS
    }
    validation = model.validate(solution, plan, scenario_outputs)
    profits = scenario_profit_summary(model, solution)
    mean_profit = float(model.mean_profit @ solution)
    return {
        "plan": plan,
        "scenario_outputs": scenario_outputs,
        "validation": validation,
        "metrics": {
            "mean_profit_yuan": mean_profit,
            "optimistic_profit_yuan": profits["optimistic"],
            "baseline_profit_yuan": profits["baseline"],
            "pessimistic_profit_yuan": profits["pessimistic"],
            "downside_gap_yuan": mean_profit - profits["pessimistic"],
            "optimistic_surplus_jin": float(scenario_outputs["optimistic"]["totals"]["surplus_jin"]),
            "baseline_surplus_jin": float(scenario_outputs["baseline"]["totals"]["surplus_jin"]),
            "pessimistic_surplus_jin": float(scenario_outputs["pessimistic"]["totals"]["surplus_jin"]),
        },
    }


def rounded_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: round(value, 4) for key, value in metrics.items()}


def retention_label(retention: float) -> str:
    return str(int(round(retention * 100)))


def parse_retention_grid(text: str) -> tuple[float, ...]:
    try:
        values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    except ValueError as exc:
        raise ValueError("--retention-grid 应为逗号分隔的小数，例如 0.90,0.95,0.98") from exc
    if not values or any(not 0 < value <= 1 for value in values):
        raise ValueError("所有综合利润保留率必须满足 0 < r <= 1")
    if len({round(value, 10) for value in values}) != len(values):
        raise ValueError("综合利润保留率不能重复")
    return tuple(sorted(values))


def common_output_header() -> dict:
    return {
        "model": "three_joint_stress_scenarios_two_round_milp",
        "years": YEARS,
        "scenario_weights": {scenario: SCENARIO_WEIGHT for scenario in SCENARIOS},
        "scenario_weight_interpretation": "等权决策权重，不代表真实概率",
        "surplus_treatment": "超过情景季次销量容量的产量滞销，收入为0",
        "demand_method": "沿用第一问作物—季次三类容量：单季全量、双季完整按历史、双季缺失50%—50%",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="求解2024年C题第二问")
    parser.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    parser.add_argument("--stage1-time-limit", type=float, default=900.0)
    parser.add_argument("--stage2-time-limit", type=float, default=900.0)
    parser.add_argument("--mip-gap", type=float, default=0.001, help="相对最优间隙，默认0.1%%")
    parser.add_argument(
        "--stage2-mip-gap",
        type=float,
        default=None,
        help="第二轮相对最优间隙；不填则与第一轮相同",
    )
    parser.add_argument(
        "--retention-grid",
        default="0.90,0.95,0.98",
        help="第二轮综合利润保留率集合，默认 0.90,0.95,0.98",
    )
    parser.add_argument(
        "--primary-retention",
        "--retention",
        dest="primary_retention",
        type=float,
        default=0.95,
        help="写入 q2_result.json 和 result2.xlsx 的主方案保留率，默认 0.95",
    )
    parser.add_argument("--mip-focus", type=int, choices=[0, 1, 2, 3], default=1)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-q1-warm-start", action="store_true")
    args = parser.parse_args()
    retentions = parse_retention_grid(args.retention_grid)
    if not any(abs(value - args.primary_retention) <= 1e-10 for value in retentions):
        raise ValueError("--primary-retention 必须包含在 --retention-grid 中")

    if not INPUT.exists():
        raise FileNotFoundError(f"缺少预处理工作簿：{INPUT.name}；请先运行 q1_workbook.mjs prepare")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    stage1_model = Q2Model()
    print(f"变量数：{len(stage1_model.model.names):,}；约束数：{len(stage1_model.model.constraint_lower):,}")
    print("第一轮：最大化三情景等权综合利润")
    stage1 = stage1_model.solve(
        solver=args.solver,
        time_limit=args.stage1_time_limit,
        mip_gap=args.mip_gap,
        warm_start=None if args.no_q1_warm_start else stage1_model.q1_binary_warm_start(),
        log_file=OUTPUT_DIR / "q2_stage1.log",
        mip_focus=args.mip_focus,
        threads=args.threads,
    )
    if stage1.x is None:
        raise RuntimeError(f"第一轮未得到可行解：{stage1.message}")
    mean_profit_star = float(stage1_model.mean_profit @ stage1.x)
    print(f"第一轮综合利润：{mean_profit_star:,.2f} 元；状态：{stage1.message}")

    stage1_detail = evaluate_solution(stage1_model, stage1.x)
    stage1_output = {
        **common_output_header(),
        "stage1": {
            **solver_metadata(stage1),
            **rounded_metrics(stage1_detail["metrics"]),
        },
        "plan": stage1_detail["plan"],
        "scenario_outputs": stage1_detail["scenario_outputs"],
        "validation": stage1_detail["validation"],
    }
    stage1_path = OUTPUT_DIR / "q2_stage1.json"
    write_json(stage1_path, stage1_output)
    print(f"第一轮完整三情景结果：{stage1_path}")

    stage1_start = named_solution(stage1_model, stage1.x)
    stage2_gap = args.mip_gap if args.stage2_mip_gap is None else args.stage2_mip_gap
    retention_outputs: dict[float, dict] = {}
    sensitivity_rows: list[dict] = []
    for retention in retentions:
        # 必须新建模型，确保每个 r 只含一个独立的平均利润下限约束。
        risk_model = Q2Model()
        floor = risk_model.configure_risk_round(mean_profit_star, retention)
        label = retention_label(retention)
        print(f"第二轮 r={retention:.0%}：综合利润不低于 {floor:,.2f} 元，最大化悲观情景利润")
        stage2 = risk_model.solve(
            solver=args.solver,
            time_limit=args.stage2_time_limit,
            mip_gap=stage2_gap,
            warm_start=warm_start_by_name(stage1_start, risk_model),
            log_file=OUTPUT_DIR / f"q2_stage2_retention_{label}.log",
            mip_focus=args.mip_focus,
            threads=args.threads,
        )
        if stage2.x is None:
            raise RuntimeError(f"第二轮 r={retention:.0%} 未得到可行解：{stage2.message}")

        detail = evaluate_solution(risk_model, stage2.x)
        metrics = detail["metrics"]
        floor_satisfied = metrics["mean_profit_yuan"] + 1e-3 >= floor
        if not detail["validation"]["all_basic_checks_pass"] or not floor_satisfied:
            raise RuntimeError(f"第二轮 r={retention:.0%} 的可行性核验失败")
        stage2_summary = {
            **solver_metadata(stage2),
            "mean_profit_floor_yuan": round(floor, 4),
            "mean_profit_retention_target": retention,
            "mean_profit_retention_ratio": metrics["mean_profit_yuan"] / mean_profit_star,
            "mean_profit_floor_satisfied": floor_satisfied,
            **rounded_metrics(metrics),
        }
        retention_output = {
            **common_output_header(),
            "profit_retention_target": retention,
            "stage1_mean_profit_yuan": round(mean_profit_star, 4),
            "stage2": stage2_summary,
            "plan": detail["plan"],
            "scenario_outputs": detail["scenario_outputs"],
            "validation": detail["validation"],
        }
        retention_path = OUTPUT_DIR / f"q2_retention_{label}.json"
        write_json(retention_path, retention_output)
        retention_outputs[retention] = retention_output

        sensitivity_rows.append({
            "retention": retention,
            "mean_profit_floor_yuan": floor,
            "mean_profit_yuan": metrics["mean_profit_yuan"],
            "mean_profit_retention_ratio": metrics["mean_profit_yuan"] / mean_profit_star,
            "optimistic_profit_yuan": metrics["optimistic_profit_yuan"],
            "baseline_profit_yuan": metrics["baseline_profit_yuan"],
            "pessimistic_profit_yuan": metrics["pessimistic_profit_yuan"],
            "downside_gap_yuan": metrics["downside_gap_yuan"],
            "mean_profit_change_vs_stage1_yuan": metrics["mean_profit_yuan"] - mean_profit_star,
            "pessimistic_profit_change_vs_stage1_yuan": metrics["pessimistic_profit_yuan"] - stage1_detail["metrics"]["pessimistic_profit_yuan"],
            "optimistic_surplus_jin": metrics["optimistic_surplus_jin"],
            "baseline_surplus_jin": metrics["baseline_surplus_jin"],
            "pessimistic_surplus_jin": metrics["pessimistic_surplus_jin"],
            "runtime_seconds": stage2.runtime_seconds,
            "mip_gap": stage2.mip_gap,
            "validation_pass": detail["validation"]["all_basic_checks_pass"] and floor_satisfied,
        })
        print(f"r={retention:.0%} 完整结果：{retention_path}")

    monotonic_tolerance = max(1_000.0, abs(mean_profit_star) * max(args.mip_gap, stage2_gap))
    pessimistic_values = [
        retention_outputs[retention]["stage2"]["pessimistic_profit_yuan"]
        for retention in retentions
    ]
    pessimistic_monotonic = all(
        pessimistic_values[index] + monotonic_tolerance >= pessimistic_values[index + 1]
        for index in range(len(pessimistic_values) - 1)
    )
    if not pessimistic_monotonic:
        raise RuntimeError("保留率敏感性未满足悲观利润的理论单调关系，请检查求解精度")

    csv_fields = list(sensitivity_rows[0])
    csv_path = OUTPUT_DIR / "q2_risk_sensitivity.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(sensitivity_rows)

    primary_retention = next(
        value for value in retentions if abs(value - args.primary_retention) <= 1e-10
    )
    primary = retention_outputs[primary_retention]
    primary_metrics = primary["stage2"]
    stage1_metrics = stage1_detail["metrics"]
    comparison = {
        "stage1_vs_primary": {
            "primary_retention": primary_retention,
            "mean_profit_change_yuan": round(primary_metrics["mean_profit_yuan"] - mean_profit_star, 4),
            "mean_profit_change_ratio": primary_metrics["mean_profit_yuan"] / mean_profit_star - 1.0,
            "optimistic_profit_change_yuan": round(primary_metrics["optimistic_profit_yuan"] - stage1_metrics["optimistic_profit_yuan"], 4),
            "baseline_profit_change_yuan": round(primary_metrics["baseline_profit_yuan"] - stage1_metrics["baseline_profit_yuan"], 4),
            "pessimistic_profit_change_yuan": round(primary_metrics["pessimistic_profit_yuan"] - stage1_metrics["pessimistic_profit_yuan"], 4),
            "downside_gap_change_yuan": round(primary_metrics["downside_gap_yuan"] - stage1_metrics["downside_gap_yuan"], 4),
            "surplus_change_jin": {
                scenario: round(
                    primary["scenario_outputs"][scenario]["totals"]["surplus_jin"]
                    - stage1_detail["scenario_outputs"][scenario]["totals"]["surplus_jin"],
                    4,
                )
                for scenario in SCENARIOS
            },
        }
    }
    compact_sensitivity = [
        {
            key: (round(value, 4) if isinstance(value, float) else value)
            for key, value in row.items()
        }
        for row in sensitivity_rows
    ]
    output = {
        **common_output_header(),
        "profit_retention_target": primary_retention,
        "stage1": stage1_output["stage1"],
        "stage2": primary["stage2"],
        "plan": primary["plan"],
        "scenario_outputs": primary["scenario_outputs"],
        "validation": primary["validation"],
        "comparison": comparison,
        "retention_sensitivity": {
            "pessimistic_profit_monotonic_with_tolerance": pessimistic_monotonic,
            "monotonic_tolerance_yuan": round(monotonic_tolerance, 4),
            "rows": compact_sensitivity,
        },
    }
    output_path = OUTPUT_DIR / "q2_result.json"
    write_json(output_path, output)

    print(f"主方案 r={primary_retention:.0%} 综合利润：{primary_metrics['mean_profit_yuan']:,.2f} 元")
    print(f"主方案 r={primary_retention:.0%} 悲观利润：{primary_metrics['pessimistic_profit_yuan']:,.2f} 元")
    print(f"主方案综合利润保留率：{primary_metrics['mean_profit_retention_ratio']:.6%}")
    print(f"主方案基础约束核验：{primary['validation']['all_basic_checks_pass']}")
    print(f"保留率敏感性：{csv_path}")
    print(f"输出：{output_path}")


if __name__ == "__main__":
    main()
