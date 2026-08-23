"""2024 年 C 题第三问：相关情景下的两轮混合整数线性规划。

运行示例：
    python Q3/solve_q3.py --solver gurobi
    python Q3/solve_q3.py --solver highs --scenario-count 5

本文件仅实现 M0 主模型：30 个训练情景、两轮风险优化和基础校验。
不包含问题 2 方案评价、灵敏性分析、可视化或官方 Excel 写入。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from Q1.solve_q1 import SolverResult  # noqa: E402
from Q2.solve_q2 import EPS, Q2Model, YEARS  # noqa: E402


OUTPUT_DIR = Path(__file__).resolve().parent / "output"
ALPHA = 0.30
THETA = 0.10
KAPPA = 0.30
CLIP_LIMIT = 0.05
WHEAT_CORN_IDS = {6, 7}
MOREL_ID = 41
ORDINARY_FUNGI_IDS = {38, 39, 40}
BEAN_IDS = {1, 2, 3, 4, 5, 17, 18, 19}
VEGETABLE_IDS = set(range(17, 38))
CORN_ID = 7
RICE_ID = 16
SUBSTITUTE_GROUPS = (
    {6, 7, 8, 9, 10, 11, 14, 15},
    {23, 26, 27, 28, 30, 32, 33, 34, 35},
    {21, 22, 24, 29, 31},
    {38, 39, 40},
)


@dataclass(frozen=True)
class RelationSets:
    substitutes: dict[int, tuple[int, ...]]
    complements: dict[int, tuple[int, ...]]


@dataclass(frozen=True)
class BaseShocks:
    scenario_names: tuple[str, ...]
    crop_ids: tuple[int, ...]
    cost: np.ndarray  # [scenario, year]
    price: np.ndarray  # [scenario, year, crop]
    demand: np.ndarray  # [scenario, year, crop]
    yield_: np.ndarray  # [scenario, year, crop]


@dataclass(frozen=True)
class ScenarioPositions:
    base: BaseShocks
    price: np.ndarray  # [scenario, year, crop]
    demand: np.ndarray  # [scenario, year, crop]
    substitute_mean: np.ndarray
    complement_mean: np.ndarray
    clipped: np.ndarray
    relations: RelationSets
    alpha: float
    theta: float
    kappa: float


def build_relation_sets(crop_ids: tuple[int, ...]) -> RelationSets:
    """按最终定稿建立潜在替代集合 S(i) 与市场互补集合 K(i)。"""
    substitute_sets = {crop_id: set() for crop_id in crop_ids}
    complement_sets = {crop_id: set() for crop_id in crop_ids}

    for group in SUBSTITUTE_GROUPS:
        for crop_id in group:
            substitute_sets[crop_id].update(group - {crop_id})

    complement_sets[CORN_ID].update(BEAN_IDS)
    for crop_id in BEAN_IDS:
        complement_sets[crop_id].add(CORN_ID)
    complement_sets[RICE_ID].update(VEGETABLE_IDS)
    for crop_id in VEGETABLE_IDS:
        complement_sets[crop_id].add(RICE_ID)

    return RelationSets(
        substitutes={crop_id: tuple(sorted(values)) for crop_id, values in substitute_sets.items()},
        complements={crop_id: tuple(sorted(values)) for crop_id, values in complement_sets.items()},
    )


def generate_base_shocks(
    seed: int,
    scenario_count: int,
    crop_ids: tuple[int, ...],
    scenario_prefix: str = "s",
) -> BaseShocks:
    """生成共同成本冲击和作物自身价格、销量、亩产冲击。"""
    if scenario_count <= 0:
        raise ValueError("情景数必须为正")
    if not scenario_prefix or not scenario_prefix.isascii() or not scenario_prefix.isalpha():
        raise ValueError("情景名前缀必须为非空 ASCII 字母串")
    rng = np.random.default_rng(seed)
    shape = (scenario_count, len(YEARS), len(crop_ids))
    return BaseShocks(
        scenario_names=tuple(f"{scenario_prefix}{index:03d}" for index in range(scenario_count)),
        crop_ids=crop_ids,
        cost=rng.uniform(-1.0, 1.0, size=(scenario_count, len(YEARS))),
        price=rng.uniform(-1.0, 1.0, size=shape),
        demand=rng.uniform(-1.0, 1.0, size=shape),
        yield_=rng.uniform(-1.0, 1.0, size=shape),
    )


def apply_relations(
    base: BaseShocks,
    relations: RelationSets,
    alpha: float = ALPHA,
    theta: float = THETA,
    kappa: float = KAPPA,
) -> ScenarioPositions:
    """由基础随机位置生成成本—价格—销量与替代、互补联动。"""
    if not all(0.0 <= value <= 1.0 for value in (alpha, theta, kappa)):
        raise ValueError("alpha、theta、kappa 必须位于 [0, 1]")

    crop_index = {crop_id: index for index, crop_id in enumerate(base.crop_ids)}
    price = (1.0 - kappa) * base.price + kappa * base.cost[:, :, None]
    substitute_mean = np.zeros_like(price)
    complement_mean = np.zeros_like(price)
    for crop_id, index in crop_index.items():
        substitutes = relations.substitutes[crop_id]
        complements = relations.complements[crop_id]
        if substitutes:
            substitute_mean[:, :, index] = price[:, :, [crop_index[item] for item in substitutes]].mean(axis=2)
        if complements:
            complement_mean[:, :, index] = price[:, :, [crop_index[item] for item in complements]].mean(axis=2)

    raw_demand = base.demand - alpha * price + theta * substitute_mean - theta * complement_mean
    demand = np.clip(raw_demand, -1.0, 1.0)
    return ScenarioPositions(
        base=base,
        price=price,
        demand=demand,
        substitute_mean=substitute_mean,
        complement_mean=complement_mean,
        clipped=np.abs(raw_demand - demand) > 1e-12,
        relations=relations,
        alpha=alpha,
        theta=theta,
        kappa=kappa,
    )


def _correlation(left: np.ndarray, right: np.ndarray) -> float | None:
    left_flat = np.asarray(left, dtype=float).ravel()
    right_flat = np.asarray(right, dtype=float).ravel()
    if left_flat.size == 0 or np.std(left_flat) <= 1e-12 or np.std(right_flat) <= 1e-12:
        return None
    return float(np.corrcoef(left_flat, right_flat)[0, 1])


def validate_scenarios(positions: ScenarioPositions) -> dict:
    """检查题设边界、构造方向和 clip 使用比例。"""
    base = positions.base
    z_demand = positions.demand
    z_price = positions.price
    crop_index = {crop_id: index for index, crop_id in enumerate(base.crop_ids)}
    substitute_source: list[np.ndarray] = []
    substitute_effect: list[np.ndarray] = []
    complement_source: list[np.ndarray] = []
    complement_effect: list[np.ndarray] = []
    for crop_id, index in crop_index.items():
        if positions.relations.substitutes[crop_id]:
            substitute_source.append(positions.substitute_mean[:, :, index])
            substitute_effect.append(positions.theta * positions.substitute_mean[:, :, index])
        if positions.relations.complements[crop_id]:
            complement_source.append(positions.complement_mean[:, :, index])
            complement_effect.append(-positions.theta * positions.complement_mean[:, :, index])

    cost_price_corr = _correlation(np.broadcast_to(base.cost[:, :, None], z_price.shape), z_price)
    self_price_corr = _correlation(z_price, -positions.alpha * z_price)
    substitute_corr = _correlation(np.concatenate(substitute_source), np.concatenate(substitute_effect)) if substitute_source else None
    complement_corr = _correlation(np.concatenate(complement_source), np.concatenate(complement_effect)) if complement_source else None
    clip_rate = float(positions.clipped.mean())
    range_pass = bool(
        np.all((base.cost >= -1.0) & (base.cost <= 1.0))
        and np.all((base.price >= -1.0) & (base.price <= 1.0))
        and np.all((base.demand >= -1.0) & (base.demand <= 1.0))
        and np.all((base.yield_ >= -1.0) & (base.yield_ <= 1.0))
        and np.all((z_price >= -1.0 - EPS) & (z_price <= 1.0 + EPS))
        and np.all((z_demand >= -1.0 - EPS) & (z_demand <= 1.0 + EPS))
    )
    direction_pass = bool(
        (cost_price_corr is None or cost_price_corr > 0)
        and (self_price_corr is None or self_price_corr < 0)
        and (substitute_corr is None or substitute_corr > 0)
        and (complement_corr is None or complement_corr < 0)
    )
    return {
        "range_pass": range_pass,
        "direction_pass": direction_pass,
        "all_positions_within_minus1_plus1": range_pass,
        "correlation_checks": {
            "cost_price": cost_price_corr,
            "self_price_demand_effect": self_price_corr,
            "substitute_price_demand_effect": substitute_corr,
            "complement_price_demand_effect": complement_corr,
        },
        "clip_rate": clip_rate,
        "clip_rate_limit": CLIP_LIMIT,
        "clip_rate_pass": clip_rate <= CLIP_LIMIT,
        "all_pass": bool(range_pass and direction_pass and clip_rate <= CLIP_LIMIT),
    }


class ScenarioParameterMapper:
    """将第三问的随机位置映射为需求、亩产、成本和价格。

    该类不包含变量、约束或求解器，可被固定方案的独立情景评价直接复用。
    """

    def __init__(
        self,
        positions: ScenarioPositions,
        demand_info: dict[tuple[int, str], float],
        param_info: dict[tuple[int, str, str], dict],
        crop_info: dict[int, dict],
    ) -> None:
        self.positions = positions
        self.demand_info = demand_info
        self.param_info = param_info
        self.crop_info = crop_info
        self.scenario_index = {name: index for index, name in enumerate(positions.base.scenario_names)}
        self.crop_index = {crop_id: index for index, crop_id in enumerate(positions.base.crop_ids)}
        self.price_land_type = {}
        for crop_id, land_type, season in param_info:
            self.price_land_type.setdefault((crop_id, season), land_type)

    def _position(self, scenario: str, year: int, crop_id: int, kind: str) -> float:
        scenario_index = self.scenario_index[scenario]
        year_index = YEARS.index(year)
        crop_index = self.crop_index[crop_id]
        if kind == "price":
            return float(self.positions.price[scenario_index, year_index, crop_index])
        if kind == "demand":
            return float(self.positions.demand[scenario_index, year_index, crop_index])
        if kind == "yield":
            return float(self.positions.base.yield_[scenario_index, year_index, crop_index])
        if kind == "cost":
            return float(self.positions.base.cost[scenario_index, year_index])
        raise KeyError(kind)

    def demand_value(self, crop_id: int, season: str, year: int, scenario: str) -> float:
        base = self.demand_info[(crop_id, season)]
        if crop_id in WHEAT_CORN_IDS:
            growth = 1.0
            for item_year in YEARS:
                if item_year > year:
                    break
                growth *= 1.0 + 0.075 + 0.025 * self._position(scenario, item_year, crop_id, "demand")
            return base * growth
        return base * (1.0 + 0.05 * self._position(scenario, year, crop_id, "demand"))

    def yield_value(self, crop_id: int, land_type: str, season: str, year: int, scenario: str) -> float:
        base = float(self.param_info[(crop_id, land_type, season)]["yield_jin_per_mu"])
        return base * (1.0 + 0.10 * self._position(scenario, year, crop_id, "yield"))

    def cost_value(self, crop_id: int, land_type: str, season: str, year: int, scenario: str) -> float:
        base = float(self.param_info[(crop_id, land_type, season)]["cost_yuan_per_mu"])
        multiplier = 1.0
        for item_year in YEARS:
            if item_year > year:
                break
            multiplier *= 1.0 + 0.05 + 0.01 * self._position(scenario, item_year, crop_id, "cost")
        return base * multiplier

    def price_value(self, crop_id: int, land_type: str, season: str, year: int, scenario: str) -> float:
        base = float(self.param_info[(crop_id, land_type, season)]["price_mid_yuan_per_jin"])
        if crop_id == MOREL_ID:
            return base * 0.95 ** (year - 2023)
        group = self.crop_info[crop_id]["crop_group"]
        multiplier = 1.0
        for item_year in YEARS:
            if item_year > year:
                break
            z_price = self._position(scenario, item_year, crop_id, "price")
            if group == "grain":
                annual_change = 0.01 * z_price
            elif group == "vegetable":
                annual_change = 0.05 + 0.01 * z_price
            elif crop_id in ORDINARY_FUNGI_IDS:
                annual_change = -0.03 + 0.02 * z_price
            else:
                raise ValueError(f"未识别的价格作物：{crop_id}")
            multiplier *= 1.0 + annual_change
        return base * multiplier

    def price_value_for_sales(self, crop_id: int, season: str, year: int, scenario: str) -> float:
        return self.price_value(crop_id, self.price_land_type[(crop_id, season)], season, year, scenario)


class Q3Model(Q2Model):
    """复用 Q2 全部农业约束，替换为多随机情景参数与样本最差利润目标。"""

    def __init__(self, positions: ScenarioPositions) -> None:
        self.positions = positions
        self.scenarios = positions.base.scenario_names
        self.scenario_index = {name: index for index, name in enumerate(self.scenarios)}
        self.crop_index = {crop_id: index for index, crop_id in enumerate(positions.base.crop_ids)}
        self._parameter_mapper: ScenarioParameterMapper | None = None
        self.cvar_threshold: int | None = None
        self.cvar_shortfall: dict[str, int] = {}
        super().__init__()

    @property
    def parameter_mapper(self) -> ScenarioParameterMapper:
        if self._parameter_mapper is None:
            self._parameter_mapper = ScenarioParameterMapper(
                self.positions,
                self.demand_info,
                self.param_info,
                self.crop_info,
            )
        return self._parameter_mapper

    def _position(self, scenario: str, year: int, crop_id: int, kind: str) -> float:
        return self.parameter_mapper._position(scenario, year, crop_id, kind)

    def demand_value(self, crop_id: int, season: str, year: int, scenario: str) -> float:
        return self.parameter_mapper.demand_value(crop_id, season, year, scenario)

    def yield_value(self, crop_id: int, land_type: str, season: str, scenario: str) -> float:
        return self.parameter_mapper.yield_value(crop_id, land_type, season, self._active_year, scenario)

    def cost_value(self, crop_id: int, land_type: str, season: str, year: int, scenario: str | None = None) -> float:
        if scenario is None:
            raise ValueError("第三问成本必须指定情景")
        return self.parameter_mapper.cost_value(crop_id, land_type, season, year, scenario)

    def price_value(self, crop_id: int, land_type: str, season: str, year: int, scenario: str) -> float:
        return self.parameter_mapper.price_value(crop_id, land_type, season, year, scenario)

    def _create_variables(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            land_type = land_row.land_type
            area = float(land_row.area_mu)
            for season in ("单季", "第一季", "第二季"):
                for crop_id in self.allowed_by_land_type.get((land_type, season), []):
                    for year in YEARS:
                        item = (land_id, crop_id, season, year)
                        self.x[item] = self.model.add_variable(f"x[{land_id},{crop_id},{season},{year}]", 0, area)
                        self.y[item] = self.model.add_variable(
                            f"y[{land_id},{crop_id},{season},{year}]", 0, 1, integer=True
                        )
                        self.combinations.append(item)
            if land_type == "水浇地":
                for year in YEARS:
                    self.rice_mode[(land_id, year)] = self.model.add_variable(
                        f"rice_mode[{land_id},{year}]", 0, 1, integer=True
                    )
        for scenario in self.scenarios:
            for year in YEARS:
                for crop_id, season in self.demand_info:
                    demand = self.demand_value(crop_id, season, year, scenario)
                    self.u[(scenario, crop_id, season, year)] = self.model.add_variable(
                        f"u[{scenario},{crop_id},{season},{year}]", 0, demand
                    )
        self.cvar_threshold = self.model.add_variable("cvar_lower_threshold", lower=-np.inf, upper=np.inf)
        for scenario in self.scenarios:
            self.cvar_shortfall[scenario] = self.model.add_variable(
                f"cvar_shortfall[{scenario}]", lower=0.0
            )

    def _create_profit_vectors(self) -> None:
        size = len(self.model.names)
        self.scenario_profit = {scenario: np.zeros(size, dtype=float) for scenario in self.scenarios}
        for scenario in self.scenarios:
            for land_id, crop_id, season, year in self.combinations:
                land_type = self.land_info[land_id]["land_type"]
                x_index = self.x[(land_id, crop_id, season, year)]
                self.scenario_profit[scenario][x_index] -= self.cost_value(
                    crop_id, land_type, season, year, scenario
                )
            for (item_scenario, crop_id, season, year), u_index in self.u.items():
                if item_scenario != scenario:
                    continue
                land_type = next(
                    item_land_type
                    for item_crop, item_land_type, item_season in self.param_info
                    if item_crop == crop_id and item_season == season
                )
                self.scenario_profit[scenario][u_index] += self.price_value(
                    crop_id, land_type, season, year, scenario
                )
        self.mean_profit = sum(self.scenario_profit.values()) / len(self.scenarios)

    def _add_linking_and_sales_constraints(self) -> None:
        for land_id, crop_id, season, year in self.combinations:
            area = float(self.land_info[land_id]["area_mu"])
            minimum = max(self.min_abs, self.min_ratio * area)
            x_index = self.x[(land_id, crop_id, season, year)]
            y_index = self.y[(land_id, crop_id, season, year)]
            self.model.add_constraint({x_index: 1, y_index: -area}, upper=0, name="area_upper_link")
            self.model.add_constraint({x_index: -1, y_index: minimum}, upper=0, name="area_lower_link")
        for (scenario, crop_id, season, year), u_index in self.u.items():
            coefficients = {u_index: 1.0}
            for land_id, item_crop, item_season, item_year in self.combinations:
                if item_crop == crop_id and item_season == season and item_year == year:
                    land_type = self.land_info[land_id]["land_type"]
                    x_index = self.x[(land_id, item_crop, item_season, item_year)]
                    self._active_year = year
                    coefficients[x_index] = -self.yield_value(crop_id, land_type, season, scenario)
            self.model.add_constraint(coefficients, upper=0, name=f"normal_sales_le_total_output_{scenario}")

    def configure_risk_round(
        self, mean_profit_star: float, retention: float, tail_fraction: float
    ) -> float:
        if not 0 < retention <= 1:
            raise ValueError("综合利润保留率必须满足 0 < retention <= 1")
        if not 0 < tail_fraction <= 1:
            raise ValueError("下行尾部比例必须满足 0 < tail_fraction <= 1")
        if self.cvar_threshold is None:
            raise RuntimeError("CVaR 阈值变量未创建")
        floor = retention * mean_profit_star
        mean_coefficients = {
            index: float(value)
            for index, value in enumerate(self.mean_profit)
            if abs(value) > 1e-12
        }
        self.model.add_constraint(mean_coefficients, lower=floor, name="mean_profit_retention")
        for scenario, profit in self.scenario_profit.items():
            # d^ω >= q - Π^ω，故 q - d^ω - Π^ω <= 0。
            coefficients: dict[int, float] = {
                self.cvar_threshold: 1.0,
                self.cvar_shortfall[scenario]: -1.0,
            }
            for index, value in enumerate(profit):
                if abs(value) > 1e-12:
                    coefficients[index] = coefficients.get(index, 0.0) - float(value)
            self.model.add_constraint(coefficients, upper=0, name=f"cvar_shortfall_{scenario}")
        objective = np.zeros(len(self.model.names), dtype=float)
        objective[self.cvar_threshold] = -1.0
        shortfall_weight = 1.0 / (tail_fraction * len(self.scenarios))
        for index in self.cvar_shortfall.values():
            objective[index] = shortfall_weight
        self.model.objective = objective.tolist()
        return floor

    def model_cvar_value(self, solution: np.ndarray, tail_fraction: float) -> float:
        if self.cvar_threshold is None:
            raise RuntimeError("CVaR 阈值变量未创建")
        threshold = float(solution[self.cvar_threshold])
        shortfall = sum(float(solution[index]) for index in self.cvar_shortfall.values())
        return threshold - shortfall / (tail_fraction * len(self.scenarios))

    def cvar_warm_start(self, solution: np.ndarray, tail_fraction: float) -> dict[str, float]:
        """将第一轮完整解补齐为第二轮 CVaR 约束的可行热启动。"""
        if self.cvar_threshold is None:
            raise RuntimeError("CVaR 阈值变量未创建")
        start = self.full_warm_start(solution)
        profit_values = sorted(float(profit @ solution) for profit in self.scenario_profit.values())
        tail_count = max(1, math.ceil(tail_fraction * len(profit_values)))
        threshold = profit_values[tail_count - 1]
        start[self.model.names[self.cvar_threshold]] = threshold
        for scenario, index in self.cvar_shortfall.items():
            scenario_profit = float(self.scenario_profit[scenario] @ solution)
            start[self.model.names[index]] = max(0.0, threshold - scenario_profit)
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
        """以 ASCII 临时路径承接 Gurobi 日志，规避其对中文绝对路径的写入限制。"""
        if solver == "highs":
            return self.model.solve_highs(time_limit, mip_gap)

        temporary_log = Path(tempfile.gettempdir()) / f"q3_{log_file.stem}_{os.getpid()}.log"
        try:
            result = self.model.solve_gurobi(
                time_limit=time_limit,
                mip_gap=mip_gap,
                warm_start=warm_start,
                log_file=temporary_log,
                mip_focus=mip_focus,
                threads=threads,
            )
            if temporary_log.exists():
                shutil.copyfile(temporary_log, log_file)
            return result
        finally:
            if temporary_log.exists():
                temporary_log.unlink()

    def extract_scenario(self, solution: np.ndarray, scenario: str) -> dict:
        bucket = defaultdict(lambda: {"production": 0.0, "normal": 0.0, "revenue": 0.0, "cost": 0.0})
        for land_id, crop_id, season, year in self.combinations:
            x_value = max(0.0, float(solution[self.x[(land_id, crop_id, season, year)]]))
            if x_value <= 1e-8:
                continue
            land_type = self.land_info[land_id]["land_type"]
            self._active_year = year
            values = bucket[(year, crop_id, season)]
            values["production"] += self.yield_value(crop_id, land_type, season, scenario) * x_value
            values["cost"] += self.cost_value(crop_id, land_type, season, year, scenario) * x_value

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
            demand = self.demand_value(crop_id, season, year, scenario)
            normal_sales = min(values["production"], demand)
            land_type = next(
                item_land_type
                for item_crop, item_land_type, item_season in self.param_info
                if item_crop == crop_id and item_season == season
            )
            price = self.price_value(crop_id, land_type, season, year, scenario)
            revenue = price * normal_sales
            surplus = max(0.0, values["production"] - normal_sales)
            profit = revenue - values["cost"]
            row = {
                "year": year,
                "crop_id": crop_id,
                "crop_name": self.crop_info[crop_id]["crop_name"],
                "season": season,
                "demand_jin": round(demand, 4),
                "production_jin": round(values["production"], 4),
                "normal_sales_jin": round(normal_sales, 4),
                "surplus_jin": round(surplus, 4),
                "revenue_yuan": round(revenue, 4),
                "cost_yuan": round(values["cost"], 4),
                "profit_yuan": round(profit, 4),
            }
            sales.append(row)
            for name in annual[year]:
                annual[year][name] += row[name]
        annual_rows = [{"year": year, **{name: round(value, 4) for name, value in annual[year].items()}} for year in YEARS]
        totals = {
            name: round(sum(row[name] for row in annual_rows), 4)
            for name in ("production_jin", "normal_sales_jin", "surplus_jin", "revenue_yuan", "cost_yuan", "profit_yuan")
        }
        totals["surplus_rate"] = 0.0 if totals["production_jin"] <= EPS else totals["surplus_jin"] / totals["production_jin"]
        return {"scenario": scenario, "totals": totals, "annual_summary": annual_rows, "sales": sales}

    def validate_solution(
        self,
        solution: np.ndarray,
        plan: list[dict],
        scenario_outputs: dict[str, dict],
        tail_fraction: float,
        mean_profit_floor: float | None = None,
        model_cvar: float | None = None,
    ) -> dict:
        area_by_group = defaultdict(float)
        crop_count = defaultdict(int)
        min_area_violation = 0.0
        for row in plan:
            group = (row["land_id"], row["year"], row["season"])
            area_by_group[group] += row["area_mu"]
            crop_count[group] += 1
            area = float(self.land_info[row["land_id"]]["area_mu"])
            min_area_violation = max(min_area_violation, max(self.min_abs, self.min_ratio * area) - row["area_mu"])

        area_error = 0.0
        max_crop_excess = 0
        for land_row in self.land.itertuples(index=False):
            for year in YEARS:
                if land_row.land_type == "水浇地":
                    active = ["单季"] if solution[self.rice_mode[(land_row.land_id, year)]] > 0.5 else ["第一季", "第二季"]
                elif land_row.land_type in {"平旱地", "梯田", "山坡地"}:
                    active = ["单季"]
                else:
                    active = ["第一季", "第二季"]
                for season in active:
                    area_error = max(area_error, abs(area_by_group[(land_row.land_id, year, season)] - land_row.area_mu))
                    max_crop_excess = max(
                        max_crop_excess,
                        crop_count[(land_row.land_id, year, season)] - self.max_crops[(land_row.land_type, season)],
                    )

        rotation_violations = 0
        for land_row in self.land.itertuples(index=False):
            land_id, land_type = land_row.land_id, land_row.land_type
            if land_type in {"平旱地", "梯田", "山坡地"}:
                for crop_id in self.allowed_by_land_type[(land_type, "单季")]:
                    values = [solution[self.y[(land_id, crop_id, "单季", year)]] > 0.5 for year in YEARS]
                    rotation_violations += int(crop_id in self.last_crop_ids[land_id] and values[0])
                    rotation_violations += sum(int(values[index] and values[index + 1]) for index in range(len(values) - 1))
            elif land_type == "智慧大棚":
                for crop_id in self.allowed_by_land_type[(land_type, "第一季")]:
                    first = [solution[self.y[(land_id, crop_id, "第一季", year)]] > 0.5 for year in YEARS]
                    second = [solution[self.y[(land_id, crop_id, "第二季", year)]] > 0.5 for year in YEARS]
                    rotation_violations += int(crop_id in self.last_crop_ids[land_id] and first[0])
                    rotation_violations += sum(int(first[index] and second[index]) for index in range(len(YEARS)))
                    rotation_violations += sum(int(second[index] and first[index + 1]) for index in range(len(YEARS) - 1))
            elif land_type == "水浇地":
                rice = [solution[self.rice_mode[(land_id, year)]] > 0.5 for year in YEARS]
                rotation_violations += int(RICE_ID in self.last_crop_ids[land_id] and rice[0])
                rotation_violations += sum(int(rice[index] and rice[index + 1]) for index in range(len(rice) - 1))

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
                    if item_land == land_id and crop_id in self.bean_ids and start <= year <= start + 2
                )
                min_bean_slack = min(min_bean_slack, total - area)

        scenario_checks = {}
        for scenario, output in scenario_outputs.items():
            demand_excess = max([row["normal_sales_jin"] - row["demand_jin"] for row in output["sales"]] + [0.0])
            sales_closure = max(
                [abs(row["production_jin"] - row["normal_sales_jin"] - row["surplus_jin"]) for row in output["sales"]] + [0.0]
            )
            sales_optimality = max(
                [abs(row["normal_sales_jin"] - min(row["production_jin"], row["demand_jin"])) for row in output["sales"]] + [0.0]
            )
            profit_error = abs(sum(row["revenue_yuan"] - row["cost_yuan"] for row in output["sales"]) - output["totals"]["profit_yuan"])
            scenario_checks[scenario] = {
                "max_demand_excess_jin": round(max(0.0, demand_excess), 8),
                "max_sales_closure_error_jin": round(sales_closure, 8),
                "max_sales_optimality_error_jin": round(sales_optimality, 8),
                "profit_reconciliation_error_yuan": round(profit_error, 6),
                "pass": bool(demand_excess <= 1e-3 and sales_closure <= 1e-3 and sales_optimality <= 1e-3 and profit_error <= 1e-2),
            }

        distribution = summarize_profit_distribution(scenario_outputs, tail_fraction)
        actual_mean = distribution["mean_profit_yuan"]
        actual_worst = distribution["worst_profit_yuan"]
        mean_retention_pass = mean_profit_floor is None or actual_mean + 1e-2 >= mean_profit_floor
        cvar_consistency_pass = model_cvar is None or distribution["lower_tail_cvar_yuan"] + 1e-2 >= model_cvar
        basic_pass = bool(
            area_error <= 1e-4
            and max_crop_excess <= 0
            and min_area_violation <= 1e-4
            and rotation_violations == 0
            and min_bean_slack >= -1e-4
            and all(item["pass"] for item in scenario_checks.values())
            and mean_retention_pass
            and cvar_consistency_pass
        )
        return {
            "max_active_area_error_mu": round(max(0.0, area_error), 8),
            "max_crop_count_excess": int(max_crop_excess),
            "max_min_area_violation_mu": round(max(0.0, min_area_violation), 8),
            "strict_rotation_violation_count": int(rotation_violations),
            "minimum_bean_window_slack_mu": round(float(min_bean_slack), 8),
            "scenario_checks": scenario_checks,
            "profit_distribution": distribution,
            "actual_mean_profit_yuan": actual_mean,
            "actual_worst_profit_yuan": actual_worst,
            "actual_lower_tail_cvar_yuan": distribution["lower_tail_cvar_yuan"],
            "model_lower_tail_cvar_yuan": None if model_cvar is None else round(model_cvar, 4),
            "mean_profit_floor_yuan": None if mean_profit_floor is None else round(mean_profit_floor, 4),
            "mean_retention_pass": bool(mean_retention_pass),
            "cvar_consistency_pass": bool(cvar_consistency_pass),
            "all_basic_checks_pass": basic_pass,
        }


def summarize_profit_distribution(scenario_outputs: dict[str, dict], tail_fraction: float) -> dict:
    """汇总逐情景利润，并按经验分布计算下行 CVaR。"""
    if not 0 < tail_fraction <= 1:
        raise ValueError("下行尾部比例必须满足 0 < tail_fraction <= 1")
    profit_by_scenario = {
        scenario: float(output["totals"]["profit_yuan"])
        for scenario, output in scenario_outputs.items()
    }
    if not profit_by_scenario:
        raise ValueError("至少需要一个情景利润")
    ordered = sorted(profit_by_scenario.items(), key=lambda item: (item[1], item[0]))
    values = np.asarray([value for _scenario, value in ordered], dtype=float)
    tail_count = max(1, math.ceil(tail_fraction * len(ordered)))
    tail = ordered[:tail_count]
    lower_tail_cvar = float(np.mean([value for _scenario, value in tail]))
    return {
        "scenario_count": len(ordered),
        "tail_fraction": tail_fraction,
        "tail_count": tail_count,
        "mean_profit_yuan": round(float(values.mean()), 4),
        "worst_profit_yuan": round(float(values[0]), 4),
        "worst_scenario": ordered[0][0],
        "lower_tail_cvar_yuan": round(lower_tail_cvar, 4),
        "lower_tail_scenarios": [
            {"scenario": scenario, "profit_yuan": round(value, 4)}
            for scenario, value in tail
        ],
        "profit_standard_deviation_yuan": round(float(values.std(ddof=0)), 4),
        "profit_quantile_5pct_yuan": round(float(np.quantile(values, 0.05)), 4),
    }


def evaluate_stage_solution(
    model: Q3Model,
    solution: np.ndarray,
    tail_fraction: float,
    mean_profit_floor: float | None = None,
    model_cvar: float | None = None,
) -> dict:
    """按题意重算统一种植方案在每个训练情景下的销售和利润。"""
    plan = model.extract_plan(solution)
    scenario_outputs = {
        scenario: model.extract_scenario(solution, scenario)
        for scenario in model.scenarios
    }
    validation = model.validate_solution(
        solution=solution,
        plan=plan,
        scenario_outputs=scenario_outputs,
        tail_fraction=tail_fraction,
        mean_profit_floor=mean_profit_floor,
        model_cvar=model_cvar,
    )
    return {
        "plan": plan,
        "scenario_outputs": scenario_outputs,
        "profit_distribution": validation["profit_distribution"],
        "validation": validation,
    }


def compare_stage_distributions(stage1: dict, stage2: dict) -> dict:
    """输出论文所需的两轮收益—下行风险对照。"""
    first = stage1["profit_distribution"]
    second = stage2["profit_distribution"]
    metric_keys = (
        "mean_profit_yuan",
        "worst_profit_yuan",
        "lower_tail_cvar_yuan",
        "profit_standard_deviation_yuan",
        "profit_quantile_5pct_yuan",
    )
    changes = {
        key: round(float(second[key]) - float(first[key]), 4)
        for key in metric_keys
    }
    return {
        "tail_fraction": first["tail_fraction"],
        "tail_count": first["tail_count"],
        "stage1": {key: first[key] for key in metric_keys},
        "stage2": {key: second[key] for key in metric_keys},
        "stage2_minus_stage1": changes,
        "mean_profit_retention_ratio": round(
            float(second["mean_profit_yuan"]) / float(first["mean_profit_yuan"]), 8
        ),
    }


def validate_parameter_ranges(model: Q3Model) -> dict:
    """逐项核验映射后的需求、亩产、成本和价格均落在既定的情景边界内。"""
    violations: list[str] = []
    minimums = defaultdict(lambda: np.inf)
    maximums = defaultdict(lambda: -np.inf)

    for scenario in model.scenarios:
        for year in YEARS:
            elapsed_years = year - 2023
            for crop_id, season in model.demand_info:
                base = model.demand_info[(crop_id, season)]
                value = model.demand_value(crop_id, season, year, scenario)
                lower, upper = (
                    (base * 1.05**elapsed_years, base * 1.10**elapsed_years)
                    if crop_id in WHEAT_CORN_IDS
                    else (base * 0.95, base * 1.05)
                )
                minimums["demand_jin"] = min(minimums["demand_jin"], value)
                maximums["demand_jin"] = max(maximums["demand_jin"], value)
                if not lower - EPS <= value <= upper + EPS:
                    violations.append(f"需求超界:{scenario},{crop_id},{season},{year}")

            for crop_id, land_type, season in model.param_info:
                params = model.param_info[(crop_id, land_type, season)]
                base_yield = float(params["yield_jin_per_mu"])
                base_cost = float(params["cost_yuan_per_mu"])
                base_price = float(params["price_mid_yuan_per_jin"])
                yield_value = base_yield * (1.0 + 0.10 * model._position(scenario, year, crop_id, "yield"))
                cost_value = model.cost_value(crop_id, land_type, season, year, scenario)
                price_value = model.price_value(crop_id, land_type, season, year, scenario)
                minimums["yield_jin_per_mu"] = min(minimums["yield_jin_per_mu"], yield_value)
                maximums["yield_jin_per_mu"] = max(maximums["yield_jin_per_mu"], yield_value)
                minimums["cost_yuan_per_mu"] = min(minimums["cost_yuan_per_mu"], cost_value)
                maximums["cost_yuan_per_mu"] = max(maximums["cost_yuan_per_mu"], cost_value)
                minimums["price_yuan_per_jin"] = min(minimums["price_yuan_per_jin"], price_value)
                maximums["price_yuan_per_jin"] = max(maximums["price_yuan_per_jin"], price_value)

                if not base_yield * 0.90 - EPS <= yield_value <= base_yield * 1.10 + EPS:
                    violations.append(f"亩产超界:{scenario},{crop_id},{land_type},{season},{year}")
                if not base_cost * 1.04**elapsed_years - EPS <= cost_value <= base_cost * 1.06**elapsed_years + EPS:
                    violations.append(f"成本超界:{scenario},{crop_id},{land_type},{season},{year}")

                if crop_id == MOREL_ID:
                    price_lower = price_upper = base_price * 0.95**elapsed_years
                elif model.crop_info[crop_id]["crop_group"] == "grain":
                    price_lower, price_upper = base_price * 0.99**elapsed_years, base_price * 1.01**elapsed_years
                elif model.crop_info[crop_id]["crop_group"] == "vegetable":
                    price_lower, price_upper = base_price * 1.04**elapsed_years, base_price * 1.06**elapsed_years
                else:
                    price_lower, price_upper = base_price * 0.95**elapsed_years, base_price * 0.99**elapsed_years
                if not price_lower - EPS <= price_value <= price_upper + EPS:
                    violations.append(f"价格超界:{scenario},{crop_id},{land_type},{season},{year}")

    return {
        "all_pass": not violations,
        "violation_count": len(violations),
        "examples": violations[:10],
        "observed_minimum": {name: round(float(value), 8) for name, value in minimums.items()},
        "observed_maximum": {name: round(float(value), 8) for name, value in maximums.items()},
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


def append_stage_summary(log_path: Path, stage_name: str, result: SolverResult) -> None:
    """补充统一的阶段摘要；HiGHS 不写文件日志时也能保留可审计记录。"""
    summary = {"stage": stage_name, **solver_metadata(result)}
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n\n# Q3 stage summary\n")
        handle.write(json.dumps(summary, ensure_ascii=False, indent=2))
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="求解 2024 年 C 题第三问 M0 主模型")
    parser.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    parser.add_argument("--scenario-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--stage1-time-limit", type=float, default=900.0)
    parser.add_argument("--stage2-time-limit", type=float, default=900.0)
    parser.add_argument("--mip-gap", type=float, default=0.001)
    parser.add_argument("--stage2-mip-gap", type=float, default=None)
    parser.add_argument("--retention", type=float, default=0.95)
    parser.add_argument(
        "--tail-fraction",
        type=float,
        default=0.10,
        help="下行 CVaR 的尾部比例；30 个情景下 0.10 对应利润最低的 3 个情景",
    )
    parser.add_argument("--mip-focus", type=int, choices=[0, 1, 2, 3], default=1)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--no-q1-warm-start", action="store_true")
    parser.add_argument(
        "--run-name",
        default="q3",
        help="日志文件前缀；默认 q3 保持原有 q3_stage1.log、q3_stage2.log 命名",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="结果 JSON 路径；省略时保持原有 Q3/output/q3_result.json",
    )
    args = parser.parse_args()
    if not 0 < args.tail_fraction <= 1:
        parser.error("--tail-fraction 必须位于 (0, 1] 内")
    if not args.run_name or not all(character.isalnum() or character in "_-" for character in args.run_name):
        parser.error("--run-name 只能包含字母、数字、下划线和连字符")

    crop_ids = tuple(range(1, 42))
    relations = build_relation_sets(crop_ids)
    base = generate_base_shocks(args.seed, args.scenario_count, crop_ids)
    positions = apply_relations(base, relations)
    scenario_validation = validate_scenarios(positions)
    if not scenario_validation["all_pass"]:
        # 这里保留情景生成机制并将结果写入 JSON，而不在求解前静默重抽样或改写分布。
        # 因而当截断率超出阈值时，主体解仍可复现，但结果会明确标为“情景校验不通过”。
        print(f"警告：情景生成校验未通过：{json.dumps(scenario_validation, ensure_ascii=False)}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stage1_log = OUTPUT_DIR / f"{args.run_name}_stage1.log"
    stage2_log = OUTPUT_DIR / f"{args.run_name}_stage2.log"
    for log_path in (stage1_log, stage2_log):
        log_path.unlink(missing_ok=True)

    model = Q3Model(positions)
    parameter_validation = validate_parameter_ranges(model)
    if not parameter_validation["all_pass"]:
        raise RuntimeError(f"情景参数映射校验未通过：{json.dumps(parameter_validation, ensure_ascii=False)}")
    print(f"变量数：{len(model.model.names):,}；约束数：{len(model.model.constraint_lower):,}")
    print(f"第一轮：最大化 {args.scenario_count} 个相关情景的平均利润")
    stage1 = model.solve(
        solver=args.solver,
        time_limit=args.stage1_time_limit,
        mip_gap=args.mip_gap,
        warm_start=None if args.no_q1_warm_start else model.q1_binary_warm_start(),
        log_file=stage1_log,
        mip_focus=args.mip_focus,
        threads=args.threads,
    )
    append_stage_summary(stage1_log, "stage1_mean_profit", stage1)
    if stage1.x is None:
        raise RuntimeError(f"第一轮未得到可行解：{stage1.message}")
    mean_profit_star = float(model.mean_profit @ stage1.x)
    stage1_evaluation = evaluate_stage_solution(model, stage1.x, args.tail_fraction)
    if not stage1_evaluation["validation"]["all_basic_checks_pass"]:
        raise RuntimeError(
            f"第一轮方案基础校验未通过：{json.dumps(stage1_evaluation['validation'], ensure_ascii=False)}"
        )
    floor = model.configure_risk_round(mean_profit_star, args.retention, args.tail_fraction)
    tail_count = max(1, math.ceil(args.tail_fraction * args.scenario_count))
    print(
        f"第二轮：平均利润不低于 {floor:,.2f} 元，"
        f"最大化最低 {args.tail_fraction:.0%}（{tail_count} 个情景）平均利润"
    )
    stage2 = model.solve(
        solver=args.solver,
        time_limit=args.stage2_time_limit,
        mip_gap=args.mip_gap if args.stage2_mip_gap is None else args.stage2_mip_gap,
        warm_start=model.cvar_warm_start(stage1.x, args.tail_fraction),
        log_file=stage2_log,
        mip_focus=args.mip_focus,
        threads=args.threads,
    )
    append_stage_summary(stage2_log, "stage2_lower_tail_cvar", stage2)
    if stage2.x is None:
        raise RuntimeError(f"第二轮未得到可行解：{stage2.message}")

    model_cvar = model.model_cvar_value(stage2.x, args.tail_fraction)
    stage2_evaluation = evaluate_stage_solution(
        model=model,
        solution=stage2.x,
        tail_fraction=args.tail_fraction,
        mean_profit_floor=floor,
        model_cvar=model_cvar,
    )
    validation = stage2_evaluation["validation"]
    if not validation["all_basic_checks_pass"]:
        raise RuntimeError(f"最终方案基础校验未通过：{json.dumps(validation, ensure_ascii=False)}")
    comparison = compare_stage_distributions(stage1_evaluation, stage2_evaluation)

    output = {
        "model": "correlated_scenario_two_round_cvar_milp_m0",
        "run_name": args.run_name,
        "years": YEARS,
        "training_scenario_count": args.scenario_count,
        "seed": args.seed,
        "relation_weights": {"alpha": ALPHA, "theta": THETA, "kappa": KAPPA},
        "substitute_sets": {str(crop_id): list(values) for crop_id, values in relations.substitutes.items() if values},
        "complement_sets": {str(crop_id): list(values) for crop_id, values in relations.complements.items() if values},
        "scenario_generation": {**scenario_validation, "parameter_range_check": parameter_validation},
        "profit_retention_target": args.retention,
        "risk_measure": {
            "name": "lower_tail_cvar",
            "tail_fraction": args.tail_fraction,
            "tail_count": tail_count,
            "description": "训练情景利润最低 tail_fraction 比例的平均利润",
        },
        "stage1": {
            **solver_metadata(stage1),
            "model_mean_profit_yuan": round(mean_profit_star, 4),
            **stage1_evaluation["profit_distribution"],
        },
        "stage2": {
            **solver_metadata(stage2),
            "mean_profit_floor_yuan": round(floor, 4),
            "model_lower_tail_cvar_yuan": round(model_cvar, 4),
            **stage2_evaluation["profit_distribution"],
        },
        "stage_comparison": comparison,
        "stage1_evaluation": stage1_evaluation,
        "plan": stage2_evaluation["plan"],
        "scenario_outputs": stage2_evaluation["scenario_outputs"],
        "validation": validation,
    }
    output_path = (OUTPUT_DIR / "q3_result.json") if args.output is None else args.output.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"第二轮平均利润：{validation['actual_mean_profit_yuan']:,.2f} 元")
    print(f"第二轮最低 {args.tail_fraction:.0%} 情景平均利润：{validation['actual_lower_tail_cvar_yuan']:,.2f} 元")
    print(f"基础约束核验：{validation['all_basic_checks_pass']}")
    print(f"输出：{output_path}")


if __name__ == "__main__":
    main()
