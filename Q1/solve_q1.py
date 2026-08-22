"""第一问：2024—2030 年多时期混合整数线性规划。

运行：
    python solve_q1.py --case both --solver gurobi
    python solve_q1.py --case 1      # 小问1：超额产量滞销
    python solve_q1.py --case 2      # 小问2：超额产量按50%售价销售

本文件只负责建模、求解和输出 JSON；q1_workbook.mjs 负责预处理工作簿和官方结果模板。
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


ROOT = Path(".")
INPUT = ROOT / "C题_预处理数据表_第一问修订版.xlsx"
OUTPUT_DIR = ROOT / "Q1" / "output"
YEARS = list(range(2024, 2031))
EPS = 1e-6


def read_sheet(name: str) -> pd.DataFrame:
    return pd.read_excel(INPUT, sheet_name=name)


@dataclass
class Variable:
    index: int
    name: str


@dataclass
class SolverResult:
    """统一 HiGHS 与 Gurobi 的结果字段，避免后续提取逻辑分叉。"""

    x: np.ndarray | None
    fun: float | None
    success: bool
    status: int
    message: str
    solver_name: str
    mip_gap: float | None = None
    mip_dual_bound: float | None = None
    runtime_seconds: float | None = None
    node_count: float | None = None
    solution_count: int | None = None


class ModelBuilder:
    """只封装变量和线性约束，保持模型代码可读。"""

    def __init__(self) -> None:
        self.names: list[str] = []
        self.lower: list[float] = []
        self.upper: list[float] = []
        self.integer: list[int] = []
        self.objective: list[float] = []
        self.row_i: list[int] = []
        self.col_i: list[int] = []
        self.values: list[float] = []
        self.constraint_lower: list[float] = []
        self.constraint_upper: list[float] = []
        self.constraint_names: list[str] = []

    def add_variable(self, name: str, lower=0.0, upper=np.inf, integer=False) -> int:
        index = len(self.names)
        self.names.append(name)
        self.lower.append(float(lower))
        self.upper.append(float(upper))
        self.integer.append(1 if integer else 0)
        self.objective.append(0.0)
        return index

    def set_objective(self, index: int, coefficient: float) -> None:
        self.objective[index] = float(coefficient)

    def add_constraint(self, coefficients: dict[int, float], lower=-np.inf, upper=np.inf, name="") -> None:
        row = len(self.constraint_lower)
        for column, value in coefficients.items():
            if abs(value) > 1e-12:
                self.row_i.append(row)
                self.col_i.append(column)
                self.values.append(float(value))
        self.constraint_lower.append(float(lower))
        self.constraint_upper.append(float(upper))
        self.constraint_names.append(name)

    def matrix(self):
        return coo_matrix(
            (self.values, (self.row_i, self.col_i)),
            shape=(len(self.constraint_lower), len(self.names)),
        ).tocsr()

    def solve_highs(self, time_limit: float, mip_gap: float) -> SolverResult:
        result = milp(
            c=np.asarray(self.objective),
            integrality=np.asarray(self.integer),
            bounds=Bounds(np.asarray(self.lower), np.asarray(self.upper)),
            constraints=LinearConstraint(
                self.matrix(),
                np.asarray(self.constraint_lower),
                np.asarray(self.constraint_upper),
            ),
            options={
                "time_limit": time_limit,
                "mip_rel_gap": mip_gap,
                "presolve": True,
                "disp": True,
            },
        )
        return SolverResult(
            x=result.x,
            fun=None if result.fun is None else float(result.fun),
            success=bool(result.success),
            status=int(result.status),
            message=str(result.message),
            solver_name="SciPy milp（HiGHS 分支切割）",
            mip_gap=None if getattr(result, "mip_gap", None) is None else float(result.mip_gap),
            mip_dual_bound=(
                None if getattr(result, "mip_dual_bound", None) is None else float(result.mip_dual_bound)
            ),
            node_count=None if getattr(result, "mip_node_count", None) is None else float(result.mip_node_count),
        )

    def solve_gurobi(
        self,
        time_limit: float,
        mip_gap: float,
        warm_start: dict[str, float] | None,
        log_file: Path,
        mip_focus: int,
        threads: int,
    ) -> SolverResult:
        try:
            import gurobipy as gp
            from gurobipy import GRB
        except ImportError as exc:
            raise RuntimeError("未安装 gurobipy；请在 PyCharm 当前解释器中安装后重试") from exc

        matrix = self.matrix()
        lower = np.asarray(self.constraint_lower)
        upper = np.asarray(self.constraint_upper)
        integer = np.asarray(self.integer)

        model = gp.Model("q1_crop_plan")
        model.Params.TimeLimit = float(time_limit)
        model.Params.MIPGap = float(mip_gap)
        model.Params.Presolve = 2
        model.Params.MIPFocus = int(mip_focus)
        model.Params.Symmetry = 2
        model.Params.Seed = 2024
        model.Params.Threads = int(threads)
        model.Params.LogFile = str(log_file)

        variables = model.addMVar(
            len(self.names),
            lb=np.asarray(self.lower),
            ub=np.asarray(self.upper),
            vtype=np.where(integer == 1, GRB.BINARY, GRB.CONTINUOUS),
            name="v",
        )
        model.setObjective(np.asarray(self.objective) @ variables, GRB.MINIMIZE)

        equal = np.flatnonzero(np.isfinite(lower) & np.isfinite(upper) & (np.abs(lower - upper) <= 1e-10))
        only_upper = np.flatnonzero(~np.isfinite(lower) & np.isfinite(upper))
        only_lower = np.flatnonzero(np.isfinite(lower) & ~np.isfinite(upper))
        ranged = np.flatnonzero(np.isfinite(lower) & np.isfinite(upper) & (np.abs(lower - upper) > 1e-10))
        if equal.size:
            model.addMConstr(matrix[equal], variables, np.full(equal.size, GRB.EQUAL), lower[equal])
        if only_upper.size:
            model.addMConstr(matrix[only_upper], variables, np.full(only_upper.size, GRB.LESS_EQUAL), upper[only_upper])
        if only_lower.size:
            model.addMConstr(matrix[only_lower], variables, np.full(only_lower.size, GRB.GREATER_EQUAL), lower[only_lower])
        if ranged.size:
            model.addMConstr(matrix[ranged], variables, np.full(ranged.size, GRB.GREATER_EQUAL), lower[ranged])
            model.addMConstr(matrix[ranged], variables, np.full(ranged.size, GRB.LESS_EQUAL), upper[ranged])

        if warm_start:
            starts = np.full(len(self.names), GRB.UNDEFINED)
            name_to_index = {name: index for index, name in enumerate(self.names)}
            used = 0
            for name, value in warm_start.items():
                index = name_to_index.get(name)
                if index is not None:
                    starts[index] = float(value)
                    used += 1
            variables.Start = starts
            print(f"Gurobi 热启动：已提供 {used:,} 个0-1变量取值")

        model.optimize()
        has_solution = model.SolCount > 0
        if model.Status == GRB.OPTIMAL:
            status_text = (
                "已严格证明全局最优"
                if has_solution and model.MIPGap <= 1e-9
                else f"已达到设定的相对最优间隙 {mip_gap:.4%}"
            )
        else:
            status_text = {
                GRB.TIME_LIMIT: "达到时间上限，返回当前最好可行解",
                GRB.INTERRUPTED: "求解被中断",
                GRB.INFEASIBLE: "模型不可行",
                GRB.INF_OR_UNBD: "模型不可行或无界",
                GRB.UNBOUNDED: "模型无界",
            }.get(model.Status, f"Gurobi 状态码 {model.Status}")
        return SolverResult(
            x=np.asarray(variables.X) if has_solution else None,
            fun=float(model.ObjVal) if has_solution else None,
            success=model.Status == GRB.OPTIMAL,
            status=int(model.Status),
            message=status_text,
            solver_name=f"Gurobi {gp.gurobi.version()[0]}.{gp.gurobi.version()[1]}（分支切割）",
            mip_gap=float(model.MIPGap) if has_solution else None,
            mip_dual_bound=float(model.ObjBound) if has_solution else None,
            runtime_seconds=float(model.Runtime),
            node_count=float(model.NodeCount),
            solution_count=int(model.SolCount),
        )


class Q1Model:
    def __init__(self, case_number: int, max_crops_override: int | None = None) -> None:
        self.case_number = case_number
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
        self.allowed_by_land_type = defaultdict(list)
        for row in self.allowed.itertuples(index=False):
            self.allowed_by_land_type[(row.land_type, row.season)].append(int(row.crop_id))
        self.max_crops = {
            (row.land_type, row.season): int(row.max_crops_per_plot_season)
            for row in self.allowed.drop_duplicates(["land_type", "season"]).itertuples(index=False)
        }
        if max_crops_override is not None:
            if max_crops_override < 1:
                raise ValueError("max_crops_override 必须为正整数")
            self.max_crops = {
                key: min(value, max_crops_override)
                for key, value in self.max_crops.items()
            }
        self.demand_info = {
            (int(row.crop_id), row.season): float(row.model_demand_jin)
            for row in self.demand.itertuples(index=False)
        }
        self.bean_ids = {int(row.crop_id) for row in self.crop.itertuples(index=False) if int(row.is_bean) == 1}
        self.last_crop_ids = defaultdict(set)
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
        self.u: dict[tuple[str, int, str, int], int] = {}
        self.rice_mode: dict[tuple[str, int], int] = {}
        self.combinations: list[tuple[str, int, str, int]] = []
        self._build()
        self.profit_objective = np.asarray(self.model.objective, dtype=float).copy()
        self.optimization_stage = "profit"
        self.dispersion_delta: float | None = None
        self.baseline_profit: float | None = None
        self.profit_floor: float | None = None
        self.management_cap: int | None = None

    def _build(self) -> None:
        self._create_variables_and_objective()
        self._add_linking_and_sales_constraints()
        self._add_land_use_constraints()
        self._add_rotation_constraints()
        self._add_bean_constraints()
        self._add_demand_constraints()

    def _create_variables_and_objective(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            land_type = land_row.land_type
            area = float(land_row.area_mu)
            for season in ["单季", "第一季", "第二季"]:
                for crop_id in self.allowed_by_land_type.get((land_type, season), []):
                    param = self.param_info[(crop_id, land_type, season)]
                    yield_per_mu = float(param["yield_jin_per_mu"])
                    price = float(param["price_mid_yuan_per_jin"])
                    cost = float(param["cost_yuan_per_mu"])
                    for year in YEARS:
                        item = (land_id, crop_id, season, year)
                        x = self.model.add_variable(f"x[{land_id},{crop_id},{season},{year}]", 0, area)
                        y = self.model.add_variable(f"y[{land_id},{crop_id},{season},{year}]", 0, 1, integer=True)
                        u = self.model.add_variable(f"u[{land_id},{crop_id},{season},{year}]", 0, yield_per_mu * area)
                        self.x[item], self.y[item], self.u[item] = x, y, u
                        self.combinations.append(item)
                        if self.case_number == 1:
                            self.model.set_objective(x, cost)
                            self.model.set_objective(u, -price)
                        else:
                            self.model.set_objective(x, cost - 0.5 * price * yield_per_mu)
                            self.model.set_objective(u, -0.5 * price)
            if land_type == "水浇地":
                for year in YEARS:
                    self.rice_mode[(land_id, year)] = self.model.add_variable(
                        f"rice_mode[{land_id},{year}]", 0, 1, integer=True
                    )

    def _add_linking_and_sales_constraints(self) -> None:
        for land_id, crop_id, season, year in self.combinations:
            area = float(self.land_info[land_id]["area_mu"])
            minimum = max(self.min_abs, self.min_ratio * area)
            x = self.x[(land_id, crop_id, season, year)]
            y = self.y[(land_id, crop_id, season, year)]
            u = self.u[(land_id, crop_id, season, year)]
            land_type = self.land_info[land_id]["land_type"]
            yield_per_mu = float(self.param_info[(crop_id, land_type, season)]["yield_jin_per_mu"])
            self.model.add_constraint({x: 1, y: -area}, upper=0, name="area_upper_link")
            self.model.add_constraint({x: -1, y: minimum}, upper=0, name="area_lower_link")
            self.model.add_constraint({u: 1, x: -yield_per_mu}, upper=0, name="normal_sales_le_output")

    def _variables_in_group(self, land_id: str, season: str, year: int, variable_map):
        land_type = self.land_info[land_id]["land_type"]
        return [
            variable_map[(land_id, crop_id, season, year)]
            for crop_id in self.allowed_by_land_type.get((land_type, season), [])
        ]

    def _add_fixed_group(self, land_id: str, season: str, year: int, area: float) -> None:
        x_group = self._variables_in_group(land_id, season, year, self.x)
        y_group = self._variables_in_group(land_id, season, year, self.y)
        self.model.add_constraint({index: 1 for index in x_group}, lower=area, upper=area, name="must_fill")
        maximum = self.max_crops[(self.land_info[land_id]["land_type"], season)]
        self.model.add_constraint({index: 1 for index in y_group}, upper=maximum, name="max_crops")

    def _add_land_use_constraints(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            land_type = land_row.land_type
            area = float(land_row.area_mu)
            for year in YEARS:
                if land_type in {"平旱地", "梯田", "山坡地"}:
                    self._add_fixed_group(land_id, "单季", year, area)
                elif land_type == "普通大棚":
                    self._add_fixed_group(land_id, "第一季", year, area)
                    self._add_fixed_group(land_id, "第二季", year, area)
                elif land_type == "智慧大棚":
                    self._add_fixed_group(land_id, "第一季", year, area)
                    self._add_fixed_group(land_id, "第二季", year, area)
                elif land_type == "水浇地":
                    r = self.rice_mode[(land_id, year)]
                    rice_x = self._variables_in_group(land_id, "单季", year, self.x)
                    first_x = self._variables_in_group(land_id, "第一季", year, self.x)
                    second_x = self._variables_in_group(land_id, "第二季", year, self.x)
                    rice_coefficients = {i: 1 for i in rice_x}
                    first_coefficients = {i: 1 for i in first_x}
                    second_coefficients = {i: 1 for i in second_x}
                    rice_coefficients[r] = -area
                    first_coefficients[r] = area
                    second_coefficients[r] = area
                    self.model.add_constraint(rice_coefficients, lower=0, upper=0, name="water_rice_mode")
                    self.model.add_constraint(first_coefficients, lower=area, upper=area, name="water_first_mode")
                    self.model.add_constraint(second_coefficients, lower=area, upper=area, name="water_second_mode")
                    for season in ["单季", "第一季", "第二季"]:
                        y_group = self._variables_in_group(land_id, season, year, self.y)
                        self.model.add_constraint(
                            {i: 1 for i in y_group},
                            upper=self.max_crops[(land_type, season)],
                            name="water_max_crops",
                        )

    def _add_rotation_constraints(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            land_type = land_row.land_type
            if land_type in {"平旱地", "梯田", "山坡地"}:
                for crop_id in self.allowed_by_land_type[(land_type, "单季")]:
                    if crop_id in self.last_crop_ids[land_id]:
                        self.model.upper[self.y[(land_id, crop_id, "单季", 2024)]] = 0
                    for year in YEARS[:-1]:
                        self.model.add_constraint(
                            {self.y[(land_id, crop_id, "单季", year)]: 1,
                             self.y[(land_id, crop_id, "单季", year + 1)]: 1},
                            upper=1,
                            name="strict_rotation_single",
                        )
            elif land_type == "智慧大棚":
                for crop_id in self.allowed_by_land_type[(land_type, "第一季")]:
                    if crop_id in self.last_crop_ids[land_id]:
                        self.model.upper[self.y[(land_id, crop_id, "第一季", 2024)]] = 0
                    for year in YEARS:
                        self.model.add_constraint(
                            {self.y[(land_id, crop_id, "第一季", year)]: 1,
                             self.y[(land_id, crop_id, "第二季", year)]: 1},
                            upper=1,
                            name="strict_rotation_smart_within_year",
                        )
                    for year in YEARS[:-1]:
                        self.model.add_constraint(
                            {self.y[(land_id, crop_id, "第二季", year)]: 1,
                             self.y[(land_id, crop_id, "第一季", year + 1)]: 1},
                            upper=1,
                            name="strict_rotation_smart_cross_year",
                        )
            elif land_type == "水浇地":
                if 16 in self.last_crop_ids[land_id]:
                    self.model.upper[self.rice_mode[(land_id, 2024)]] = 0
                for year in YEARS[:-1]:
                    self.model.add_constraint(
                        {self.rice_mode[(land_id, year)]: 1, self.rice_mode[(land_id, year + 1)]: 1},
                        upper=1,
                        name="strict_rotation_rice",
                    )
            # 普通大棚相邻实际季的作物集合互不重叠，适宜性已自动排除重茬。

    def _add_bean_constraints(self) -> None:
        for land_row in self.land.itertuples(index=False):
            land_id = land_row.land_id
            area = float(land_row.area_mu)

            first_window = defaultdict(float)
            for item, index in self.x.items():
                i, crop_id, _season, year = item
                if i == land_id and crop_id in self.bean_ids and year in {2024, 2025}:
                    first_window[index] += 1
            self.model.add_constraint(
                dict(first_window),
                lower=area - self.bean_2023[land_id],
                name="bean_window_2023_2025",
            )

            for start in range(2024, 2029):
                coefficients = defaultdict(float)
                for item, index in self.x.items():
                    i, crop_id, _season, year = item
                    if i == land_id and crop_id in self.bean_ids and start <= year <= start + 2:
                        coefficients[index] += 1
                self.model.add_constraint(dict(coefficients), lower=area, name=f"bean_window_{start}_{start+2}")

    def _add_demand_constraints(self) -> None:
        for year in YEARS:
            for (crop_id, season), demand in self.demand_info.items():
                coefficients = {
                    index: 1
                    for (_land_id, item_crop, item_season, item_year), index in self.u.items()
                    if item_crop == crop_id and item_season == season and item_year == year
                }
                self.model.add_constraint(coefficients, upper=demand, name="seasonal_demand")

    def binary_warm_start(self) -> dict[str, float] | None:
        """从上一版 JSON 读取可行种植结构，仅给0-1变量热启动。

        连续面积和销售量交给 Gurobi 自动补全，避免 JSON 小数舍入造成等式误差。
        """
        path = OUTPUT_DIR / f"q1_case{self.case_number}.json"
        if not path.exists():
            return None
        try:
            previous = json.loads(path.read_text(encoding="utf-8"))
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

    def configure_dispersion_minimization(self, delta: float) -> None:
        """二阶段优化：保留至少 (1-delta) 的基准利润，再最小化种植地块次数。"""
        if not 0 <= delta < 1:
            raise ValueError("dispersion delta 必须满足 0 <= delta < 1")
        path = OUTPUT_DIR / f"q1_case{self.case_number}.json"
        if not path.exists():
            raise FileNotFoundError(
                f"缺少小问{self.case_number}的利润基准 JSON；请先使用 --profit-only 求解利润模型"
            )
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("optimization_stage") == "dispersion":
            baseline_value = previous.get("baseline_profit_yuan")
            if baseline_value is None:
                raise ValueError(
                    f"小问{self.case_number}的第二阶段结果缺少原始利润基准，"
                    "请先使用 --profit-only 求解利润模型"
                )
            baseline = float(baseline_value)
        else:
            baseline = float(previous["objective_profit_yuan"])
        floor = (1.0 - delta) * baseline

        profit_coefficients = {
            index: float(coefficient)
            for index, coefficient in enumerate(self.profit_objective)
            if abs(coefficient) > 1e-12
        }
        # 原目标为“最小化负利润”，故利润不低于 floor 等价于 c^T v <= -floor。
        self.model.add_constraint(
            profit_coefficients,
            upper=-floor,
            name="profit_retention_for_dispersion",
        )
        self.model.objective = [0.0] * len(self.model.names)
        for index in self.y.values():
            self.model.objective[index] = 1.0

        self.optimization_stage = "dispersion"
        self.dispersion_delta = float(delta)
        self.baseline_profit = baseline
        self.profit_floor = floor

    def configure_management_cap_feasibility(self, cap: int) -> None:
        """检验给定利润下限下，管理单元数不超过 cap 是否可行。

        这是一个常数目标的 MIP：找到任意满足“利润保留 + 单元数上限”的
        方案即可。若 Gurobi 证明模型不可行，则该 cap 可被严格排除。
        """
        if self.optimization_stage != "dispersion":
            raise RuntimeError("管理单元数上限检验必须在配置第二阶段利润下限后执行")
        if cap < 1:
            raise ValueError("management_cap 必须为正整数")
        self.model.add_constraint(
            {index: 1.0 for index in self.y.values()},
            upper=float(cap),
            name="management_unit_cap",
        )
        self.model.objective = [0.0] * len(self.model.names)
        self.optimization_stage = "management_cap_feasibility"
        self.management_cap = int(cap)

    def solve(
        self,
        time_limit: float,
        mip_gap: float,
        solver: str,
        use_warm_start: bool,
        mip_focus: int,
        threads: int,
    ) -> SolverResult:
        if solver == "highs":
            return self.model.solve_highs(time_limit, mip_gap)
        return self.model.solve_gurobi(
            time_limit=time_limit,
            mip_gap=mip_gap,
            warm_start=self.binary_warm_start() if use_warm_start else None,
            log_file=OUTPUT_DIR / f"gurobi_case{self.case_number}.log",
            mip_focus=mip_focus,
            threads=threads,
        )

    def extract(self, result) -> dict:
        if result.x is None:
            raise RuntimeError(f"小问{self.case_number}未得到可行解：{result.message}")
        solution = result.x
        plan = []
        sales_bucket = defaultdict(lambda: {"production": 0.0, "normal": 0.0, "cost": 0.0, "revenue": 0.0})

        for land_id, crop_id, season, year in self.combinations:
            x_value = max(0.0, solution[self.x[(land_id, crop_id, season, year)]])
            u_value = max(0.0, solution[self.u[(land_id, crop_id, season, year)]])
            if x_value <= 1e-5:
                continue
            land_type = self.land_info[land_id]["land_type"]
            param = self.param_info[(crop_id, land_type, season)]
            production = float(param["yield_jin_per_mu"]) * x_value
            cost = float(param["cost_yuan_per_mu"]) * x_value
            price = float(param["price_mid_yuan_per_jin"])
            surplus = max(0.0, production - u_value)
            revenue = price * u_value + (0.0 if self.case_number == 1 else 0.5 * price * surplus)
            plan.append({
                "year": year,
                "season": season,
                "land_id": land_id,
                "land_type": land_type,
                "crop_id": crop_id,
                "crop_name": self.crop_info[crop_id]["crop_name"],
                "area_mu": round(x_value, 6),
            })
            bucket = sales_bucket[(year, crop_id, season)]
            bucket["production"] += production
            bucket["normal"] += u_value
            bucket["cost"] += cost
            bucket["revenue"] += revenue

        sales = []
        annual = defaultdict(lambda: {"production_jin": 0.0, "normal_sales_jin": 0.0, "surplus_jin": 0.0, "revenue_yuan": 0.0, "cost_yuan": 0.0, "profit_yuan": 0.0})
        for (year, crop_id, season), values in sorted(sales_bucket.items()):
            surplus = max(0.0, values["production"] - values["normal"])
            row = {
                "year": year,
                "crop_id": crop_id,
                "crop_name": self.crop_info[crop_id]["crop_name"],
                "season": season,
                "demand_jin": self.demand_info[(crop_id, season)],
                "production_jin": round(values["production"], 4),
                "normal_sales_jin": round(values["normal"], 4),
                "surplus_jin": round(surplus, 4),
                "surplus_treatment": "滞销" if self.case_number == 1 else "按正常价格的50%销售",
                "revenue_yuan": round(values["revenue"], 4),
                "cost_yuan": round(values["cost"], 4),
                "profit_yuan": round(values["revenue"] - values["cost"], 4),
            }
            sales.append(row)
            summary = annual[year]
            for name in ["production_jin", "normal_sales_jin", "surplus_jin", "revenue_yuan", "cost_yuan", "profit_yuan"]:
                summary[name] += row[name]

        annual_rows = [{"year": year, **{name: round(value, 4) for name, value in annual[year].items()}} for year in YEARS]
        validation = self.validate(solution, plan, sales)
        profit_value = -float(self.profit_objective @ solution)
        dispersion_counts = defaultdict(int)
        for row in plan:
            dispersion_counts[(row["year"], row["season"], row["crop_id"], row["crop_name"])] += 1
        maximum_dispersion = max(dispersion_counts.values(), default=0)
        maximum_items = [
            {
                "year": year,
                "season": season,
                "crop_id": crop_id,
                "crop_name": crop_name,
                "plot_count": count,
            }
            for (year, season, crop_id, crop_name), count in dispersion_counts.items()
            if count == maximum_dispersion
        ]
        if self.optimization_stage in {"dispersion", "management_cap_feasibility"}:
            floor_slack = profit_value - float(self.profit_floor)
            validation["profit_floor_slack_yuan"] = round(floor_slack, 4)
            validation["profit_floor_check_pass"] = floor_slack >= -1e-3
            validation["all_basic_checks_pass"] = bool(
                validation["all_basic_checks_pass"] and validation["profit_floor_check_pass"]
            )
        return {
            "case_number": self.case_number,
            "case_name": "超过预期销售量的部分滞销" if self.case_number == 1 else "超过部分按正常价格的50%销售",
            "solver": result.solver_name,
            "success": bool(result.success),
            "status": int(result.status),
            "message": result.message,
            "optimization_stage": self.optimization_stage,
            "objective_profit_yuan": round(profit_value, 4),
            "baseline_profit_yuan": self.baseline_profit,
            "profit_floor_yuan": self.profit_floor,
            "dispersion_delta": self.dispersion_delta,
            "management_cap": self.management_cap,
            "profit_retention_ratio": (
                None if self.baseline_profit is None else profit_value / self.baseline_profit
            ),
            "plot_assignment_count": int(round(sum(solution[index] for index in self.y.values()))),
            "average_plots_per_crop_season_year": (
                0.0 if not dispersion_counts else sum(dispersion_counts.values()) / len(dispersion_counts)
            ),
            "maximum_plots_for_one_crop_season_year": maximum_dispersion,
            "maximum_dispersion_items": maximum_items,
            "mip_gap": (
                None
                if self.optimization_stage in {"dispersion", "management_cap_feasibility"}
                or result.mip_gap is None
                else float(result.mip_gap)
            ),
            "dispersion_mip_gap": (
                float(result.mip_gap)
                if self.optimization_stage == "dispersion" and result.mip_gap is not None
                else None
            ),
            "management_cap_mip_gap": (
                float(result.mip_gap)
                if self.optimization_stage == "management_cap_feasibility" and result.mip_gap is not None
                else None
            ),
            "best_bound_profit_yuan": (
                None
                if self.optimization_stage in {"dispersion", "management_cap_feasibility"}
                or result.mip_dual_bound is None
                else round(-float(result.mip_dual_bound), 4)
            ),
            "absolute_bound_gap_yuan": (
                None
                if self.optimization_stage in {"dispersion", "management_cap_feasibility"}
                or result.mip_dual_bound is None
                else round(-float(result.mip_dual_bound) + float(result.fun), 4)
            ),
            "dispersion_best_bound": (
                float(result.mip_dual_bound)
                if self.optimization_stage == "dispersion" and result.mip_dual_bound is not None
                else None
            ),
            "management_cap_feasibility": (
                "feasible" if self.optimization_stage == "management_cap_feasibility" else None
            ),
            "runtime_seconds": result.runtime_seconds,
            "node_count": result.node_count,
            "solution_count": result.solution_count,
            "plan": sorted(plan, key=lambda row: (row["year"], row["season"], row["land_id"], row["crop_id"])),
            "sales": sales,
            "annual_summary": annual_rows,
            "validation": validation,
        }

    def validate(self, solution: np.ndarray, plan: list[dict], sales: list[dict]) -> dict:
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
                    area_error = max(area_error, abs(area_by_group[(land_row.land_id, year, season)] - land_row.area_mu))
                    maximum = self.max_crops[(land_row.land_type, season)]
                    max_crop_excess = max(max_crop_excess, crop_count[(land_row.land_id, year, season)] - maximum)

        demand_excess = max(
            [row["normal_sales_jin"] - row["demand_jin"] for row in sales] + [0]
        )
        sales_closure = max(
            [abs(row["production_jin"] - row["normal_sales_jin"] - row["surplus_jin"]) for row in sales] + [0]
        )

        rotation_violations = 0
        for land_row in self.land.itertuples(index=False):
            land_id, land_type = land_row.land_id, land_row.land_type
            if land_type in {"平旱地", "梯田", "山坡地"}:
                for crop_id in self.allowed_by_land_type[(land_type, "单季")]:
                    values = [solution[self.y[(land_id, crop_id, "单季", year)]] > 0.5 for year in YEARS]
                    rotation_violations += int(crop_id in self.last_crop_ids[land_id] and values[0])
                    rotation_violations += sum(int(values[i] and values[i + 1]) for i in range(len(values) - 1))
            elif land_type == "智慧大棚":
                for crop_id in self.allowed_by_land_type[(land_type, "第一季")]:
                    first = [solution[self.y[(land_id, crop_id, "第一季", year)]] > 0.5 for year in YEARS]
                    second = [solution[self.y[(land_id, crop_id, "第二季", year)]] > 0.5 for year in YEARS]
                    rotation_violations += int(crop_id in self.last_crop_ids[land_id] and first[0])
                    rotation_violations += sum(int(first[i] and second[i]) for i in range(len(YEARS)))
                    rotation_violations += sum(int(second[i] and first[i + 1]) for i in range(len(YEARS) - 1))
            elif land_type == "水浇地":
                rice = [solution[self.rice_mode[(land_id, year)]] > 0.5 for year in YEARS]
                rotation_violations += int(16 in self.last_crop_ids[land_id] and rice[0])
                rotation_violations += sum(int(rice[i] and rice[i + 1]) for i in range(len(rice) - 1))

        min_bean_slack = np.inf
        for land_row in self.land.itertuples(index=False):
            land_id, area = land_row.land_id, float(land_row.area_mu)
            first_total = self.bean_2023[land_id]
            for (i, crop_id, _season, year), index in self.x.items():
                if i == land_id and crop_id in self.bean_ids and year in {2024, 2025}:
                    first_total += solution[index]
            min_bean_slack = min(min_bean_slack, first_total - area)
            for start in range(2024, 2029):
                total = sum(
                    solution[index]
                    for (i, crop_id, _season, year), index in self.x.items()
                    if i == land_id and crop_id in self.bean_ids and start <= year <= start + 2
                )
                min_bean_slack = min(min_bean_slack, total - area)

        checks_pass = (
            area_error <= 1e-4
            and max_crop_excess <= 0
            and min_area_violation <= 1e-4
            and demand_excess <= 1e-4
            and sales_closure <= 1e-4
            and rotation_violations == 0
            and min_bean_slack >= -1e-4
        )
        return {
            "max_active_area_error_mu": round(max(0.0, area_error), 8),
            "max_crop_count_excess": int(max_crop_excess),
            "max_min_area_violation_mu": round(max(0.0, min_area_violation), 8),
            "max_demand_excess_jin": round(max(0.0, demand_excess), 8),
            "max_sales_closure_error_jin": round(max(0.0, sales_closure), 8),
            "strict_rotation_violation_count": int(rotation_violations),
            "minimum_bean_window_slack_mu": round(float(min_bean_slack), 8),
            "all_basic_checks_pass": bool(checks_pass),
        }


def solve_case(
    case_number: int,
    time_limit: float,
    mip_gap: float,
    solver: str,
    use_warm_start: bool,
    mip_focus: int,
    threads: int,
    dispersion_delta: float | None,
    management_cap: int | None,
    max_crops_override: int | None,
) -> Path:
    print(f"\n========== 求解第一问小问{case_number} ==========")
    model = Q1Model(case_number, max_crops_override=max_crops_override)
    if dispersion_delta is not None:
        model.configure_dispersion_minimization(dispersion_delta)
        print(
            f"二阶段分散度优化：基准利润 {model.baseline_profit:,.2f} 元；"
            f"利润下限 {model.profit_floor:,.2f} 元；delta={dispersion_delta:.2%}"
        )
    if management_cap is not None:
        model.configure_management_cap_feasibility(management_cap)
        print(f"管理单元数可行性检验：要求不超过 {management_cap} 个单元")
    print(f"变量数：{len(model.model.names):,}；约束数：{len(model.model.constraint_lower):,}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result = model.solve(
        time_limit=time_limit,
        mip_gap=mip_gap,
        solver=solver,
        use_warm_start=use_warm_start,
        mip_focus=mip_focus,
        threads=threads,
    )
    if result.x is None:
        if model.optimization_stage != "management_cap_feasibility":
            raise RuntimeError(f"小问{case_number}未得到可行解：{result.message}")
        feasibility = "infeasible_proven" if result.status == 3 else "undetermined"
        output = {
            "case_number": case_number,
            "case_name": "超过预期销售量的部分滞销" if case_number == 1 else "超过部分按正常价格的50%销售",
            "solver": result.solver_name,
            "success": bool(result.success),
            "status": int(result.status),
            "message": result.message,
            "optimization_stage": model.optimization_stage,
            "management_cap": model.management_cap,
            "management_cap_feasibility": feasibility,
            "baseline_profit_yuan": model.baseline_profit,
            "profit_floor_yuan": model.profit_floor,
            "dispersion_delta": model.dispersion_delta,
            "runtime_seconds": result.runtime_seconds,
            "node_count": result.node_count,
            "solution_count": result.solution_count,
        }
    else:
        output = model.extract(result)
    output_path = OUTPUT_DIR / f"q1_case{case_number}.json"
    output_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    if result.x is None:
        print(f"管理单元数上限检验结论：{output['management_cap_feasibility']}")
        print(f"求解状态：{output['message']}")
        print(f"明细输出：{output_path}")
        return output_path

    print(f"小问{case_number}总利润：{output['objective_profit_yuan']:,.2f} 元")
    if output["optimization_stage"] == "dispersion":
        print(
            f"地块启用次数：{output['plot_assignment_count']:,}；"
            f"分散度目标 MIP gap：{output['dispersion_mip_gap']:.6%}；"
            f"利润保留率：{output['profit_retention_ratio']:.6%}"
        )
    elif output["optimization_stage"] == "management_cap_feasibility":
        print(
            f"管理单元数：{output['plot_assignment_count']:,}；"
            f"上限：{output['management_cap']:,}；"
            f"可行性：{output['management_cap_feasibility']}；"
            f"利润保留率：{output['profit_retention_ratio']:.6%}"
        )
    elif output["best_bound_profit_yuan"] is not None:
        print(f"利润上界：{output['best_bound_profit_yuan']:,.2f} 元；MIP gap：{output['mip_gap']:.6%}")
    print(f"求解状态：{output['message']}")
    print(f"基础校验：{output['validation']['all_basic_checks_pass']}")
    print(f"明细输出：{output_path}")
    return output_path


def main() -> None:
    global OUTPUT_DIR
    parser = argparse.ArgumentParser(description="求解2024年C题第一问的两个销售情形")
    parser.add_argument("--case", choices=["1", "2", "both"], default="both")
    parser.add_argument("--solver", choices=["gurobi", "highs"], default="gurobi")
    parser.add_argument("--time-limit", type=float, default=900.0, help="每个小问的最长求解秒数")
    parser.add_argument("--mip-gap", type=float, default=0.001, help="允许的相对最优间隙；默认 0.1%%")
    parser.add_argument("--no-warm-start", action="store_true", help="不读取已有JSON作为Gurobi热启动")
    parser.add_argument("--mip-focus", type=int, choices=[0, 1, 2, 3], default=3, help="Gurobi求解重点；3侧重压低界")
    parser.add_argument("--threads", type=int, default=0, help="Gurobi线程数；0表示自动")
    parser.add_argument("--dispersion-delta", type=float, default=0.01, help="利润最大允许损失比例；默认 1%%")
    parser.add_argument("--profit-only", action="store_true", help="仅求最大利润，不进行二阶段分散度优化")
    parser.add_argument(
        "--management-cap",
        type=int,
        help="在利润保留下检验管理单元数不超过该值是否可行；需配合二阶段求解使用",
    )
    parser.add_argument("--max-crops", type=int, choices=[1, 2, 3], help="覆盖每地块每季最大作物种数；水浇地题面单作季仍保持1")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="JSON 与求解日志输出目录")
    args = parser.parse_args()

    OUTPUT_DIR = args.output_dir

    if not INPUT.exists():
        raise FileNotFoundError(f"缺少预处理工作簿：{INPUT}；请先运行 q1_workbook.mjs prepare")
    cases = [1, 2] if args.case == "both" else [int(args.case)]
    if args.management_cap is not None and args.profit_only:
        parser.error("--management-cap 不能与 --profit-only 同时使用")
    for case_number in cases:
        solve_case(
            case_number,
            args.time_limit,
            args.mip_gap,
            args.solver,
            not args.no_warm_start,
            args.mip_focus,
            args.threads,
            None if args.profit_only else args.dispersion_delta,
            args.management_cap,
            args.max_crops,
        )


if __name__ == "__main__":
    main()
