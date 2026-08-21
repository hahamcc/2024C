from pathlib import Path
import re
import zipfile

import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table, TableStyleInfo


ROOT = Path(__file__).parent
OUTPUT = ROOT / "C题_预处理数据表.xlsx"


def clean_text(series):
    return series.astype(str).str.strip().replace({"nan": pd.NA})


def read_inputs():
    lands = pd.read_excel(ROOT / "附件1.xlsx", sheet_name="乡村的现有耕地")
    lands = lands[["地块名称", "地块类型", "地块面积/亩"]].dropna(subset=["地块名称"]).copy()
    lands["地块名称"] = clean_text(lands["地块名称"])
    lands["地块类型"] = clean_text(lands["地块类型"])
    lands["地块面积/亩"] = pd.to_numeric(lands["地块面积/亩"])

    crops = pd.read_excel(ROOT / "附件1.xlsx", sheet_name="乡村种植的农作物")
    crops["作物编号"] = pd.to_numeric(crops["作物编号"], errors="coerce")
    crops = crops.dropna(subset=["作物编号"]).copy()
    crops["作物编号"] = crops["作物编号"].astype(int)
    crops["作物名称"] = clean_text(crops["作物名称"])
    crops["作物类型"] = clean_text(crops["作物类型"])
    crops = crops[["作物编号", "作物名称", "作物类型"]]

    history = pd.read_excel(ROOT / "附件2.xlsx", sheet_name="2023年的农作物种植情况")
    history["种植地块"] = history["种植地块"].ffill()
    history["作物编号"] = pd.to_numeric(history["作物编号"], errors="coerce")
    history = history.dropna(subset=["作物编号"]).copy()
    history["作物编号"] = history["作物编号"].astype(int)
    history["种植地块"] = clean_text(history["种植地块"])
    history["作物名称"] = clean_text(history["作物名称"])
    history["作物类型"] = clean_text(history["作物类型"])
    history["种植季次"] = clean_text(history["种植季次"])
    history["种植面积/亩"] = pd.to_numeric(history["种植面积/亩"])
    history = history.merge(lands, left_on="种植地块", right_on="地块名称", how="left", validate="many_to_one")

    params = pd.read_excel(ROOT / "附件2.xlsx", sheet_name="2023年统计的相关数据")
    params["作物编号"] = pd.to_numeric(params["作物编号"], errors="coerce")
    params = params.dropna(subset=["作物编号"]).copy()
    params["作物编号"] = params["作物编号"].astype(int)
    for col in ["作物名称", "地块类型", "种植季次", "销售单价/(元/斤)"]:
        params[col] = clean_text(params[col])
    params["亩产量/斤"] = pd.to_numeric(params["亩产量/斤"])
    params["种植成本/(元/亩)"] = pd.to_numeric(params["种植成本/(元/亩)"])
    price = params["销售单价/(元/斤)"].str.extract(r"(?P<low>\d+\.?\d*)-(?P<high>\d+\.?\d*)").astype(float)
    params["price_low"] = price["low"]
    params["price_high"] = price["high"]

    copied = params.loc[
        (params["地块类型"] == "普通大棚") & (params["种植季次"] == "第一季")
    ].copy()
    copied["地块类型"] = "智慧大棚"
    copied["parameter_source"] = "按附件2注释继承普通大棚第一季"
    params["parameter_source"] = "附件2统计表"
    params = pd.concat([params, copied], ignore_index=True)
    return lands, crops, history, params


def build_allowed(crops):
    rows = []
    crops_by_id = crops.set_index("作物编号")

    def add(land_type, season, ids, max_crops, basis):
        for crop_id in ids:
            rows.append(
                {
                    "crop_id": crop_id,
                    "crop_name": crops_by_id.at[crop_id, "作物名称"],
                    "land_type": land_type,
                    "season": season,
                    "is_allowed": 1,
                    "max_crops_per_plot_season": max_crops,
                    "must_fill": 1,
                    "rule_basis": basis,
                }
            )

    for land_type, max_crops in [("平旱地", 2), ("梯田", 2), ("山坡地", 1)]:
        add(land_type, "单季", range(1, 16), max_crops, "题面适宜性 + 团队混种政策")
    add("水浇地", "单季", [16], 1, "题面：水稻单季模式")
    add("水浇地", "第一季", range(17, 35), 2, "题面适宜性 + 团队混种政策")
    add("水浇地", "第二季", range(35, 38), 1, "题面：第二季三选一")
    add("普通大棚", "第一季", range(17, 35), 2, "题面适宜性 + 团队混种政策")
    add("普通大棚", "第二季", range(38, 42), 2, "题面适宜性 + 团队混种政策")
    add("智慧大棚", "第一季", range(17, 35), 2, "题面适宜性 + 团队混种政策")
    add("智慧大棚", "第二季", range(17, 35), 2, "题面适宜性 + 团队混种政策")
    return pd.DataFrame(rows)


def build_tables():
    lands, crops, history, params = read_inputs()
    bean_ids = {1, 2, 3, 4, 5, 17, 18, 19}

    land = lands.rename(
        columns={"地块名称": "land_id", "地块类型": "land_type", "地块面积/亩": "area_mu"}
    ).copy()
    land["is_greenhouse"] = land["land_type"].isin(["普通大棚", "智慧大棚"]).astype(int)

    crop = crops.rename(columns={"作物编号": "crop_id", "作物名称": "crop_name", "作物类型": "crop_type"}).copy()
    crop["is_bean"] = crop["crop_id"].isin(bean_ids).astype(int)
    crop["crop_group"] = crop["crop_type"].map(
        lambda x: "fungi" if x == "食用菌" else "vegetable" if "蔬菜" in x else "grain"
    )

    crop_param = params.rename(
        columns={
            "作物编号": "crop_id",
            "作物名称": "crop_name",
            "地块类型": "land_type",
            "种植季次": "season",
            "亩产量/斤": "yield_jin_per_mu",
            "种植成本/(元/亩)": "cost_yuan_per_mu",
            "price_low": "price_low_yuan_per_jin",
            "price_high": "price_high_yuan_per_jin",
        }
    )[
        [
            "crop_id", "crop_name", "land_type", "season", "yield_jin_per_mu",
            "cost_yuan_per_mu", "price_low_yuan_per_jin", "price_high_yuan_per_jin", "parameter_source",
        ]
    ].copy()
    crop_param["price_mid_yuan_per_jin"] = None
    crop_param["revenue_mid_yuan_per_mu"] = None
    crop_param["margin_mid_yuan_per_mu"] = None

    history_2023 = history.rename(
        columns={
            "种植地块": "land_id", "作物编号": "crop_id", "作物名称": "crop_name",
            "作物类型": "crop_type", "种植面积/亩": "area_mu", "种植季次": "season",
            "地块类型": "land_type",
        }
    )[["land_id", "land_type", "crop_id", "crop_name", "crop_type", "season", "area_mu"]].copy()
    history_2023["is_bean"] = history_2023["crop_id"].isin(bean_ids).astype(int)
    history_2023["source"] = "附件2：2023年种植情况"

    allowed = build_allowed(crops)

    param_for_history = crop_param[
        ["crop_id", "land_type", "season", "yield_jin_per_mu"]
    ].copy()
    history_output = history_2023.merge(
        param_for_history, on=["crop_id", "land_type", "season"], how="left", validate="many_to_one"
    )
    history_output["output_jin"] = history_output["area_mu"] * history_output["yield_jin_per_mu"]

    last_season_rank = {"单季": 1, "第一季": 1, "第二季": 2}
    order = history_2023.assign(season_rank=history_2023["season"].map(last_season_rank)).sort_values(
        ["land_id", "season_rank"]
    )
    last_season_rank_by_land = order.groupby("land_id", as_index=False)["season_rank"].max()
    last_season_crops = order.merge(
        last_season_rank_by_land, on=["land_id", "season_rank"], how="inner", validate="many_to_one"
    )[["land_id", "land_type", "season", "crop_id", "crop_name", "area_mu", "is_bean", "source"]].copy()
    last_season_crops = last_season_crops.rename(columns={"season": "last_season_2023"})
    bean_area = history_2023.loc[history_2023["is_bean"] == 1].groupby("land_id", as_index=False)["area_mu"].sum()
    bean_area = bean_area.rename(columns={"area_mu": "bean_area_2023_mu"})
    initial_state = land.merge(bean_area, on="land_id", how="left")
    initial_state["bean_area_2023_mu"] = initial_state["bean_area_2023_mu"].fillna(0.0)
    initial_state["bean_coverage_proxy_2023_mu"] = initial_state[["area_mu", "bean_area_2023_mu"]].min(axis=1)
    initial_state["bean_area_needed_2024_2025_mu"] = (
        initial_state["area_mu"] - initial_state["bean_coverage_proxy_2023_mu"]
    )
    initial_state["bean_coverage_ratio_2023"] = (
        initial_state["bean_coverage_proxy_2023_mu"] / initial_state["area_mu"]
    )
    initial_state["has_any_bean_2023"] = (initial_state["bean_area_2023_mu"] > 0).astype(int)
    initial_state["years_without_bean_end_2023"] = (1 - initial_state["has_any_bean_2023"]).astype(int)
    initial_state["first_bean_window_deadline"] = "2025"
    initial_state = initial_state[
        [
            "land_id", "land_type", "area_mu", "bean_area_2023_mu", "bean_coverage_proxy_2023_mu",
            "bean_area_needed_2024_2025_mu", "bean_coverage_ratio_2023", "has_any_bean_2023",
            "years_without_bean_end_2023", "first_bean_window_deadline",
        ]
    ]

    seasonal = history_output.groupby(["crop_id", "crop_name", "season"], as_index=False).agg(
        demand_by_season_jin=("output_jin", "sum"), observed_in_2023=("output_jin", lambda x: 1)
    )
    demand_grid = allowed[["crop_id", "crop_name", "season"]].drop_duplicates()
    demand = demand_grid.merge(seasonal, on=["crop_id", "crop_name", "season"], how="left")
    demand["demand_by_season_jin"] = demand["demand_by_season_jin"].fillna(0.0)
    demand["observed_in_2023"] = demand["observed_in_2023"].fillna(0).astype(int)
    annual = history_output.groupby(["crop_id", "crop_name"], as_index=False)["output_jin"].sum()
    annual = annual.rename(columns={"output_jin": "demand_annual_jin"})
    demand = demand.merge(annual, on=["crop_id", "crop_name"], how="left")
    demand["demand_note"] = demand["observed_in_2023"].map(
        {1: "2023年该季有实际种植", 0: "无历史种植；不表示该季需求为零"}
    )

    settings = pd.DataFrame(
        [
            ["price_method", "economic", "price_method", "midpoint", "", "team_policy", "销售单价取区间中点"],
            ["sales_cap_main", "economic", "sales_cap_main", "annual_shared", "jin/year", "team_policy", "同作物各季共同占用年度销售容量"],
            ["sales_cap_scenario", "economic", "sales_cap_scenario", "seasonal_strict", "jin/season", "sensitivity", "严格季次销售上限，仅作敏感性情景"],
            ["no_fallow", "land_use", "must_fill", 1, "binary", "team_policy", "每个可种植季必须种满"],
            ["normal_min_fragment_abs", "management", "min_fragment_abs", 0.3, "mu", "team_policy", "普通地块最小分块面积绝对下限"],
            ["normal_min_fragment_ratio", "management", "min_fragment_ratio", 0.1, "ratio", "team_policy", "普通地块最小分块面积比例下限"],
            ["greenhouse_min_fragment", "management", "greenhouse_min_fragment", 0.3, "mu", "attachment_evidence", "大棚混种每种作物至少0.3亩"],
            ["flat_max_crops", "management", "max_crops_per_season", 2, "count", "team_policy", "平旱地同季至多两种作物"],
            ["terrace_max_crops", "management", "max_crops_per_season", 2, "count", "team_policy", "梯田同季至多两种作物"],
            ["slope_max_crops", "management", "max_crops_per_season", 1, "count", "team_policy", "山坡地同季只种一种作物"],
            ["bean_window_years", "rotation", "bean_window_years", 3, "year", "problem_rule", "任意连续三年累计豆类面积覆盖地块面积"],
        ],
        columns=["setting_id", "setting_group", "setting_name", "setting_value", "unit", "status", "description"],
    )

    validation = pd.DataFrame(
        [
            ["history_rows", "pass", len(history_2023), "2023种植记录行数"],
            ["history_parameter_match", "pass" if history_output["yield_jin_per_mu"].notna().all() else "fail", int(history_output["yield_jin_per_mu"].notna().sum()), "历史记录成功匹配亩产参数的行数"],
            ["allowed_rows", "pass", len(allowed), "作物—地类—季次适宜性组合数"],
            ["crop_parameter_rows", "pass", len(crop_param), "作物参数行数，含智慧大棚第一季继承行"],
            ["last_season_crop_rows", "pass", len(last_season_crops), "2023年每块地最后一个实际种植季的作物记录行数"],
            ["last_season_land_coverage", "pass" if last_season_crops["land_id"].nunique() == len(land) else "fail", last_season_crops["land_id"].nunique(), "末季作物集合覆盖的地块数"],
        ],
        columns=["check_name", "status", "value", "detail"],
    )

    readme = pd.DataFrame(
        [
            ["land", "地块基础表", "每行一个地块"],
            ["crop", "作物基础表", "每行一种作物"],
            ["crop_param", "作物参数表", "每行一个作物—地类—季次参数组合"],
            ["history_2023", "2023年历史种植表", "每行一次实际种植记录"],
            ["allowed", "适宜性与管理规则表", "每行一个允许的作物—地类—季次组合"],
            ["initial_state", "2024年前初始状态表", "每行一个地块的豆类面积覆盖状态"],
            ["last_season_crops", "2023年末季作物集合表", "每行一个地块末季的实际作物；混种地块可有多行"],
            ["demand_baseline", "销售基准表", "每行一个作物—季次，并保留年度需求"],
            ["management_settings", "团队管理设定表", "每行一项题面规则或团队设定"],
            ["validation", "生成校验表", "工作簿构建时的关键校验结果"],
        ],
        columns=["sheet_name", "purpose", "row_grain"],
    )

    return {
        "README": readme,
        "land": land,
        "crop": crop,
        "crop_param": crop_param,
        "history_2023": history_2023,
        "allowed": allowed,
        "initial_state": initial_state,
        "last_season_crops": last_season_crops,
        "demand_baseline": demand,
        "management_settings": settings,
        "validation": validation,
    }


NOTES = {
    "README": {
        "sheet_name": "工作表名称", "purpose": "工作表用途", "row_grain": "一行数据代表的对象或颗粒度",
    },
    "land": {
        "land_id": "地块编号", "land_type": "地块类型", "area_mu": "地块面积（亩）", "is_greenhouse": "是否为大棚：1=是，0=否",
    },
    "crop": {
        "crop_id": "作物编号", "crop_name": "作物名称", "crop_type": "附件中的作物类型", "is_bean": "是否豆类：1=是，0=否", "crop_group": "标准化大类：grain=粮食，vegetable=蔬菜，fungi=食用菌",
    },
    "crop_param": {
        "crop_id": "作物编号", "crop_name": "作物名称", "land_type": "地块类型", "season": "种植季次", "yield_jin_per_mu": "亩产量（斤/亩）", "cost_yuan_per_mu": "种植成本（元/亩）", "price_low_yuan_per_jin": "销售单价下限（元/斤）", "price_high_yuan_per_jin": "销售单价上限（元/斤）", "parameter_source": "参数来源说明", "price_mid_yuan_per_jin": "价格区间中点（元/斤）", "revenue_mid_yuan_per_mu": "按中点价格计算的亩收入（元/亩）", "margin_mid_yuan_per_mu": "按中点价格计算的亩利润（元/亩）",
    },
    "history_2023": {
        "land_id": "地块编号", "land_type": "地块类型", "crop_id": "作物编号", "crop_name": "作物名称", "crop_type": "作物类型", "season": "种植季次", "area_mu": "2023年种植面积（亩）", "is_bean": "是否豆类：1=是，0=否", "source": "数据来源",
    },
    "allowed": {
        "crop_id": "作物编号", "crop_name": "作物名称", "land_type": "地块类型", "season": "种植季次", "is_allowed": "是否允许种植：1=允许", "max_crops_per_plot_season": "该地类该季同一地块最多作物种类数", "must_fill": "是否必须种满：1=是", "rule_basis": "规则依据",
    },
    "initial_state": {
        "land_id": "地块编号", "land_type": "地块类型", "area_mu": "地块面积（亩）", "bean_area_2023_mu": "2023年豆类累计种植面积（亩）；跨季累计，供审计", "bean_coverage_proxy_2023_mu": "2023年豆类面积覆盖代理值（亩）=min(地块面积, 豆类累计面积)", "bean_area_needed_2024_2025_mu": "为满足2023—2025三年豆类面积覆盖，2024—2025年还需累计的豆类面积（亩）", "bean_coverage_ratio_2023": "2023年豆类面积覆盖代理比例", "has_any_bean_2023": "2023年是否出现过任意豆类：1=是，0=否；仅诊断", "years_without_bean_end_2023": "2023年底连续未出现豆类的年份数；仅诊断", "first_bean_window_deadline": "第一个三年豆类窗口的截止年份",
    },
    "last_season_crops": {
        "land_id": "地块编号", "land_type": "地块类型", "last_season_2023": "该地块2023年最后一个实际种植季", "crop_id": "末季作物编号", "crop_name": "末季作物名称", "area_mu": "该末季作物的种植面积（亩）", "is_bean": "是否豆类：1=是，0=否", "source": "数据来源",
    },
    "demand_baseline": {
        "crop_id": "作物编号", "crop_name": "作物名称", "season": "种植季次", "demand_by_season_jin": "2023年该作物该季的实际总产量（斤）", "observed_in_2023": "该作物该季是否有2023历史种植：1=是，0=否", "demand_annual_jin": "2023年该作物全年实际总产量（斤）", "demand_note": "季次销售基准说明",
    },
    "management_settings": {
        "setting_id": "设定编号", "setting_group": "设定所属模块", "setting_name": "设定名称", "setting_value": "设定值", "unit": "单位", "status": "性质：题面规则、团队设定或敏感性情景", "description": "中文解释",
    },
    "validation": {
        "check_name": "校验项目名称", "status": "校验状态：pass=通过，fail=失败", "value": "校验数值", "detail": "校验说明",
    },
}


def write_workbook(tables):
    wb = Workbook()
    wb.remove(wb.active)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    section_fill = PatternFill("solid", fgColor="D9EAF7")
    note_fill = PatternFill("solid", fgColor="FFF2CC")
    thin_font = Font(name="Microsoft YaHei", size=10)
    bold_font = Font(name="Microsoft YaHei", size=10, bold=True)
    side = Side(style="thin", color="B7B7B7")
    cell_border = Border(left=side, right=side, top=side, bottom=side)

    for sheet_name, df in tables.items():
        ws = wb.create_sheet(sheet_name)
        ws.sheet_view.showGridLines = True
        columns = list(df.columns)
        for col_idx, col in enumerate(columns, 1):
            cell = ws.cell(1, col_idx, col)
            cell.fill = header_fill
            cell.font = Font(name="Microsoft YaHei", size=10, bold=True, color="FFFFFF")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = cell_border
            cell.comment = Comment(NOTES[sheet_name].get(col, "字段说明见表尾。"), "OpenAI")

        for row_idx, row in enumerate(df.itertuples(index=False, name=None), 2):
            for col_idx, value in enumerate(row, 1):
                ws.cell(row_idx, col_idx, None if pd.isna(value) else value)

        if sheet_name == "crop_param":
            formula_start = 2
            for row_idx in range(formula_start, len(df) + formula_start):
                ws.cell(row_idx, 10, f"=ROUND((G{row_idx}+H{row_idx})/2,4)")
                ws.cell(row_idx, 11, f"=ROUND(E{row_idx}*J{row_idx},2)")
                ws.cell(row_idx, 12, f"=ROUND(K{row_idx}-F{row_idx},2)")

        last_data_row = len(df) + 1
        tab = Table(displayName=f"tbl_{sheet_name.replace('_', '')}", ref=f"A1:{chr(64 + len(columns))}{last_data_row}")
        tab.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(tab)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{chr(64 + len(columns))}{last_data_row}"

        note_title_row = last_data_row + 3
        ws.cell(note_title_row, 1, "英文列名")
        ws.cell(note_title_row, 2, "中文含义")
        for col_idx in range(1, 3):
            ws.cell(note_title_row, col_idx).fill = note_fill
            ws.cell(note_title_row, col_idx).font = bold_font
            ws.cell(note_title_row, col_idx).alignment = Alignment(horizontal="center", vertical="center")
            ws.cell(note_title_row, col_idx).border = cell_border
        for offset, col in enumerate(columns, 1):
            ws.cell(note_title_row + offset, 1, col)
            ws.cell(note_title_row + offset, 2, NOTES[sheet_name].get(col, "待补充"))
            ws.cell(note_title_row + offset, 1).font = thin_font
            ws.cell(note_title_row + offset, 2).font = thin_font
            ws.cell(note_title_row + offset, 1).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.cell(note_title_row + offset, 2).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            ws.cell(note_title_row + offset, 1).border = cell_border
            ws.cell(note_title_row + offset, 2).border = cell_border

        for col_idx, col in enumerate(columns, 1):
            values = [str(col)] + [str(v) for v in df[col].head(100).fillna("")]
            width = min(max(max(len(v) for v in values) + 2, 12), 32)
            ws.column_dimensions[chr(64 + col_idx)].width = width
        ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 0, 16)
        ws.column_dimensions["B"].width = max(ws.column_dimensions["B"].width or 0, 28)
        for row in ws.iter_rows(min_row=2, max_row=last_data_row, min_col=1, max_col=len(columns)):
            for cell in row:
                cell.font = thin_font
                cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=False)
                cell.border = cell_border

    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.calculation.calcMode = "auto"
    wb.save(OUTPUT)
    cache_formula_results(tables["crop_param"])


def cache_formula_results(crop_param):
    """Store cached values for formula cells when a local spreadsheet engine is unavailable."""
    sheet_path = "xl/worksheets/sheet4.xml"
    temp_path = OUTPUT.with_suffix(".cached.xlsx")
    with zipfile.ZipFile(OUTPUT, "r") as source, zipfile.ZipFile(temp_path, "w", zipfile.ZIP_DEFLATED) as target:
        for item in source.infolist():
            content = source.read(item.filename)
            if item.filename == sheet_path:
                xml = content.decode("utf-8")
                for row_number, row in enumerate(crop_param.itertuples(index=False), 2):
                    mid = round((row.price_low_yuan_per_jin + row.price_high_yuan_per_jin) / 2, 4)
                    revenue = round(row.yield_jin_per_mu * mid, 2)
                    margin = round(revenue - row.cost_yuan_per_mu, 2)
                    for column, value in [("J", mid), ("K", revenue), ("L", margin)]:
                        pattern = rf'(<c r="{column}{row_number}"[^>]*><f>.*?</f><v>)(.*?)(</v>)'
                        xml, replacements = re.subn(pattern, rf'\g<1>{value}\g<3>', xml, count=1)
                        if replacements != 1:
                            raise RuntimeError(f"未能写入公式缓存值：{column}{row_number}")
                content = xml.encode("utf-8")
            target.writestr(item, content)
    temp_path.replace(OUTPUT)


if __name__ == "__main__":
    write_workbook(build_tables())
    print(OUTPUT)
