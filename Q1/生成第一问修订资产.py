from copy import copy
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

from openpyxl import load_workbook
from openpyxl.utils import get_column_letter


ROOT = Path(r"D:\虚拟C盘\2024C")
SOURCE = ROOT / "C题_预处理数据表.xlsx"
TARGET = ROOT / "C题_预处理数据表_第一问修订版.xlsx"


def copy_style(source, target):
    if source.has_style:
        target._style = copy(source._style)
    if source.number_format:
        target.number_format = source.number_format
    if source.alignment:
        target.alignment = copy(source.alignment)


def header_index(ws):
    return {ws.cell(1, col).value: col for col in range(1, ws.max_column + 1)}


def append_styled(ws, values):
    row = ws.max_row + 1
    for col, value in enumerate(values, 1):
        cell = ws.cell(row, col, value)
        copy_style(ws.cell(2, col), cell)
    return row


def add_sheet(wb, name, headers, rows, header_template):
    ws = wb.create_sheet(name)
    for col, value in enumerate(headers, 1):
        cell = ws.cell(1, col, value)
        copy_style(header_template.cell(1, min(col, header_template.max_column)), cell)
    for row_values in rows:
        row = ws.max_row + 1
        for col, value in enumerate(row_values, 1):
            cell = ws.cell(row, col, value)
            copy_style(ws.cell(2, min(col, header_template.max_column)), cell)
    ws.freeze_panes = "A2"
    for col in range(1, ws.max_column + 1):
        values = [str(ws.cell(row, col).value or "") for row in range(1, ws.max_row + 1)]
        ws.column_dimensions[get_column_letter(col)].width = min(max(max(map(len, values)) + 2, 12), 58)
    return ws


def refresh_crop_param_formula_cache(path):
    """Populate cached values for the three simple formula columns after openpyxl saves."""
    wb_values = load_workbook(path, read_only=True, data_only=False)
    ws_values = wb_values["crop_param"]
    calculated = {}
    for row in range(2, ws_values.max_row + 1):
        crop_id = ws_values.cell(row, 1).value
        if not isinstance(crop_id, int):
            continue
        yield_per_mu = ws_values.cell(row, 5).value
        cost_per_mu = ws_values.cell(row, 6).value
        price_low = ws_values.cell(row, 7).value
        price_high = ws_values.cell(row, 8).value
        price_mid = round((price_low + price_high) / 2, 4)
        revenue_mid = round(yield_per_mu * price_mid, 2)
        margin_mid = round(revenue_mid - cost_per_mu, 2)
        calculated[f"J{row}"] = price_mid
        calculated[f"K{row}"] = revenue_mid
        calculated[f"L{row}"] = margin_mid
    wb_values.close()

    namespace = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ET.register_namespace("", namespace)
    sheet_xml = "xl/worksheets/sheet4.xml"
    with ZipFile(path, "r") as source_zip:
        root = ET.fromstring(source_zip.read(sheet_xml))
        cells = {cell.attrib["r"]: cell for cell in root.iter(f"{{{namespace}}}c")}
        for ref, value in calculated.items():
            value_node = cells[ref].find(f"{{{namespace}}}v")
            if value_node is None:
                value_node = ET.SubElement(cells[ref], f"{{{namespace}}}v")
            value_node.text = str(value)

        with NamedTemporaryFile(delete=False, suffix=".xlsx", dir=path.parent) as temporary:
            temporary_path = Path(temporary.name)
        with ZipFile(temporary_path, "w", ZIP_DEFLATED) as output_zip:
            for item in source_zip.infolist():
                if item.filename == sheet_xml:
                    output_zip.writestr(item, ET.tostring(root, encoding="utf-8", xml_declaration=True))
                else:
                    output_zip.writestr(item, source_zip.read(item.filename))
    temporary_path.replace(path)


copyfile(SOURCE, TARGET)
wb = load_workbook(TARGET)
original_sheets = list(wb.sheetnames)
dictionary_rows = []

for name in original_sheets:
    ws = wb[name]
    marker = next((row for row in range(1, ws.max_row + 1) if ws.cell(row, 1).value == "英文列名"), None)
    if marker is None:
        continue

    for row in range(marker + 1, ws.max_row + 1):
        field_name = ws.cell(row, 1).value
        meaning = ws.cell(row, 2).value
        if field_name and meaning:
            dictionary_rows.append([name, field_name, meaning])

    data_end = marker - 1
    while data_end > 1 and all(ws.cell(data_end, col).value is None for col in range(1, ws.max_column + 1)):
        data_end -= 1
    ws.delete_rows(data_end + 1, ws.max_row - data_end)
    ws.freeze_panes = "A2"

allowed = wb["allowed"]
allowed_cols = header_index(allowed)
for row in range(2, allowed.max_row + 1):
    if allowed.cell(row, allowed_cols["land_type"]).value == "山坡地":
        allowed.cell(row, allowed_cols["max_crops_per_plot_season"], 2)
        allowed.cell(row, allowed_cols["rule_basis"], "题面允许合种 + 团队基准管理口径（K=2）")

settings = wb["management_settings"]
setting_cols = header_index(settings)
for row in range(2, settings.max_row + 1):
    if settings.cell(row, setting_cols["setting_id"]).value == "slope_max_crops":
        settings.cell(row, setting_cols["setting_value"], 2)
        settings.cell(row, setting_cols["description"], "山坡地基准同季至多两种作物；K=1、2、3 在情景表中比较")

new_settings = [
    ["greenhouse_max_crops", "management", "greenhouse_max_crops", 2, "count", "attachment_evidence", "普通大棚和智慧大棚同季至多两种作物"],
    ["irrigated_second_season_max_crops", "management", "irrigated_second_season_max_crops", 1, "count", "problem_rule", "水浇地蔬菜模式第二季只能单作"],
    ["water_mode_rule", "land_use", "water_mode", "rice_single_or_vegetables_double", "mode", "problem_rule", "水浇地每年只能在一季水稻和两季蔬菜模式中二选一"],
    ["water_rice_no_consecutive_years", "rotation", "water_rice_no_consecutive_years", 1, "binary", "problem_rule", "同一水浇地不得连续两年种水稻"],
    ["seasonal_strict_completion_required", "economic", "seasonal_demand_completion", "required_before_use", "rule", "sensitivity_prerequisite", "历史未出现的作物—季次不得直接以零需求作为严格季次销量上限"],
]
for values in new_settings:
    append_styled(settings, values)

demand = wb["demand_baseline"]
demand_cols = header_index(demand)
for row in range(2, demand.max_row + 1):
    observed = demand.cell(row, demand_cols["observed_in_2023"]).value
    if observed == 0:
        demand.cell(row, demand_cols["demand_note"], "2023年该季未观察到种植；主模型使用年度共享容量，严格季次情景须先按 demand_completion_rules 补全")

readme = wb["README"]
readme_rows = [
    ["data_dictionary", "字段数据字典", "每行一个工作表字段的中文含义"],
    ["planting_mode", "土地年度种植模式表", "每行一种地类—年度模式"],
    ["management_scenarios", "管理情景表", "每行一个可复现实验情景"],
    ["demand_completion_rules", "季次需求补全规则表", "每行一种销量口径或待确认规则"],
]
for values in readme_rows:
    append_styled(readme, values)

header_template = wb["README"]
extra_dictionary = [
    ["planting_mode", "land_type", "地块类型"],
    ["planting_mode", "mode_id", "年度种植模式编号"],
    ["planting_mode", "mode_choice_required", "是否需要在年度开始时选择模式：1=是，0=否"],
    ["planting_mode", "active_seasons", "该模式下实际启用的季次"],
    ["planting_mode", "mode_rule", "模式对应的作物与面积规则"],
    ["planting_mode", "model_encoding_note", "模型实现提示"],
    ["planting_mode", "status", "规则性质"],
    ["management_scenarios", "scenario_id", "情景编号"],
    ["management_scenarios", "normal_max_crops", "普通地块同季最多作物种类数"],
    ["management_scenarios", "min_fragment_ratio", "普通地块最小分块相对面积下限"],
    ["management_scenarios", "profit_retention_ratio", "第二阶段利润保留比例"],
    ["management_scenarios", "is_baseline", "是否为主方案：1=是，0=否"],
    ["management_scenarios", "change_from_baseline", "相对主方案的单因素变化"],
    ["management_scenarios", "status", "设定性质"],
    ["demand_completion_rules", "scenario_id", "销售容量情景编号"],
    ["demand_completion_rules", "cap_basis", "销售容量口径"],
    ["demand_completion_rules", "unobserved_season_rule", "历史未出现季次的需求处理规则"],
    ["demand_completion_rules", "activation_status", "是否可直接用于模型"],
    ["demand_completion_rules", "note", "使用说明"],
]

add_sheet(wb, "data_dictionary", ["sheet_name", "field_name", "meaning"], dictionary_rows + extra_dictionary, header_template)

planting_modes = [
    ["平旱地", "single_grain", 0, "单季", "种满允许的粮食作物，水稻除外", "每年单季面积等式", "problem_rule"],
    ["梯田", "single_grain", 0, "单季", "种满允许的粮食作物，水稻除外", "每年单季面积等式", "problem_rule"],
    ["山坡地", "single_grain", 0, "单季", "种满允许的粮食作物，水稻除外", "每年单季面积等式", "problem_rule"],
    ["普通大棚", "vegetable_fungi_double", 0, "第一季|第二季", "第一季蔬菜，第二季食用菌，两个季次均种满", "两个季次面积等式", "problem_rule"],
    ["智慧大棚", "vegetable_double", 0, "第一季|第二季", "两季均种允许的蔬菜，两个季次均种满", "两个季次面积等式", "problem_rule"],
    ["水浇地", "rice_single", 1, "单季", "整块地种一季水稻", "r_it=1；水稻面积=A_i", "problem_rule"],
    ["水浇地", "vegetables_double", 1, "第一季|第二季", "第一季蔬菜，第二季从三种根茎菜中单作", "r_it=0；两个季次面积=A_i", "problem_rule"],
]
add_sheet(wb, "planting_mode", ["land_type", "mode_id", "mode_choice_required", "active_seasons", "mode_rule", "model_encoding_note", "status"], planting_modes, header_template)

scenarios = [
    ["baseline", 2, 0.10, 0.995, 1, "主方案", "team_policy"],
    ["K1", 1, 0.10, 0.995, 0, "仅将普通地块最大混种数改为1", "sensitivity"],
    ["K3", 3, 0.10, 0.995, 0, "仅将普通地块最大混种数改为3；温室仍至多2种", "sensitivity"],
    ["fragment_05", 2, 0.05, 0.995, 0, "仅将普通地块最小分块比例改为5%", "sensitivity"],
    ["fragment_20", 2, 0.20, 0.995, 0, "仅将普通地块最小分块比例改为20%", "sensitivity"],
    ["concentration_99", 2, 0.10, 0.990, 0, "仅将第二阶段利润保留比例改为99%", "sensitivity"],
    ["concentration_100", 2, 0.10, 1.000, 0, "仅将第二阶段利润保留比例改为100%", "sensitivity"],
]
add_sheet(wb, "management_scenarios", ["scenario_id", "normal_max_crops", "min_fragment_ratio", "profit_retention_ratio", "is_baseline", "change_from_baseline", "status"], scenarios, header_template)

demand_rules = [
    ["annual_shared_main", "作物年度共享容量", "不适用；主模型不以季次零产量限制销售", "ready", "每个作物各季正常销售量合计不超过 demand_annual_jin"],
    ["seasonal_strict_pending", "严格作物—季次容量", "待团队确定补全方法；不得直接将 observed_in_2023=0 视为零需求", "pending_team_decision", "在补全规则及其参数写入前，不作为正式敏感性结果"],
]
add_sheet(wb, "demand_completion_rules", ["scenario_id", "cap_basis", "unobserved_season_rule", "activation_status", "note"], demand_rules, header_template)

validation = wb["validation"]
for values in [
    ["dictionary_rows_separated", "pass", 1, "字段说明已移至 data_dictionary，不再混入业务数据表"],
    ["slope_management_setting", "pass", 2, "山坡地基准最大混种数已与当前团队口径统一为2"],
    ["seasonal_strict_rule_status", "pending", 1, "严格季次销量情景须先确定未观察季次需求补全规则"],
]:
    append_styled(validation, values)

for ws in wb.worksheets:
    ws.sheet_view.showGridLines = True
    if ws.max_row > 1:
        ws.auto_filter.ref = ws.dimensions

wb.calculation.fullCalcOnLoad = True
wb.calculation.forceFullCalc = True
wb.save(TARGET)
wb.close()
refresh_crop_param_formula_cache(TARGET)
print(TARGET)
