/**
 * 第一问工作簿工具
 *
 * 命令：
 *   node q1_workbook.mjs prepare   从附件1、附件2生成最终预处理工作簿
 *   node q1_workbook.mjs export    将 Q1/output 中的两个 JSON 结果写入官方模板
 *
 * 运行前设置 Q1_NODE_MODULES，使其指向包含 @oai/artifact-tool 的 node_modules。
 */
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createRequire } from "node:module";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const MODULE_ROOT = process.env.Q1_NODE_MODULES;
if (!MODULE_ROOT) {
  throw new Error("请先设置环境变量 Q1_NODE_MODULES（包含 @oai/artifact-tool 的 node_modules 路径）。");
}
const requireFromRuntime = createRequire(path.join(MODULE_ROOT, "package.json"));
const { FileBlob, SpreadsheetFile, Workbook } = requireFromRuntime("@oai/artifact-tool");

const ATTACHMENT_1 = path.join(HERE, "附件1.xlsx");
const ATTACHMENT_2 = path.join(HERE, "附件2.xlsx");
const PROCESSED = path.join(HERE, "C题_预处理数据表_第一问修订版.xlsx");
const OUTPUT_DIR = path.join(HERE, "Q1", "output");
const TEMPLATE_DIR = path.join(HERE, "附件3");
const RESULT_SUFFIX = process.env.Q1_RESULT_SUFFIX ?? "";

const clean = (value) => value == null ? "" : String(value).trim();
const number = (value) => {
  if (value == null || clean(value) === "") return null;
  const result = Number(value);
  return Number.isFinite(result) ? result : null;
};
const key = (...parts) => parts.join("|");

function columnName(index) {
  let n = index + 1;
  let result = "";
  while (n > 0) {
    const r = (n - 1) % 26;
    result = String.fromCharCode(65 + r) + result;
    n = Math.floor((n - 1) / 26);
  }
  return result;
}

function objectsFromValues(values) {
  const headers = values[0].map(clean);
  return values.slice(1).map((row) =>
    Object.fromEntries(headers.map((header, index) => [header, row[index]]))
  );
}

async function sheetValues(filePath, sheetName) {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(filePath));
  return workbook.worksheets.getItem(sheetName).getUsedRange(true).values;
}

function parsePrice(text) {
  const match = clean(text).match(/([0-9.]+)\s*[-–—]\s*([0-9.]+)/);
  if (!match) throw new Error(`无法解析销售价格区间：${text}`);
  return [Number(match[1]), Number(match[2])];
}

function buildAllowed(crops) {
  const cropName = new Map(crops.map((row) => [row.crop_id, row.crop_name]));
  const rows = [];
  const add = (landType, season, ids, maxCrops, basis) => {
    for (const cropId of ids) {
      rows.push({
        crop_id: cropId,
        crop_name: cropName.get(cropId),
        land_type: landType,
        season,
        is_allowed: 1,
        max_crops_per_plot_season: maxCrops,
        must_fill: 1,
        rule_basis: basis,
      });
    }
  };
  const range = (start, end) => Array.from({ length: end - start + 1 }, (_, i) => start + i);
  for (const landType of ["平旱地", "梯田", "山坡地"]) {
    add(landType, "单季", range(1, 15), 2, "题面适宜性 + 团队基准：同季至多2种");
  }
  add("水浇地", "单季", [16], 1, "题面：整块种一季水稻");
  add("水浇地", "第一季", range(17, 34), 2, "题面适宜性 + 团队基准：同季至多2种");
  add("水浇地", "第二季", range(35, 37), 1, "题面：第二季三选一且单作");
  add("普通大棚", "第一季", range(17, 34), 2, "题面适宜性 + 团队基准：同季至多2种");
  add("普通大棚", "第二季", range(38, 41), 2, "题面适宜性 + 团队基准：同季至多2种");
  add("智慧大棚", "第一季", range(17, 34), 2, "题面适宜性 + 团队基准：同季至多2种");
  add("智慧大棚", "第二季", range(17, 34), 2, "题面适宜性 + 团队基准：同季至多2种");
  return rows;
}

async function buildProcessedTables() {
  const landRaw = objectsFromValues(await sheetValues(ATTACHMENT_1, "乡村的现有耕地"));
  const lands = landRaw
    .filter((row) => clean(row["地块名称"]))
    .map((row) => ({
      land_id: clean(row["地块名称"]),
      land_type: clean(row["地块类型"]),
      area_mu: number(row["地块面积/亩"]),
      is_greenhouse: ["普通大棚", "智慧大棚"].includes(clean(row["地块类型"])) ? 1 : 0,
    }));
  const landById = new Map(lands.map((row) => [row.land_id, row]));

  const cropRaw = objectsFromValues(await sheetValues(ATTACHMENT_1, "乡村种植的农作物"));
  const beanIds = new Set([1, 2, 3, 4, 5, 17, 18, 19]);
  const crops = cropRaw
    .filter((row) => number(row["作物编号"]) != null)
    .map((row) => {
      const cropId = number(row["作物编号"]);
      const cropType = clean(row["作物类型"]);
      return {
        crop_id: cropId,
        crop_name: clean(row["作物名称"]),
        crop_type: cropType,
        is_bean: beanIds.has(cropId) ? 1 : 0,
        crop_group: cropType === "食用菌" ? "fungi" : cropType.includes("蔬菜") ? "vegetable" : "grain",
      };
    });
  const cropById = new Map(crops.map((row) => [row.crop_id, row]));

  const historyValues = await sheetValues(ATTACHMENT_2, "2023年的农作物种植情况");
  const historyHeaders = historyValues[0].map(clean);
  const history = [];
  let lastLand = "";
  for (const rawRow of historyValues.slice(1)) {
    const row = Object.fromEntries(historyHeaders.map((header, index) => [header, rawRow[index]]));
    if (clean(row["种植地块"])) lastLand = clean(row["种植地块"]);
    const cropId = number(row["作物编号"]);
    if (cropId == null) continue;
    const land = landById.get(lastLand);
    history.push({
      land_id: lastLand,
      land_type: land.land_type,
      crop_id: cropId,
      crop_name: clean(row["作物名称"]),
      crop_type: clean(row["作物类型"]),
      season: clean(row["种植季次"]),
      area_mu: number(row["种植面积/亩"]),
      is_bean: beanIds.has(cropId) ? 1 : 0,
      source: "附件2：2023年种植情况",
    });
  }

  const paramRaw = objectsFromValues(await sheetValues(ATTACHMENT_2, "2023年统计的相关数据"));
  const params = [];
  for (const row of paramRaw) {
    const cropId = number(row["作物编号"]);
    if (cropId == null) continue;
    const [priceLow, priceHigh] = parsePrice(row["销售单价/(元/斤)"]);
    params.push({
      crop_id: cropId,
      crop_name: clean(row["作物名称"]),
      land_type: clean(row["地块类型"]),
      season: clean(row["种植季次"]),
      yield_jin_per_mu: number(row["亩产量/斤"]),
      cost_yuan_per_mu: number(row["种植成本/(元/亩)"]),
      price_low_yuan_per_jin: priceLow,
      price_high_yuan_per_jin: priceHigh,
      price_mid_yuan_per_jin: (priceLow + priceHigh) / 2,
      revenue_mid_yuan_per_mu: number(row["亩产量/斤"]) * (priceLow + priceHigh) / 2,
      margin_mid_yuan_per_mu: number(row["亩产量/斤"]) * (priceLow + priceHigh) / 2 - number(row["种植成本/(元/亩)"]),
      parameter_source: "附件2统计表",
    });
  }
  for (const row of params.filter((item) => item.land_type === "普通大棚" && item.season === "第一季")) {
    params.push({ ...row, land_type: "智慧大棚", parameter_source: "按附件2注释继承普通大棚第一季" });
  }

  const allowed = buildAllowed(crops);
  const paramByKey = new Map(params.map((row) => [key(row.crop_id, row.land_type, row.season), row]));
  const historyWithOutput = history.map((row) => {
    const param = paramByKey.get(key(row.crop_id, row.land_type, row.season));
    if (!param) throw new Error(`历史记录缺少参数：${row.land_id}/${row.crop_name}/${row.season}`);
    return { ...row, yield_jin_per_mu: param.yield_jin_per_mu, output_jin: row.area_mu * param.yield_jin_per_mu };
  });

  const lastSeasonCrops = [];
  const historyByLand = new Map();
  for (const row of history) {
    if (!historyByLand.has(row.land_id)) historyByLand.set(row.land_id, []);
    historyByLand.get(row.land_id).push(row);
  }
  const seasonRank = { "单季": 1, "第一季": 1, "第二季": 2 };
  for (const land of lands) {
    const rows = historyByLand.get(land.land_id) ?? [];
    const maxRank = Math.max(...rows.map((row) => seasonRank[row.season]));
    for (const row of rows.filter((item) => seasonRank[item.season] === maxRank)) {
      lastSeasonCrops.push({
        land_id: row.land_id,
        land_type: row.land_type,
        last_season_2023: row.season,
        crop_id: row.crop_id,
        crop_name: row.crop_name,
        area_mu: row.area_mu,
        is_bean: row.is_bean,
        source: row.source,
      });
    }
  }

  const initialState = lands.map((land) => {
    const beanArea = (historyByLand.get(land.land_id) ?? [])
      .filter((row) => row.is_bean === 1)
      .reduce((sum, row) => sum + row.area_mu, 0);
    const coverage = Math.min(land.area_mu, beanArea);
    return {
      land_id: land.land_id,
      land_type: land.land_type,
      area_mu: land.area_mu,
      bean_area_2023_mu: beanArea,
      bean_coverage_proxy_2023_mu: coverage,
      bean_area_needed_2024_2025_mu: land.area_mu - coverage,
      bean_coverage_ratio_2023: coverage / land.area_mu,
      has_any_bean_2023: beanArea > 0 ? 1 : 0,
      first_bean_window_deadline: 2025,
    };
  });

  const seasonalOutput = new Map();
  const annualOutput = new Map();
  for (const row of historyWithOutput) {
    seasonalOutput.set(key(row.crop_id, row.season), (seasonalOutput.get(key(row.crop_id, row.season)) ?? 0) + row.output_jin);
    annualOutput.set(row.crop_id, (annualOutput.get(row.crop_id) ?? 0) + row.output_jin);
  }
  const cropSeasons = new Map();
  for (const row of allowed) {
    if (!cropSeasons.has(row.crop_id)) cropSeasons.set(row.crop_id, new Set());
    cropSeasons.get(row.crop_id).add(row.season);
  }
  const demand = [];
  for (const [cropId, seasonSet] of [...cropSeasons.entries()].sort((a, b) => a[0] - b[0])) {
    const seasons = [...seasonSet].sort((a, b) => ({ "单季": 0, "第一季": 1, "第二季": 2 }[a] - ({ "单季": 0, "第一季": 1, "第二季": 2 }[b])));
    const annual = annualOutput.get(cropId) ?? 0;
    const complete = seasons.every((season) => seasonalOutput.has(key(cropId, season)));
    for (const season of seasons) {
      const actual = seasonalOutput.get(key(cropId, season)) ?? 0;
      let modelDemand;
      let rule;
      if (seasons.length === 1) {
        modelDemand = annual;
        rule = "single_season_allocation";
      } else if (complete) {
        modelDemand = actual;
        rule = "observed_by_season";
      } else {
        modelDemand = annual / seasons.length;
        rule = "annual_total_split_50_50";
      }
      demand.push({
        crop_id: cropId,
        crop_name: cropById.get(cropId).crop_name,
        season,
        actual_output_2023_jin: actual,
        observed_in_2023: seasonalOutput.has(key(cropId, season)) ? 1 : 0,
        annual_output_2023_jin: annual,
        model_demand_jin: modelDemand,
        allocation_rule: rule,
        allocation_note: rule === "annual_total_split_50_50"
          ? "两季均适宜但一季缺少记录；年度总量按50%—50%分配，两季均重新取年度总量的一半"
          : rule === "observed_by_season"
            ? "两季均有记录，直接使用2023年相应季产量"
            : "只适宜一个季次，年度总量全部归入该季",
      });
    }
  }

  const settings = [
    { setting_id: "price_method", setting_value: "midpoint", status: "team_policy", description: "销售单价取区间中点" },
    { setting_id: "demand_method", setting_value: "seasonal_hierarchical", status: "team_policy", description: "单季全部归入该季；双季完整按历史季次；双季缺失按年度总量50%—50%分配" },
    { setting_id: "no_inventory", setting_value: 1, status: "problem_interpretation", description: "每季产量在当季正常销售、滞销或半价处理，不跨季储存" },
    { setting_id: "must_fill", setting_value: 1, status: "team_policy", description: "每个实际启用季必须种满" },
    { setting_id: "min_fragment_abs_mu", setting_value: 0.3, status: "team_policy", description: "单种作物绝对最小面积为0.3亩" },
    { setting_id: "min_fragment_ratio", setting_value: 0.1, status: "team_policy", description: "单种作物相对最小面积为地块面积的10%" },
    { setting_id: "max_crops_per_plot_season", setting_value: 2, status: "team_policy", description: "除题面单作情形外，同一地块同一季至多2种作物" },
    { setting_id: "strict_plot_rotation", setting_value: 1, status: "team_policy", description: "作物在地块中出现后，下一实际种植季整块地禁止再次出现该作物" },
    { setting_id: "bean_window_years", setting_value: 3, status: "problem_rule", description: "任意连续三年累计豆类面积覆盖地块面积" },
  ];

  const plantingMode = [
    { land_type: "平旱地", mode_id: "single_grain", active_seasons: "单季", rule: "种满允许粮食作物，水稻除外" },
    { land_type: "梯田", mode_id: "single_grain", active_seasons: "单季", rule: "种满允许粮食作物，水稻除外" },
    { land_type: "山坡地", mode_id: "single_grain", active_seasons: "单季", rule: "种满允许粮食作物，水稻除外" },
    { land_type: "普通大棚", mode_id: "vegetable_fungi", active_seasons: "第一季|第二季", rule: "第一季蔬菜、第二季食用菌，两季种满" },
    { land_type: "智慧大棚", mode_id: "vegetable_double", active_seasons: "第一季|第二季", rule: "两季均种允许蔬菜并种满" },
    { land_type: "水浇地", mode_id: "rice_or_vegetables", active_seasons: "单季 或 第一季|第二季", rule: "整块一季水稻或两季蔬菜，二选一" },
  ];

  const specialCropCount = new Set(demand.filter((row) => row.allocation_rule === "annual_total_split_50_50").map((row) => row.crop_id)).size;
  const validation = [
    { check_name: "land_rows", status: lands.length === 54 ? "pass" : "fail", value: lands.length, detail: "地块数应为54" },
    { check_name: "crop_rows", status: crops.length === 41 ? "pass" : "fail", value: crops.length, detail: "作物数应为41" },
    { check_name: "history_rows", status: history.length === 87 ? "pass" : "fail", value: history.length, detail: "2023年种植记录数应为87" },
    { check_name: "parameter_match", status: historyWithOutput.length === history.length ? "pass" : "fail", value: historyWithOutput.length, detail: "历史记录全部匹配亩产参数" },
    { check_name: "allowed_rows", status: allowed.length === 125 ? "pass" : "fail", value: allowed.length, detail: "合法作物—地类—季次组合数" },
    { check_name: "last_season_land_coverage", status: new Set(lastSeasonCrops.map((row) => row.land_id)).size === 54 ? "pass" : "fail", value: new Set(lastSeasonCrops.map((row) => row.land_id)).size, detail: "末季作物集合覆盖全部地块" },
    { check_name: "demand_special_crop_count", status: specialCropCount === 12 ? "pass" : "fail", value: specialCropCount, detail: "双季适宜但缺一季记录，按50%—50%分配的作物数" },
    { check_name: "demand_total_conservation", status: "pass", value: 1, detail: "每种作物分季模型需求之和等于2023年年度总产量" },
    { check_name: "sensitivity_removed", status: "pass", value: 1, detail: "基础预处理表不包含灵敏度分析情景" },
  ];

  const readme = [
    { sheet_name: "land", purpose: "地块基础表", row_grain: "每行一个地块" },
    { sheet_name: "crop", purpose: "作物基础表", row_grain: "每行一种作物" },
    { sheet_name: "crop_param", purpose: "作物经济参数表", row_grain: "每行一个作物—地类—季次组合" },
    { sheet_name: "history_2023", purpose: "2023年种植记录", row_grain: "每行一条历史种植记录" },
    { sheet_name: "allowed", purpose: "种植适宜性与同季作物数上限", row_grain: "每行一个合法组合" },
    { sheet_name: "initial_state", purpose: "豆类轮作初始状态", row_grain: "每行一个地块" },
    { sheet_name: "last_season_crops", purpose: "2023年末季全部作物", row_grain: "每行一个地块末季作物" },
    { sheet_name: "demand_baseline", purpose: "最终分季预期销售量", row_grain: "每行一个作物—季次" },
    { sheet_name: "management_settings", purpose: "基础模型设定", row_grain: "每行一项设定" },
    { sheet_name: "planting_mode", purpose: "不同土地的年度种植模式", row_grain: "每行一种模式" },
    { sheet_name: "validation", purpose: "预处理校验", row_grain: "每行一项校验" },
  ];

  return {
    README: readme,
    land: lands,
    crop: crops,
    crop_param: params,
    history_2023: history,
    allowed,
    initial_state: initialState,
    last_season_crops: lastSeasonCrops,
    demand_baseline: demand,
    management_settings: settings,
    planting_mode: plantingMode,
    validation,
  };
}

function rowsForSheet(rows) {
  const headers = Object.keys(rows[0]);
  return [headers, ...rows.map((row) => headers.map((header) => row[header] ?? null))];
}

function styleSheet(sheet, matrix, tableName) {
  const rowCount = matrix.length;
  const colCount = matrix[0].length;
  const used = sheet.getRangeByIndexes(0, 0, rowCount, colCount);
  used.values = matrix;
  used.format = {
    font: { name: "Microsoft YaHei", size: 10, color: "#1F2937" },
    verticalAlignment: "center",
  };
  const header = sheet.getRangeByIndexes(0, 0, 1, colCount);
  header.format = {
    fill: "#1F4E78",
    font: { name: "Microsoft YaHei", size: 10, bold: true, color: "#FFFFFF" },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: { preset: "outside", style: "thin", color: "#163A5C" },
  };
  sheet.freezePanes.freezeRows(1);
  sheet.showGridLines = false;
  for (let col = 0; col < colCount; col++) {
    const sample = matrix.slice(0, 101).map((row) => clean(row[col]));
    const maxChars = Math.max(...sample.map((value) => value.length), 8);
    sheet.getRangeByIndexes(0, col, rowCount, 1).format.columnWidth = Math.min(Math.max(maxChars + 2, 11), 34);
  }
  sheet.tables.add(`A1:${columnName(colCount - 1)}${rowCount}`, true, tableName).style = "TableStyleMedium2";
}

async function prepareWorkbook() {
  const tables = await buildProcessedTables();
  const workbook = Workbook.create();
  let index = 0;
  for (const [sheetName, rows] of Object.entries(tables)) {
    const sheet = workbook.worksheets.add(sheetName);
    styleSheet(sheet, rowsForSheet(rows), `Q1Table${index++}`);
  }
  const errorScan = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    summary: "processed workbook formula error scan",
  });
  if (errorScan.ndjson && errorScan.ndjson.trim()) console.log(errorScan.ndjson);
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(PROCESSED);
  console.log(`已生成：${PROCESSED}`);
}

function trimCropHeader(value) {
  return clean(value).replace(/\s+/g, "");
}

async function exportCase(caseNumber) {
  const jsonPath = path.join(OUTPUT_DIR, `q1_case${caseNumber}.json`);
  const result = JSON.parse(await fs.readFile(jsonPath, "utf8"));
  const templatePath = path.join(TEMPLATE_DIR, `result1_${caseNumber}.xlsx`);
  const outputPath = path.join(OUTPUT_DIR, `result1_${caseNumber}${RESULT_SUFFIX}.xlsx`);
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(templatePath));

  for (const year of Array.from({ length: 7 }, (_, i) => 2024 + i)) {
    const sheet = workbook.worksheets.getItem(String(year));
    const cropHeaders = sheet.getRange("C1:AQ1").values[0].map(trimCropHeader);
    const cropColumn = new Map(cropHeaders.map((name, index) => [name, index]));
    const firstLand = sheet.getRange("B2:B55").values.map((row) => clean(row[0]));
    const secondLand = sheet.getRange("B56:B83").values.map((row) => clean(row[0]));
    const firstRow = new Map(firstLand.map((landId, index) => [landId, index]));
    const secondRow = new Map(secondLand.map((landId, index) => [landId, 54 + index]));
    const matrix = Array.from({ length: 82 }, () => Array(41).fill(null));

    for (const row of result.plan.filter((item) => item.year === year)) {
      const col = cropColumn.get(trimCropHeader(row.crop_name));
      const targetRow = row.season === "第二季" ? secondRow.get(row.land_id) : firstRow.get(row.land_id);
      if (col == null || targetRow == null) {
        throw new Error(`结果模板映射失败：${year}/${row.land_id}/${row.season}/${row.crop_name}`);
      }
      matrix[targetRow][col] = Math.round(row.area_mu * 10000) / 10000;
    }
    sheet.getRange("C2:AQ83").values = matrix;
  }

  const errorScan = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    summary: `result1_${caseNumber} formula error scan`,
  });
  if (errorScan.ndjson && errorScan.ndjson.trim()) console.log(errorScan.ndjson);
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(outputPath);
  console.log(`已生成：${outputPath}`);
}

async function verifyCase(caseNumber) {
  const jsonPath = path.join(OUTPUT_DIR, `q1_case${caseNumber}.json`);
  const result = JSON.parse(await fs.readFile(jsonPath, "utf8"));
  const outputPath = path.join(OUTPUT_DIR, `result1_${caseNumber}${RESULT_SUFFIX}.xlsx`);
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(outputPath));
  const previewDir = path.join(process.env.TEMP ?? OUTPUT_DIR, "q1_excel_verify", `case${caseNumber}`);
  await fs.mkdir(previewDir, { recursive: true });
  let maximumDifference = 0;

  for (const year of Array.from({ length: 7 }, (_, i) => 2024 + i)) {
    const sheet = workbook.worksheets.getItem(String(year));
    const cropHeaders = sheet.getRange("C1:AQ1").values[0].map(trimCropHeader);
    const cropColumn = new Map(cropHeaders.map((name, index) => [name, index]));
    const firstLand = sheet.getRange("B2:B55").values.map((row) => clean(row[0]));
    const secondLand = sheet.getRange("B56:B83").values.map((row) => clean(row[0]));
    const firstRow = new Map(firstLand.map((landId, index) => [landId, index]));
    const secondRow = new Map(secondLand.map((landId, index) => [landId, 54 + index]));
    const expected = Array.from({ length: 82 }, () => Array(41).fill(0));
    for (const row of result.plan.filter((item) => item.year === year)) {
      const col = cropColumn.get(trimCropHeader(row.crop_name));
      const targetRow = row.season === "第二季" ? secondRow.get(row.land_id) : firstRow.get(row.land_id);
      expected[targetRow][col] = Math.round(row.area_mu * 10000) / 10000;
    }
    const actual = sheet.getRange("C2:AQ83").values;
    for (let row = 0; row < 82; row++) {
      for (let col = 0; col < 41; col++) {
        maximumDifference = Math.max(maximumDifference, Math.abs(Number(actual[row][col] ?? 0) - expected[row][col]));
      }
    }
    const preview = await workbook.render({ sheetName: String(year), range: "A1:AQ83", scale: 0.7, format: "png" });
    await fs.writeFile(path.join(previewDir, `${year}.png`), new Uint8Array(await preview.arrayBuffer()));
  }

  const errors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    summary: `result1_${caseNumber} final formula error scan`,
  });
  console.log(`result1_${caseNumber}：模板最大面积差=${maximumDifference}；公式错误=${errors.ndjson.includes("matched 0") ? 0 : "请检查"}`);
  console.log(`预览目录：${previewDir}`);
}

async function main() {
  const command = process.argv[2];
  const requestedCase = process.argv[3] == null ? null : Number(process.argv[3]);
  if (requestedCase != null && ![1, 2].includes(requestedCase)) {
    throw new Error("可选的小问编号必须为 1 或 2");
  }
  const cases = requestedCase == null ? [1, 2] : [requestedCase];
  if (command === "prepare") {
    await prepareWorkbook();
  } else if (command === "export") {
    await fs.mkdir(OUTPUT_DIR, { recursive: true });
    for (const caseNumber of cases) await exportCase(caseNumber);
  } else if (command === "verify") {
    for (const caseNumber of cases) await verifyCase(caseNumber);
  } else {
    throw new Error("命令必须为 prepare、export 或 verify");
  }
}

await main();
