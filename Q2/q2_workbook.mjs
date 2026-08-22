/**
 * 第二问官方结果工作簿工具。
 *
 * 命令：
 *   node Q2/q2_workbook.mjs inspect-template
 *   node Q2/q2_workbook.mjs export
 *   node Q2/q2_workbook.mjs verify
 */
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, SpreadsheetFile } from "@oai/artifact-tool";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CODE_ROOT = path.dirname(HERE);
const TEMPLATE = path.join(CODE_ROOT, "附件3", "result2.xlsx");
const OUTPUT_DIR = path.join(HERE, "output");
const JSON_PATH = path.join(OUTPUT_DIR, "q2_result.json");
const OUTPUT_PATH = path.join(OUTPUT_DIR, "result2.xlsx");
const PREVIEW_DIR = path.join(OUTPUT_DIR, "preview");

const clean = (value) => value == null ? "" : String(value).trim();
const trimCropHeader = (value) => clean(value).replace(/\s+/g, "");

async function inspectTemplate() {
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(TEMPLATE));
  console.log((await workbook.inspect({
    kind: "sheet",
    include: "id,name",
    maxChars: 10000,
  })).ndjson);
  console.log((await workbook.inspect({
    kind: "computedStyle",
    sheetId: "2024",
    range: "A1:AQ8",
    maxChars: 5000,
  })).ndjson);
  await fs.mkdir(PREVIEW_DIR, { recursive: true });
  const preview = await workbook.render({
    sheetName: "2024",
    range: "A1:AQ87",
    scale: 0.8,
    format: "png",
  });
  const previewPath = path.join(PREVIEW_DIR, "template_2024.png");
  await fs.writeFile(previewPath, new Uint8Array(await preview.arrayBuffer()));
  console.log(`模板预览：${previewPath}`);
}

async function loadResult() {
  const result = JSON.parse(await fs.readFile(JSON_PATH, "utf8"));
  if (!result.validation?.all_basic_checks_pass) {
    throw new Error("q2_result.json 的基础约束核验未通过，拒绝写入官方模板");
  }
  return result;
}

function templateMapping(sheet) {
  const cropHeaders = sheet.getRange("C1:AQ1").values[0].map(trimCropHeader);
  const cropColumn = new Map(cropHeaders.map((name, index) => [name, index]));
  const firstLand = sheet.getRange("B2:B55").values.map((row) => clean(row[0]));
  const secondLand = sheet.getRange("B56:B83").values.map((row) => clean(row[0]));
  const firstRow = new Map(firstLand.map((landId, index) => [landId, index]));
  const secondRow = new Map(secondLand.map((landId, index) => [landId, 54 + index]));
  return { cropColumn, firstRow, secondRow };
}

function planMatrix(sheet, plan, year) {
  const { cropColumn, firstRow, secondRow } = templateMapping(sheet);
  const matrix = Array.from({ length: 82 }, () => Array(41).fill(null));
  for (const row of plan.filter((item) => item.year === year)) {
    const col = cropColumn.get(trimCropHeader(row.crop_name));
    const targetRow = row.season === "第二季"
      ? secondRow.get(row.land_id)
      : firstRow.get(row.land_id);
    if (col == null || targetRow == null) {
      throw new Error(`结果模板映射失败：${year}/${row.land_id}/${row.season}/${row.crop_name}`);
    }
    matrix[targetRow][col] = Math.round(Number(row.area_mu) * 10000) / 10000;
  }
  return matrix;
}

async function exportResult() {
  const result = await loadResult();
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(TEMPLATE));
  for (let year = 2024; year <= 2030; year++) {
    const sheet = workbook.worksheets.getItem(String(year));
    sheet.getRange("C2:AQ83").values = planMatrix(sheet, result.plan, year);
  }
  const errors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    summary: "result2 export formula error scan",
  });
  if (errors.ndjson && !errors.ndjson.includes("matched 0")) {
    console.log(errors.ndjson);
  }
  await fs.mkdir(OUTPUT_DIR, { recursive: true });
  const output = await SpreadsheetFile.exportXlsx(workbook);
  await output.save(OUTPUT_PATH);
  console.log(`已生成：${OUTPUT_PATH}`);
}

async function verifyResult() {
  const result = await loadResult();
  const workbook = await SpreadsheetFile.importXlsx(await FileBlob.load(OUTPUT_PATH));
  await fs.mkdir(PREVIEW_DIR, { recursive: true });
  let maximumDifference = 0;
  for (let year = 2024; year <= 2030; year++) {
    const sheet = workbook.worksheets.getItem(String(year));
    const expected = planMatrix(sheet, result.plan, year)
      .map((row) => row.map((value) => Number(value ?? 0)));
    const actual = sheet.getRange("C2:AQ83").values;
    for (let row = 0; row < 82; row++) {
      for (let col = 0; col < 41; col++) {
        maximumDifference = Math.max(
          maximumDifference,
          Math.abs(Number(actual[row][col] ?? 0) - expected[row][col]),
        );
      }
    }
    const preview = await workbook.render({
      sheetName: String(year),
      range: "A1:AQ87",
      scale: 0.8,
      format: "png",
    });
    await fs.writeFile(
      path.join(PREVIEW_DIR, `${year}.png`),
      new Uint8Array(await preview.arrayBuffer()),
    );
  }
  const errors = await workbook.inspect({
    kind: "match",
    searchTerm: "#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A",
    options: { useRegex: true, maxResults: 100 },
    summary: "result2 final formula error scan",
  });
  const errorFree = !errors.ndjson || errors.ndjson.includes("matched 0");
  console.log(`模板最大面积差：${maximumDifference}`);
  console.log(`公式错误扫描：${errorFree ? "通过" : "请检查"}`);
  console.log(`七年预览目录：${PREVIEW_DIR}`);
  if (maximumDifference > 1e-8 || !errorFree) {
    throw new Error("result2.xlsx 最终核验失败");
  }
}

async function main() {
  const command = process.argv[2];
  if (command === "inspect-template") return inspectTemplate();
  if (command === "export") return exportResult();
  if (command === "verify") return verifyResult();
  throw new Error("命令必须为 inspect-template、export 或 verify");
}

await main();
