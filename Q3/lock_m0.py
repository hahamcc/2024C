"""冻结第三问已验证的 M0 CVaR 主模型结果，避免后续试验覆盖正式依据。"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


Q3_DIR = Path(__file__).resolve().parent
CODE_ROOT = Q3_DIR.parents[0]
DEFAULT_SOURCE = Q3_DIR / "output" / "q3_result.json"
DEFAULT_SNAPSHOT = Q3_DIR / "output" / "q3_m0_cvar_final.json"
DEFAULT_MANIFEST = Q3_DIR / "output" / "q3_m0_cvar_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_formal_m0(result: dict) -> None:
    errors: list[str] = []
    if result.get("model") != "correlated_scenario_two_round_cvar_milp_m0":
        errors.append("模型名称不是 M0 CVaR 主模型")
    if result.get("training_scenario_count") != 30:
        errors.append("训练情景数不是 30")
    if result.get("seed") != 2024:
        errors.append("训练随机种子不是 2024")
    risk = result.get("risk_measure", {})
    if risk.get("name") != "lower_tail_cvar" or risk.get("tail_fraction") != 0.10 or risk.get("tail_count") != 3:
        errors.append("CVaR 风险口径不是最低 10%（3 个）训练情景")
    if not result.get("stage1_evaluation", {}).get("validation", {}).get("all_basic_checks_pass"):
        errors.append("第一轮基础校验未通过")
    if not result.get("validation", {}).get("all_basic_checks_pass"):
        errors.append("第二轮基础校验未通过")
    if not result.get("validation", {}).get("mean_retention_pass"):
        errors.append("第二轮平均利润保留校验未通过")
    if not result.get("validation", {}).get("cvar_consistency_pass"):
        errors.append("第二轮 CVaR 重算校验未通过")
    if errors:
        raise ValueError("不能冻结为正式 M0：" + "；".join(errors))


def build_manifest(result: dict, source: Path, snapshot: Path) -> dict:
    generation = result.get("scenario_generation", {})
    stage1 = result["stage1"]
    stage2 = result["stage2"]
    return {
        "artifact": "q3_m0_cvar_final",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_result": {"path": str(source), "sha256": sha256_file(source)},
        "snapshot": {"path": str(snapshot), "sha256": sha256_file(snapshot)},
        "dependent_inputs": {
            "q2_result": {
                "path": str(CODE_ROOT / "Q2" / "output" / "q2_result.json"),
                "sha256": sha256_file(CODE_ROOT / "Q2" / "output" / "q2_result.json"),
            },
            "q3_solver_code": {
                "path": str(Q3_DIR / "solve_q3.py"),
                "sha256": sha256_file(Q3_DIR / "solve_q3.py"),
            },
        },
        "formal_configuration": {
            "years": result["years"],
            "training_scenario_count": result["training_scenario_count"],
            "seed": result["seed"],
            "relation_weights": result["relation_weights"],
            "substitute_sets": result["substitute_sets"],
            "complement_sets": result["complement_sets"],
            "profit_retention_target": result["profit_retention_target"],
            "risk_measure": result["risk_measure"],
        },
        "solver_runs": {
            "stage1": {key: stage1.get(key) for key in ("success", "status", "message", "mip_gap", "runtime_seconds", "node_count")},
            "stage2": {key: stage2.get(key) for key in ("success", "status", "message", "mip_gap", "runtime_seconds", "node_count")},
        },
        "validation": {
            "stage1_basic_checks_pass": result["stage1_evaluation"]["validation"]["all_basic_checks_pass"],
            "stage2_basic_checks_pass": result["validation"]["all_basic_checks_pass"],
            "mean_retention_pass": result["validation"]["mean_retention_pass"],
            "cvar_consistency_pass": result["validation"]["cvar_consistency_pass"],
        },
        "known_limitations": {
            "demand_clip_warning": {
                "clip_rate": generation.get("clip_rate"),
                "clip_rate_limit": generation.get("clip_rate_limit"),
                "clip_rate_pass": generation.get("clip_rate_pass"),
                "note": "按既定主模型如实保留需求截断率警告，未静默重抽样或改写分布。",
            },
            "time_limited_mip": {
                "note": "两轮均保留求解器状态和 MIP gap；限时可行解不表述为已证明全局最优。",
                "stage1_mip_gap": stage1.get("mip_gap"),
                "stage2_mip_gap": stage2.get("mip_gap"),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="冻结已校验的第三问 M0 CVaR 主模型")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    source = args.source.resolve()
    snapshot = args.snapshot.resolve()
    manifest = args.manifest.resolve()
    if not source.exists():
        raise FileNotFoundError(f"找不到源结果：{source}")
    result = json.loads(source.read_text(encoding="utf-8"))
    validate_formal_m0(result)

    snapshot.parent.mkdir(parents=True, exist_ok=True)
    source_hash = sha256_file(source)
    if snapshot.exists() and sha256_file(snapshot) != source_hash:
        raise FileExistsError(f"快照已存在且内容不同，拒绝覆盖：{snapshot}")
    if not snapshot.exists():
        shutil.copyfile(source, snapshot)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(build_manifest(result, source, snapshot), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已锁定 M0 快照：{snapshot}")
    print(f"清单：{manifest}")


if __name__ == "__main__":
    main()
