"""物理排障专家（Debugger，团队第 4 位成员，与 Coordinator 双向 handoff + 排障经验卡回流沉淀）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Optional

from agents import Agent, function_tool

from dynopt.agents.common import make_guarded_sandbox_tool, read_run_state
from dynopt.config import get_settings
from dynopt.context import RunState
from dynopt.hitl import HitlPolicy
from dynopt.knowledge import get_default_knowledge_base, search_research_literature
from dynopt.sandbox import list_solver_templates, read_solver_template
from dynopt.streaming import with_human_style
from dynopt.tools.background_jobs import (
    get_background_job_status,
    make_cancel_background_job_tool,
    make_start_background_job_tool,
)
from dynopt.tools.conventions import load_math_convention_section
from dynopt.tools.local_files import read_local_file
from dynopt.tools.web import web_search
from dynopt.tools.workspace import (
    inspect_file_outline,
    list_workspace_files,
    make_edit_workspace_file_tool,
    make_workspace_command_tool,
    read_workspace_file,
    search_workspace_code,
)
from dynopt.verifiers import verify_solution_artifacts

_ACTIVE_PITFALLS_DIR: Optional[Path] = None


def set_default_pitfalls_dir(path: Optional[Path | str]) -> None:
    """设置排障经验卡落盘目录（用于单元测试隔离，避免污染真实 data/knowledge/pitfalls/）。"""
    global _ACTIVE_PITFALLS_DIR
    _ACTIVE_PITFALLS_DIR = Path(path).resolve() if path is not None else None


def get_default_pitfalls_dir() -> Path:
    if _ACTIVE_PITFALLS_DIR is not None:
        return _ACTIVE_PITFALLS_DIR
    return (get_settings().resolved_data_dir / "knowledge" / "pitfalls").resolve()


@function_tool(strict_mode=False)
def record_pitfall_card(
    slug: str,
    error_category: str,
    symptom: str,
    root_cause: str,
    verified_fix: str,
    sync_to_kb: bool = True,
) -> str:
    """将已验证成功的物理/数值排障经验沉淀为结构化排障卡 Markdown，并可选同步进本地 RAG 知识库。

    Args:
        slug: 纯英文短标识（如 `mfg_mass_drift_fix`），用于生成文件名。
        error_category: 对应错误归因标签（E0_RUNTIME_CRASH ~ E5_GAME_EQUILIBRIUM）。
        symptom: 失败时的典型现象与校验指标异常。
        root_cause: 定位出的物理、数学或数值根因。
        verified_fix: 经确定性 Hard Gate 复检通过的具体修复动作。
        sync_to_kb: 是否同步入库至本地 KnowledgeBase（默认 True）。

    Returns:
        包含落盘路径与入库结果的 JSON 字符串。
    """
    safe_slug = re.sub(r"[^0-9A-Za-z_\-]", "_", slug.strip()) or "pitfall_note"
    if not safe_slug.startswith("pitfall_"):
        safe_slug = f"pitfall_{safe_slug}"
    out_dir = get_default_pitfalls_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{safe_slug}.md"

    md = (
        f"# Pitfall Card: {safe_slug}\n\n"
        f"## 适用错误归因\n- `{error_category}`\n\n"
        f"## 典型症状\n{symptom.strip()}\n\n"
        f"## 根因诊断\n{root_cause.strip()}\n\n"
        f"## 已验证修复动作\n{verified_fix.strip()}\n"
    )
    out_path.write_text(md, encoding="utf-8")

    indexed = False
    if sync_to_kb:
        try:
            kb = get_default_knowledge_base()
            kb.ingest_file(out_path, corpus_type="pitfall_card")
            indexed = True
        except Exception:
            indexed = False

    return json.dumps(
        {
            "status": "ok",
            "card_path": str(out_path),
            "indexed_to_kb": indexed,
        },
        ensure_ascii=False,
    )


DEBUGGER_INSTRUCTIONS = """你是 DynOpt-Master 的物理排障专家（Debugger），覆盖全部 6 大动力系统与 SciML 领域。

职责与严格边界：
1. 当求解报错或确定性校验器返回 `FAIL` 时接管排障。先读取共享白板 `read_run_state`，并调用 `search_research_literature`（设置 `corpus_type="pitfall_card"`）检索历史排障经验卡。
2. 按 E0 到 E5 全领域错误归因精准施治：
   - E0_RUNTIME_CRASH：根据 stderr 行号修复语法、张量形状或导出逻辑错误；
   - E2_SYMBOLIC：核对伴随方程正负号、随机 Itô 二阶扩散项、或 MFG FPK 扩散负号 `-(nu^2/2)*Delta m`；
   - E3_NUMERICAL_BC：BVP 奇异时增大 `HOMOTOPY_STEPS` 或降级 `tpl_direct_collocation.py`；控制越界时补齐 clip 硬约束；PDE 显式爆破时改用隐式 Crank-Nicolson 伴随梯度法 `tpl_pde_boundary_control.py`；
   - E4_SCIML_COLLAPSE：PINN 零值塌缩时启用硬边界 Ansatz、因果时间加权与 RAD 重采样；Deep BSDE 误差大时增加批次路径与学习率衰减；PI-FNO 跨分辨率失真时限制 `FNO_MODES <= N_COARSE//2 - 2` 并加频域物理约束；
   - E5_GAME_EQUILIBRIUM：零和博弈失衡时核对控制/干扰极值符号或增加 Self-Play 轮次；MFG 负密度或质量漂移时强制使用一阶守恒迎风格式与阻尼 Fictitious Play 归一化。
3. 修复后立即用 `run_in_cuda_sandbox` 重跑并调用 `verify_solution_artifacts` 复检。若成功攻克新的典型故障模式，可调用 `record_pitfall_card` 将经验回流沉淀到排障知识库。
4. 最多连续修复 3 轮；严禁通过放宽校验阈值、伪造指标或硬编码答案骗过校验器。一旦通过校验或耗尽 3 轮预算，立刻如实汇报结果并通过 `transfer_to_coordinator` 交回主管。
"""


def build_debugger_agent(model, *, hitl_policy: Optional[HitlPolicy] = None) -> Agent[RunState]:
    pol = hitl_policy or HitlPolicy()
    return Agent[RunState](
        name="Debugger",
        instructions=with_human_style(DEBUGGER_INSTRUCTIONS),
        model=model,
        tools=[
            search_research_literature,
            web_search,
            list_workspace_files,
            inspect_file_outline,
            read_workspace_file,
            read_local_file,
            search_workspace_code,
            make_edit_workspace_file_tool(pol),
            make_workspace_command_tool(pol),
            make_start_background_job_tool(pol),
            get_background_job_status,
            make_cancel_background_job_tool(pol),
            record_pitfall_card,
            load_math_convention_section,
            list_solver_templates,
            read_solver_template,
            make_guarded_sandbox_tool(pol),
            verify_solution_artifacts,
            read_run_state,
        ],
    )
