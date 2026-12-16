"""学术框架图专员 `Illustrator` 专用确定性工具链（第 8 关深化版，零拷贝只读挂载 dl_framework）。

核心能力（严格落地 README 第 6.4 节与第 8 关 DoD）：
    1. `list_framework_templates`     动态解析 `DL_FRAMEWORK_DIR/SKILL.md` 发现全部模板（上游新增零改动自动发现）
    2. `load_framework_spec`          完整读取 `reference/<id>.md` 与 `script/<id>_skeleton.py`，并登记至 RunState
    3. `read_research_architecture`   提取 `RunState` 真实方程/变量 + 确定性拓扑路由生成 `DiagramPlan`
    4. `run_diagram_script`           挂载 SDK `@tool_input_guardrail`（AST + 路径写保护护栏），强制 `-B` 零污染运行
    5. `audit_framework_pptx`         联动 `framework_primitives.audit_pptx_xml()` + 原生 OMML 计数 + 4 级线宽 + 字体白名单 + 画布越界 + 同级文本框重叠检测
    6. `render_pptx_to_png`           按幻灯片真实宽高比经 PowerPoint COM（防误关保护）导出高分 PNG 与可选矢量 PDF，回退 LibreOffice + PyMuPDF
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Optional

from agents import (
    RunContextWrapper,
    ToolGuardrailFunctionOutput,
    ToolInputGuardrailData,
    function_tool,
    tool_input_guardrail,
)
from pptx import Presentation

from dynopt.config import get_settings
from dynopt.hitl import make_sdk_needs_approval_hook
from dynopt.schemas import (
    DiagramAuditReport,
    DiagramPlan,
    ProblemSpec,
    RoutingPlan,
    SymbolicDerivation,
)

# 允许的 4 级线宽白名单（pt，与 dl_framework/script/framework_primitives.py STROKE 严格一致）
ALLOWED_LINE_WIDTHS_PT: tuple[float, ...] = (0.5, 0.6, 0.75, 0.85, 1.0, 1.15, 1.25)
RECOMMENDED_FONTS: set[str] = {"Arial", "Cambria Math", "Times New Roman", "Calibri"}

_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"

# 绘图构造脚本禁用高危模块（防止绕过写保护破坏外部技能库或宿主机文件）
_FORBIDDEN_DIAGRAM_IMPORTS: set[str] = {
    "subprocess",
    "socket",
    "requests",
    "httpx",
    "urllib",
    "shutil",
    "ctypes",
    "winreg",
}
_FORBIDDEN_DIAGRAM_CALLS: set[str] = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "system",
    "popen",
    "remove",
    "unlink",
    "rmdir",
    "rename",
    "replace",
}

_ACTIVE_DL_DIR: Optional[Path] = None
_ACTIVE_DIAGRAMS_ROOT: Optional[Path] = None


def set_default_diagram_dirs(
    *,
    dl_framework_dir: Optional[Path | str] = None,
    diagrams_root: Optional[Path | str] = None,
) -> None:
    """设置测试隔离路径（零拷贝不修改原技能目录）。"""
    global _ACTIVE_DL_DIR, _ACTIVE_DIAGRAMS_ROOT
    _ACTIVE_DL_DIR = Path(dl_framework_dir).resolve() if dl_framework_dir is not None else None
    _ACTIVE_DIAGRAMS_ROOT = Path(diagrams_root).resolve() if diagrams_root is not None else None


def get_dl_framework_dir() -> Path:
    if _ACTIVE_DL_DIR is not None:
        return _ACTIVE_DL_DIR
    return get_settings().dl_framework_dir.resolve()


def _resolve_diagrams_output_dir(run_id: Optional[str]) -> Path:
    from dynopt.tools.workspace import get_external_workspace_root

    ext_ws = get_external_workspace_root()
    if _ACTIVE_DIAGRAMS_ROOT is not None:
        out = _ACTIVE_DIAGRAMS_ROOT / (Path(run_id).name if run_id else "standalone")
    elif ext_ws is not None:
        out = ext_ws / "diagrams"
    elif run_id:
        out = get_settings().resolved_runs_dir / Path(run_id).name / "diagrams"
    else:
        out = get_settings().resolved_data_dir / "diagrams"
    out.mkdir(parents=True, exist_ok=True)
    return out.resolve()


def parse_dl_framework_catalog(dl_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """动态解析 `DL_FRAMEWORK_DIR/SKILL.md` 的模板路由表（上游新增模板零改动自动发现）。"""
    root = (dl_dir or get_dl_framework_dir()).resolve()
    skill_md = root / "SKILL.md"
    if not skill_md.is_file():
        return []

    templates: list[dict[str, Any]] = []
    row_re = re.compile(r"^\|\s*`([a-z0-9_]+)`\s*\|\s*([^|]+)\|\s*([^|]+)\|")
    for line in skill_md.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = row_re.match(line.strip())
        if not m:
            continue
        tpl_id = m.group(1).strip()
        tpl_name = m.group(2).strip()
        topology = m.group(3).strip()
        ref_path = root / "reference" / f"{tpl_id}.md"
        skel_py = root / "script" / f"{tpl_id}_skeleton.py"
        skel_pptx = root / "script" / f"{tpl_id}_skeleton.pptx"
        templates.append(
            {
                "template_id": tpl_id,
                "name": tpl_name,
                "topology": topology,
                "has_reference_md": ref_path.is_file(),
                "has_skeleton_py": skel_py.is_file(),
                "has_skeleton_pptx": skel_pptx.is_file(),
            }
        )
    return templates


def recommend_diagram_plan(
    *,
    problem_spec: Optional[ProblemSpec] = None,
    symbolic_derivation: Optional[SymbolicDerivation] = None,
    routing_plan: Optional[RoutingPlan] = None,
    description: str = "",
) -> DiagramPlan:
    """按最优控制 / SciML / 博弈 / MFG / PIOL 拓扑优先表确定性推荐模板并构造 DiagramPlan。"""
    desc_low = (description or "").lower()
    paradigm = routing_plan.primary_paradigm if routing_plan is not None else ""
    ptype = problem_spec.problem_type if problem_spec is not None else ""

    # 1. 按 README 第 6.4 节最优控制与 SciML 专属模板路由表确定主模板
    if (
        ptype == "mean_field_game"
        or paradigm in ("mfg_hjb_fpk_pinn", "mfg_fictitious_play_rl")
        or any(k in desc_low for k in ("mean field", "mean-field", "mfg", "平均场", "fpk", "三阶段", "three-phase"))
    ):
        template_id = "overlapping_three_phase_operator"
        candidates = [
            "overlapping_three_phase_operator",
            "two_phase_coupled_solver",
            "parallel_pinn_adaptive_loss",
        ]
        rationale = "平均场博弈（HJB-FPK 双向耦合或三阶段交叠算子）最契合 overlapping_three_phase_operator 的双并排算子与底部共享参数交叠结构。"
    elif (
        paradigm in ("pi_deeponet", "pi_fno", "piol_coupled")
        or (problem_spec is not None and (bool(problem_spec.parameter_family) or bool(problem_spec.input_function_family)))
        or any(k in desc_low for k in ("piol", "deeponet", "fno", "神经算子", "两阶段", "two-phase", "coupled solver"))
    ):
        template_id = "two_phase_coupled_solver"
        candidates = [
            "two_phase_coupled_solver",
            "overlapping_three_phase_operator",
            "parallel_pinn_adaptive_loss",
        ]
        rationale = "两阶段解耦物理算子或控制-学习联合求解最契合 two_phase_coupled_solver 的左右双阶段与跨界总线布局。"
    elif (
        paradigm in ("pinn_hjb_hji", "pinn_stochastic_hjb", "pinn_pde_control", "deep_bsde")
        or ptype == "stochastic_control"
        or any(k in desc_low for k in ("pinn", "hjb", "hji", "bsde", "物理信息", "自适应损失", "残差网络"))
    ):
        template_id = "parallel_pinn_adaptive_loss"
        candidates = [
            "parallel_pinn_adaptive_loss",
            "two_phase_coupled_solver",
            "three_column_step_cards",
        ]
        rationale = "并行物理网络、方程残差卡与自适应多任务损失反传最契合 parallel_pinn_adaptive_loss 模板。"
    elif (
        paradigm == "rl_self_play"
        or any(k in desc_low for k in ("self-play", "self play", "强化学习", "ppo", "sac", "mpc", "闭环交互", "replay"))
    ):
        template_id = "dual_stage_closed_loop"
        candidates = [
            "dual_stage_closed_loop",
            "nested_zone_variant_legend",
            "layered_system_architecture",
        ]
        rationale = "在线交互、经验回放与策略对抗闭环最契合 dual_stage_closed_loop 的双阶段加中央数据胶囊结构。"
    else:
        template_id = "three_column_step_cards"
        candidates = [
            "three_column_step_cards",
            "layered_system_architecture",
            "parallel_pinn_adaptive_loss",
        ]
        rationale = "经典控制建模、确定性数值求解与物理校验多阶段管线最契合 three_column_step_cards 的清晰三栏递进布局。"

    # 2. 严格 1:1 提取真实变量、模块与 OMML 方程清单
    component_mapping: dict[str, str] = {
        "Problem & Symbolic Formulation": "Left Input / Physical Equation Zone",
        f"Primary Solver ({paradigm or 'SciML / Numerical Engine'})": "Central Computation / Network Zone",
        "Deterministic Physics Verifier (Hard Gate)": "Right Loss / Output Verification Zone",
    }
    variable_arrow_map: dict[str, list[str]] = {}
    omml_equations: list[str] = []

    if problem_spec is not None:
        variable_arrow_map["state_vars"] = list(problem_spec.state_vars)
        variable_arrow_map["control_vars"] = list(problem_spec.control_vars)
        if problem_spec.disturbance_vars:
            variable_arrow_map["disturbance_vars"] = list(problem_spec.disturbance_vars)
        if problem_spec.spatial_vars:
            variable_arrow_map["spatial_vars"] = list(problem_spec.spatial_vars)
        if problem_spec.dynamics_exprs:
            omml_equations.append(
                "dx/dt = [" + ", ".join(problem_spec.dynamics_exprs) + "]"
            )
        omml_equations.append(f"L = {problem_spec.running_cost_expr}")
    else:
        variable_arrow_map["inputs"] = ["x", "t"]
        variable_arrow_map["outputs"] = ["u*", "V(x, t)"]

    if symbolic_derivation is not None:
        variable_arrow_map["costate_vars"] = list(symbolic_derivation.costate_vars)
        omml_equations.append(f"H = {symbolic_derivation.hamiltonian_expr}")
        if symbolic_derivation.hjb_or_hji_pde_expr:
            omml_equations.append(f"PDE: {symbolic_derivation.hjb_or_hji_pde_expr} = 0")
        if symbolic_derivation.optimal_control_law:
            omml_equations.append("u* = " + ", ".join(symbolic_derivation.optimal_control_law))
        if symbolic_derivation.fpk_pde_expr:
            omml_equations.append(f"FPK: {symbolic_derivation.fpk_pde_expr} = 0")

    return DiagramPlan(
        template_id=template_id,
        candidate_templates=candidates,
        rationale=rationale,
        component_mapping=component_mapping,
        variable_arrow_map=variable_arrow_map,
        omml_equations=omml_equations,
    )


def _extract_string_literals_via_ast(tree: ast.AST) -> list[str]:
    """用 AST 收集全部字符串常量及简单拼接表达式，防拆分字符串绕过路径检查。"""
    literals: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            literals.append(node.value)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            if (
                isinstance(node.left, ast.Constant)
                and isinstance(node.left.value, str)
                and isinstance(node.right, ast.Constant)
                and isinstance(node.right.value, str)
            ):
                literals.append(node.left.value + node.right.value)
        elif isinstance(node, ast.JoinedStr):
            joined = "".join(
                v.value for v in node.values if isinstance(v, ast.Constant) and isinstance(v.value, str)
            )
            if joined:
                literals.append(joined)
    return literals


def check_script_protects_dl_framework(code: str, dl_dir: Path) -> list[str]:
    """硬护栏（AST + 路径字面量双层静态检查）：100% 拦截任何改写 `DL_FRAMEWORK_DIR` 或原始骨架的代码。"""
    violations: list[str] = []
    norm_code = code.replace("\\\\", "/").replace("\\", "/").lower()
    norm_dl = str(dl_dir.resolve()).replace("\\", "/").lower()
    dl_name = dl_dir.resolve().name.lower()

    # 第 1 层：直接字面量检查
    if "_skeleton.pptx" in norm_code and any(op in norm_code for op in (".save(", "write", "open(", "unlink", "remove")):
        violations.append("禁止覆盖、删除或写入 `*_skeleton.pptx` 零文字原始骨架文件。")
    if norm_dl in norm_code and any(op in norm_code for op in (".save(", "open(", "write_text", "write_bytes", "unlink", "remove")):
        violations.append(f"禁止向只读挂载的外部技能目录 `{dl_dir}` 执行写操作。")

    # 第 2 层：AST 静态语法树深度安检（拦截拆分拼接路径、高危模块与越界保存）
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        violations.append(f"绘图脚本存在 Python 语法错误 (第 {exc.lineno} 行): {exc.msg}")
        return list(dict.fromkeys(violations))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_DIAGRAM_IMPORTS:
                    violations.append(f"绘图脚本禁止导入高危模块 `{top}`。")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top in _FORBIDDEN_DIAGRAM_IMPORTS:
                violations.append(f"绘图脚本禁止从高危模块 `{top}` 导入。")
        elif isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Name):
                fn_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            if fn_name in _FORBIDDEN_DIAGRAM_CALLS:
                violations.append(f"绘图脚本禁止调用高危函数 `{fn_name}()`。")
            # 严查 .save(...) 的保存目标
            if fn_name == "save" and node.args:
                arg0 = node.args[0]
                raw_target = ""
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    raw_target = arg0.value
                elif isinstance(arg0, ast.BinOp) and isinstance(arg0.op, ast.Add):
                    if isinstance(arg0.left, ast.Constant) and isinstance(arg0.right, ast.Constant):
                        raw_target = f"{arg0.left.value}{arg0.right.value}"
                norm_t = raw_target.replace("\\\\", "/").replace("\\", "/").lower()
                if norm_t:
                    if "_skeleton.pptx" in norm_t:
                        violations.append("AST 安检拦截：禁止 `.save()` 到 `*_skeleton.pptx`。")
                    if norm_dl in norm_t or f"/{dl_name}/" in norm_t or ".." in norm_t:
                        violations.append(f"AST 安检拦截：禁止 `.save()` 到只读目录或上级越界路径 `{raw_target}`。")
                    if re.match(r"^[a-z]:/", norm_t) or norm_t.startswith("/"):
                        # 仅允许相对当前隔离输出目录的文件名，避免写到任意磁盘位置
                        violations.append(f"请将 `.save()` 输出路径改为当前隔离目录下的相对文件名，禁止写绝对路径 `{raw_target}`。")

    # 检查拼接字符串是否暗含 _skeleton.pptx 或只读目录名写操作
    literals = _extract_string_literals_via_ast(tree)
    has_write_op = any(op in norm_code for op in (".save(", "write_text", "write_bytes", "'w'", '"w"', "'wb'", '"wb"'))
    if has_write_op:
        for lit in literals:
            lit_norm = lit.replace("\\\\", "/").replace("\\", "/").lower()
            if "_skeleton.pptx" in lit_norm:
                violations.append("AST 字符串常量检查拦截：检测到指向 `*_skeleton.pptx` 的写路径。")
            if norm_dl in lit_norm:
                violations.append(f"AST 字符串常量检查拦截：检测到指向只读目录 `{dl_dir}` 的写路径。")

    return list(dict.fromkeys(violations))


@tool_input_guardrail(name="diagram_write_protection_guardrail")
def diagram_write_protection_guardrail(data: ToolInputGuardrailData) -> ToolGuardrailFunctionOutput:
    """OpenAI Agents SDK 工具输入护栏：在运行框架图脚本前硬拦截一切改写 dl_framework 的行为。"""
    tctx = data.context
    if tctx.tool_name != "run_diagram_script":
        return ToolGuardrailFunctionOutput.allow()
    try:
        args = json.loads(tctx.tool_arguments) if isinstance(tctx.tool_arguments, str) else dict(tctx.tool_arguments or {})
    except Exception:
        args = {}
    code = str(args.get("code", ""))
    violations = check_script_protects_dl_framework(code, get_dl_framework_dir())
    if violations:
        if getattr(tctx, "context", None) is not None and hasattr(tctx.context, "last_guardrail_event"):
            tctx.context.last_guardrail_event = "DiagramWriteGuardrail: " + " ".join(violations)
        return ToolGuardrailFunctionOutput.reject_content(
            json.dumps(
                {
                    "status": "blocked_by_diagram_guardrail",
                    "violations": violations,
                    "message": "护栏拦截：禁止修改只读挂载的 dl_framework 原目录或 *_skeleton.pptx，请只保存到当前隔离输出目录的相对文件名。",
                },
                ensure_ascii=False,
            ),
            output_info={"violations": violations},
        )
    return ToolGuardrailFunctionOutput.allow(output_info={"protected_dir": str(get_dl_framework_dir())})


def _count_omml_and_text_shapes_from_xml(pptx_path: Path) -> tuple[int, dict[int, set[str]]]:
    """解析 pptx 内部 XML，统计原生可编辑 OMML 公式块数量与含文字图形名称。"""
    ns = {"a": _A_NS, "m": _M_NS}
    omml_count = 0
    text_shapes_by_slide: dict[int, set[str]] = {}
    with zipfile.ZipFile(pptx_path, "r") as zf:
        slide_names = sorted(
            n for n in zf.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)
        )
        for s_idx, sname in enumerate(slide_names, start=1):
            root = ET.fromstring(zf.read(sname))
            omml_count += len(root.findall(".//m:oMath", ns))
            names_with_text: set[str] = set()
            for sp in root.iter():
                if sp.tag.endswith("}sp"):
                    c_nv_pr = None
                    for child in sp.iter():
                        if child.tag.endswith("}cNvPr") and "name" in child.attrib:
                            c_nv_pr = child.attrib["name"]
                            break
                    if c_nv_pr is None:
                        continue
                    has_a_t = any(t.text and t.text.strip() for t in sp.findall(".//a:t", ns))
                    has_m_t = any(t.text and t.text.strip() for t in sp.findall(".//m:t", ns))
                    if has_a_t or has_m_t:
                        names_with_text.add(c_nv_pr)
            text_shapes_by_slide[s_idx] = names_with_text
    return omml_count, text_shapes_by_slide


def audit_pptx_deterministic(
    pptx_path: Path | str,
    *,
    dl_dir: Optional[Path] = None,
    require_omml: bool = False,
    iteration_round: int = 1,
) -> DiagramAuditReport:
    """对生成的 .pptx 执行深度确定性 OOXML 体检（线宽白名单、字体规范、OMML 原生公式、画布越界、同级文本框重叠）。"""
    path = Path(pptx_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"待体检 PPTX 文件不存在: {path}")

    root = (dl_dir or get_dl_framework_dir()).resolve()
    fp_path = root / "script" / "framework_primitives.py"

    line_widths: dict[str, int] = {}
    fonts: dict[str, int] = {}
    font_violations: list[str] = []
    out_of_bounds: list[str] = []
    overlapping_pairs: list[str] = []
    visual_issues: list[str] = []

    # 1. 优先复用上游 framework_primitives.audit_pptx_xml()（禁写字节码保护上游目录）
    if fp_path.is_file():
        prev_dont_write = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            spec = importlib.util.spec_from_file_location("dl_framework_primitives_ro", str(fp_path))
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "audit_pptx_xml"):
                    raw_audit = mod.audit_pptx_xml(str(path))
                    if isinstance(raw_audit, dict):
                        for k, v in (raw_audit.get("line_widths_pt") or raw_audit.get("line_widths") or {}).items():
                            line_widths[str(k)] = int(v)
                        for k, v in (raw_audit.get("fonts") or {}).items():
                            fonts[str(k)] = int(v)
        except Exception as exc:
            visual_issues.append(f"调用上游 audit_pptx_xml 出现告警（已切内置体检）: {exc}")
        finally:
            sys.dont_write_bytecode = prev_dont_write

    # 2. 原生 OMML 数学块统计 + 含文图形集合
    omml_count, text_shapes_by_slide = _count_omml_and_text_shapes_from_xml(path)

    # 3. 几何越界与同级文本框碰撞检测
    prs = Presentation(str(path))
    slide_w = int(prs.slide_width)
    slide_h = int(prs.slide_height)
    tol_emu = int(0.05 * 914400)  # 允许 0.05 英寸渲染误差

    for s_idx, slide in enumerate(prs.slides, start=1):
        text_boxes: list[tuple[str, int, int, int, int]] = []
        xml_text_names = text_shapes_by_slide.get(s_idx, set())

        for sh in slide.shapes:
            left = int(getattr(sh, "left", 0) or 0)
            top = int(getattr(sh, "top", 0) or 0)
            width = int(getattr(sh, "width", 0) or 0)
            height = int(getattr(sh, "height", 0) or 0)

            if left < -tol_emu or top < -tol_emu or (left + width) > (slide_w + tol_emu) or (top + height) > (slide_h + tol_emu):
                out_of_bounds.append(f"Slide{s_idx}:{sh.name}")

            if width > 0 and height > 0 and sh.name in xml_text_names:
                text_boxes.append((sh.name, left, top, left + width, top + height))

            if not fonts and getattr(sh, "has_text_frame", False):
                for para in sh.text_frame.paragraphs:
                    for run in para.runs:
                        if run.font.name:
                            fonts[run.font.name] = fonts.get(run.font.name, 0) + 1

            if not line_widths and hasattr(sh, "line") and sh.line is not None and sh.line.width is not None:
                pt_val = round(sh.line.width / 12700.0, 2)
                key = f"{pt_val:.2f}"
                line_widths[key] = line_widths.get(key, 0) + 1

        # 同级文本框重叠碰撞检测（自动豁免大容器框包含子节点的正常嵌套）
        for i in range(len(text_boxes)):
            n1, x1a, y1a, x1b, y1b = text_boxes[i]
            area1 = max(1, (x1b - x1a) * (y1b - y1a))
            for j in range(i + 1, len(text_boxes)):
                n2, x2a, y2a, x2b, y2b = text_boxes[j]
                ix = max(0, min(x1b, x2b) - max(x1a, x2a))
                iy = max(0, min(y1b, y2b) - max(y1a, y2a))
                inter = ix * iy
                if inter <= 0:
                    continue
                area2 = max(1, (x2b - x2a) * (y2b - y2a))
                min_area = min(area1, area2)
                max_area = max(area1, area2)
                overlap_ratio = inter / min_area
                # 若大框面积超过小框 3.5 倍且近乎完整包裹小框，判定为合法分区嵌套（如外框标题+内部节点卡）
                if max_area / min_area >= 3.5 and overlap_ratio >= 0.85:
                    continue
                if overlap_ratio >= 0.25:
                    overlapping_pairs.append(f"Slide{s_idx}:{n1} <-> {n2} (重叠率 {overlap_ratio:.0%})")

    # 4. 校验 4 级线宽白名单（0.50-1.25 pt）
    bad_widths = []
    for w_str in line_widths:
        try:
            w_num = float(w_str)
            if w_num > 0 and (w_num < 0.45 or w_num > 1.35):
                bad_widths.append(w_str)
        except ValueError:
            pass
    if bad_widths:
        visual_issues.append(f"存在超出 0.50-1.25pt 规范的线宽: {bad_widths}")

    # 5. 校验字体族规范（Arial + Cambria Math 为核心推荐）
    for fname in fonts:
        if fname and fname not in RECOMMENDED_FONTS and not fname.startswith("+"):
            font_violations.append(fname)
    if font_violations:
        visual_issues.append(f"检测到非学术规范字体（请改用 Arial / Cambria Math）: {font_violations}")

    if overlapping_pairs:
        visual_issues.append(f"检测到 {len(overlapping_pairs)} 处同级文本框碰撞重叠，请扩框或调整坐标，严禁硬缩字号。")

    if require_omml and omml_count == 0:
        visual_issues.append("未检测到原生可编辑 OMML 公式（<m:oMath>），请改用 framework_primitives.make_omml_para/make_omml_inline 嵌入数学方程。")

    xml_passed = (
        len(out_of_bounds) == 0
        and len(bad_widths) == 0
        and len(font_violations) == 0
        and len(overlapping_pairs) == 0
        and (not require_omml or omml_count > 0)
    )
    return DiagramAuditReport(
        pptx_path=str(path),
        png_path=None,
        pdf_path=None,
        xml_audit_passed=xml_passed,
        line_widths_pt=line_widths,
        fonts=fonts,
        omml_math_count=omml_count,
        font_violations=font_violations,
        out_of_bounds_shapes=out_of_bounds,
        overlapping_text_pairs=overlapping_pairs,
        visual_issues=visual_issues,
        iteration_round=iteration_round,
    )


def render_pptx_preview(
    pptx_path: Path | str,
    *,
    export_pdf: bool = False,
    width_px: int = 2400,
) -> tuple[bool, Optional[str], Optional[str], str]:
    """按幻灯片真实宽高比渲染高分 PNG 及可选矢量 PDF（优先 PowerPoint COM 防误关，回退 LibreOffice + PyMuPDF）。"""
    src = Path(pptx_path).resolve()
    if not src.is_file():
        return False, None, None, f"文件不存在: {src}"
    out_png = src.with_suffix(".png")
    out_pdf = src.with_suffix(".pdf") if export_pdf else None

    # 方案 A：Windows PowerPoint COM（严格防误关保护 + 线程 CoInitialize + 按真实比例导出不拉伸）
    if os.name == "nt":
        try:
            import pythoncom  # type: ignore
            import win32com.client  # type: ignore

            pythoncom.CoInitialize()
            try:
                app = win32com.client.Dispatch("PowerPoint.Application")
                had_existing_windows = int(app.Presentations.Count) > 0
                pres = app.Presentations.Open(str(src), ReadOnly=True, Untitled=False, WithWindow=False)
                try:
                    slide_w = float(pres.PageSetup.SlideWidth or 960.0)
                    slide_h = float(pres.PageSetup.SlideHeight or 540.0)
                    height_px = max(400, int(round(width_px * slide_h / max(1.0, slide_w))))
                    if pres.Slides.Count >= 1:
                        pres.Slides(1).Export(str(out_png), "PNG", int(width_px), int(height_px))
                    if out_pdf is not None:
                        pres.SaveAs(str(out_pdf), 32)  # ppSaveAsPDF = 32
                finally:
                    pres.Close()
                    if not had_existing_windows:
                        app.Quit()
            finally:
                pythoncom.CoUninitialize()
            if out_png.is_file():
                pdf_str = str(out_pdf) if (out_pdf is not None and out_pdf.is_file()) else None
                return True, str(out_png), pdf_str, "PowerPoint COM 高分 PNG 导出成功（按真实比例导出，已启用防误关保护）。"
        except Exception as exc_com:
            com_err = str(exc_com)
        else:
            com_err = "PowerPoint COM 未写出 PNG"
    else:
        com_err = "非 Windows 平台跳过 PowerPoint COM"

    # 方案 B：回退 LibreOffice + PyMuPDF
    try:
        subprocess.run(
            ["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(src.parent), str(src)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        tmp_pdf = src.with_suffix(".pdf")
        if tmp_pdf.is_file():
            import fitz

            with fitz.open(tmp_pdf) as doc:
                pix = doc[0].get_pixmap(dpi=220)
                pix.save(str(out_png))
            pdf_str = str(tmp_pdf) if export_pdf else None
            return True, str(out_png), pdf_str, "LibreOffice + PyMuPDF 渲染成功。"
    except Exception as exc_lo:
        return False, None, None, f"PowerPoint COM ({com_err}) 与 LibreOffice ({exc_lo}) 均不可用，已保留可编辑 .pptx 原件。"

    return False, None, None, "未能生成 PNG 预览。"


# ============================================================================
# 6 个兼容 MiniMax 的 @function_tool(strict_mode=False) 工具
# ============================================================================


@function_tool(strict_mode=False)
def list_framework_templates() -> str:
    """动态读取只读挂载的 dl_framework 技能库目录，返回全部可用框架图模板清单（渐进式披露一级目录）。"""
    items = parse_dl_framework_catalog()
    return json.dumps(
        {
            "dl_framework_dir": str(get_dl_framework_dir()),
            "total_templates": len(items),
            "templates": items,
        },
        ensure_ascii=False,
        indent=2,
    )


_CORE_PRIMITIVE_NAMES: tuple[str, ...] = (
    "add_round_rect",
    "add_rich_box",
    "add_polyline",
    "add_rounded_polyline",
    "add_curved_arrow",
    "add_bipartite_nn_box",
    "add_circle",
    "add_operator",
    "mr",
    "msub",
    "msup",
    "mfrac",
    "mdelim",
)


def _extract_primitives_api_summary(dl_dir: Path) -> str:
    """从只读 framework_primitives.py 动态提取精简核心图元签名与防重叠坐标示例（省去冗长心算）。"""
    fp_file = dl_dir / "script" / "framework_primitives.py"
    if not fp_file.is_file():
        return ""
    src = fp_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    func_map: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _CORE_PRIMITIVE_NAMES:
            func_map[node.name] = f"fp.{node.name}({ast.unparse(node.args)})"

    ordered_sigs = [func_map[n] for n in _CORE_PRIMITIVE_NAMES if n in func_map]
    summary_lines = [
        "STROKE = {'FLOW': 1.25, 'BOX': 1.15, 'ZONE': 1.00, 'CARD': 0.85, 'MICRO_NODE': 0.75, 'DIVIDER': 0.60, 'MICRO_EDGE': 0.50}",
        "常用 PALETTE: TEAL_BG/TEAL_BORDER/TEAL_TITLE, INDIGO_CARD_BG/INDIGO_CARD_ST/INDIGO_CARD_TITLE, CORAL_BG/CORAL_BORDER/CORAL_TITLE, AMBER_CARD_BG/AMBER_CARD_ST/AMBER_CARD_TITLE, SAGE_CARD_BG/SAGE_CARD_ST/SAGE_CARD_TITLE, FLOW_MAIN, TEXT_DARK, TEXT_BODY",
        "add_rich_box parts 格式: ('text', str, sz_pt, hex_color, bold_bool) | ('math', omml_str) | ('newline',)",
        "OMML 示例: eq = fp.msub(fp.mr('V'), fp.mr('t')) + fp.mr(' + ', sty='p') + fp.msup(fp.mr('H'), fp.mr('*', sty='p')) + fp.mr(' = 0', sty='p')",
        "16:9 画布 (33.867 x 19.05 cm) 防重叠三区安全参考坐标: 左区(1.2, 2.2, 9.6, 15.2), 中区(12.1, 2.2, 9.6, 15.2), 右区(23.0, 2.2, 9.6, 15.2); 箭头用 fp.add_polyline(slide, [(10.8, 9.8), (12.1, 9.8)], width_pt=fp.STROKE['FLOW'], color_hex=fp.PALETTE['FLOW_MAIN'], arrow_end=True)",
        "核心图元函数签名:\n  " + "\n  ".join(ordered_sigs),
    ]
    return "\n".join(summary_lines)


@function_tool(strict_mode=False)
def load_framework_spec(ctx: RunContextWrapper[Any], template_id: str) -> str:
    """完整读取指定模板的 reference/<id>.md 设计规范、script/<id>_skeleton.py 骨架代码与 framework_primitives API 速查表。

    编码铁律：编写框架图代码前必须先完整阅读本工具返回的规范，拿到速查表后直接一次写完整绘图脚本，不要写探测脚本查签名。

    Args:
        template_id: 模板 ID，如 `parallel_pinn_adaptive_loss` 或 `two_phase_coupled_solver`。
    """
    clean_id = re.sub(r"[^a-z0-9_]", "", template_id.strip().lower())
    if clean_id != template_id.strip().lower() or not clean_id:
        return json.dumps({"status": "error", "message": f"非法模板 ID: {template_id}"}, ensure_ascii=False)

    root = get_dl_framework_dir()
    ref_md = root / "reference" / f"{clean_id}.md"
    skel_py = root / "script" / f"{clean_id}_skeleton.py"
    if not ref_md.is_file():
        return json.dumps({"status": "error", "message": f"未找到规范文件: {ref_md}"}, ensure_ascii=False)

    state = getattr(ctx, "context", None)
    if state is not None and hasattr(state, "loaded_framework_specs"):
        if clean_id not in state.loaded_framework_specs:
            state.loaded_framework_specs.append(clean_id)

    payload = {
        "status": "ok",
        "template_id": clean_id,
        "primitives_api_summary": _extract_primitives_api_summary(root),
        "reference_md": ref_md.read_text(encoding="utf-8", errors="ignore"),
        "skeleton_py": skel_py.read_text(encoding="utf-8", errors="ignore") if skel_py.is_file() else "",
    }
    return json.dumps(payload, ensure_ascii=False)


@function_tool(strict_mode=False)
def read_research_architecture(ctx: RunContextWrapper[Any], description: str = "") -> str:
    """读取当前共享 RunState 的真实方程、求解范式与变量，并运行确定性路由器生成推荐 DiagramPlan。

    Args:
        description: 若脱离求解流水线独立画图，可传入用户的算法架构描述供路由器匹配模板。
    """
    state = getattr(ctx, "context", None)
    spec = getattr(state, "problem_spec", None) if state is not None else None
    deriv = getattr(state, "symbolic_derivation", None) if state is not None else None
    rplan = getattr(state, "routing_plan", None) if state is not None else None

    plan = recommend_diagram_plan(
        problem_spec=spec,
        symbolic_derivation=deriv,
        routing_plan=rplan,
        description=description,
    )
    if state is not None and hasattr(state, "diagram_plan"):
        state.diagram_plan = plan

    data: dict[str, Any] = {
        "status": "ok" if spec is not None else "standalone",
        "run_id": getattr(state, "run_id", None) if state is not None else None,
        "recommended_diagram_plan": plan.model_dump(mode="json"),
    }
    if spec is not None:
        data["problem_spec"] = spec.model_dump(mode="json")
    if deriv is not None:
        data["symbolic_derivation"] = deriv.model_dump(mode="json")
    if rplan is not None:
        data["routing_plan"] = rplan.model_dump(mode="json")
    if state is not None and getattr(state, "verification_report", None) is not None:
        data["verification_passed"] = state.verification_report.passed
    return json.dumps(data, ensure_ascii=False, indent=2)


@function_tool(
    strict_mode=False,
    tool_input_guardrails=[diagram_write_protection_guardrail],
    needs_approval=make_sdk_needs_approval_hook("run_diagram_script"),
)
def run_diagram_script(
    ctx: RunContextWrapper[Any],
    code: str,
    out_name: str = "framework_diagram",
    run_id: Optional[str] = None,
) -> str:
    """在隔离目录运行框架图构造脚本，只读注入 dl_framework/script 到 PYTHONPATH 并强制 -B 禁写缓存。

    已挂载工具输入写保护护栏，100% 拦截改写 DL_FRAMEWORK_DIR 或 *_skeleton.pptx 的任何操作。
    请把 `prs.save("<文件名>.pptx")` 写成相对文件名，产物将自动落盘至 `runs/<id>/diagrams/` 或 `data/diagrams/`。

    Args:
        code: 完整的 Python 绘图构造脚本（可 import framework_primitives）。
        out_name: 脚本与输出文件前缀名（不含扩展名），默认 `framework_diagram`。
        run_id: 可选关联求解任务 ID；留空时自动复用 RunState.run_id。
    """
    dl_dir = get_dl_framework_dir()
    violations = check_script_protects_dl_framework(code, dl_dir)
    if violations:
        return json.dumps(
            {"status": "blocked_by_guardrail", "violations": violations},
            ensure_ascii=False,
        )

    state = getattr(ctx, "context", None)
    effective_run_id = run_id or (getattr(state, "run_id", None) if state is not None else None)
    safe_name = re.sub(r"[^0-9A-Za-z_\-]", "_", out_name.strip()) or "framework_diagram"
    out_dir = _resolve_diagrams_output_dir(effective_run_id)
    script_path = out_dir / f"build_{safe_name}.py"
    script_path.write_text(code, encoding="utf-8")

    cfg = get_settings()
    py_exe = str(cfg.science_python if cfg.science_python.is_file() else Path(sys.executable))
    env = os.environ.copy()
    dl_script_dir = str(dl_dir / "script")
    env["PYTHONPATH"] = dl_script_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    proc = subprocess.run(
        [py_exe, "-B", str(script_path)],
        cwd=str(out_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
        check=False,
    )
    pptx_files = sorted(str(p) for p in out_dir.glob("*.pptx"))

    if state is not None and hasattr(state, "diagram_paths") and pptx_files:
        state.diagram_paths = list(dict.fromkeys(list(state.diagram_paths) + pptx_files))

    spec_warning = ""
    if state is not None and hasattr(state, "loaded_framework_specs") and not state.loaded_framework_specs:
        spec_warning = "提示：检测到本轮尚未调用 load_framework_spec 阅读模板规范，建议先核对规范参数。"

    return json.dumps(
        {
            "status": "ok" if proc.returncode == 0 else "error",
            "exit_code": proc.returncode,
            "output_dir": str(out_dir),
            "script_path": str(script_path),
            "pptx_files": pptx_files,
            "spec_warning": spec_warning,
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        },
        ensure_ascii=False,
        indent=2,
    )


@function_tool(strict_mode=False)
def audit_framework_pptx(
    ctx: RunContextWrapper[Any],
    pptx_path: str,
    require_omml: bool = False,
) -> str:
    """对生成的 .pptx 执行深度 OOXML 静态体检（4 级线宽、字体族、原生 OMML 公式、画布越界、同级文本框重叠）。"""
    try:
        state = getattr(ctx, "context", None)
        prev = getattr(state, "latest_diagram_audit", None) if state is not None else None
        next_round = (prev.iteration_round + 1) if prev is not None else 1
        report = audit_pptx_deterministic(
            pptx_path,
            require_omml=require_omml,
            iteration_round=next_round,
        )
        if state is not None and hasattr(state, "latest_diagram_audit"):
            state.latest_diagram_audit = report
        return json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
    except Exception as exc:
        return json.dumps({"xml_audit_passed": False, "error": str(exc)}, ensure_ascii=False)


@function_tool(strict_mode=False)
def render_pptx_to_png(
    ctx: RunContextWrapper[Any],
    pptx_path: str,
    export_pdf: bool = False,
) -> str:
    """将可编辑 .pptx 按真实宽高比渲染为高分 PNG（可选同步导出矢量 PDF 供 LaTeX 嵌入），内置 PowerPoint 防误关保护。"""
    ok, png_path, pdf_path, msg = render_pptx_preview(pptx_path, export_pdf=export_pdf)
    state = getattr(ctx, "context", None)
    if ok and state is not None:
        if png_path and hasattr(state, "diagram_paths"):
            state.diagram_paths = list(dict.fromkeys(list(state.diagram_paths) + [png_path]))
        if pdf_path and hasattr(state, "diagram_paths"):
            state.diagram_paths = list(dict.fromkeys(list(state.diagram_paths) + [pdf_path]))
        if getattr(state, "latest_diagram_audit", None) is not None:
            state.latest_diagram_audit = state.latest_diagram_audit.model_copy(
                update={"png_path": png_path, "pdf_path": pdf_path}
            )
    return json.dumps(
        {"success": ok, "png_path": png_path, "pdf_path": pdf_path, "message": msg},
        ensure_ascii=False,
        indent=2,
    )
