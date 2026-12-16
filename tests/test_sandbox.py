"""第 3 关零 Token 隔离单元测试：CUDA 沙盒安全防御（AST + Path Jail + 超时强杀）+ 6 套白盒模板协议。

工程铁律：
    - 全部在 `tmp_path` 中运行，绝不污染真实 `runs/` 与 `data/`；
    - 0 网络请求、0 Token 消耗。
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from agents import FunctionTool
from agents.tool_context import ToolContext

from dynopt.sandbox import (
    LocalCudaSandbox,
    STANDARD_ARTIFACT_FILES,
    audit_python_code,
    list_solver_templates,
    read_solver_template,
    run_in_cuda_sandbox,
    set_default_sandbox,
)
from dynopt.sandbox.runner import _build_scrubbed_env

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEMPLATES_DIR = PROJECT_ROOT / "templates"


def _make_sandbox(tmp_path: Path) -> LocalCudaSandbox:
    return LocalCudaSandbox(
        science_python=Path(sys.executable),
        runs_dir=tmp_path / "runs",
        default_timeout_seconds=30.0,
    )


def _load_policy_module(policy_path: Path):
    spec = importlib.util.spec_from_file_location("test_policy_eval", str(policy_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# 1. 安全防御测试：AST 静态白名单 + 运行时 Path Jail + 超时强杀 + 环境变量脱敏
# ============================================================================


@pytest.mark.parametrize(
    "malicious_code",
    [
        "import subprocess\nsubprocess.run(['dir'])",
        "import os\nos.system('whoami')",
        "import socket\ns = socket.socket()",
        "import requests\nrequests.get('https://example.com')",
        "import shutil\nshutil.rmtree('artifacts')",
        "eval('1 + 1')",
        "exec('x = 1')",
        "().__class__.__bases__[0].__subclasses__()",
        r"open(r'E:\agentlearning\.env').read()",
        "from pathlib import Path\nPath('../README.md').read_text()",
    ],
)
def test_ast_guard_blocks_dangerous_code_and_literals(malicious_code: str) -> None:
    """第一道防线：AST 静态安检必须 100% 拦截高危模块、反射逃逸与显式敏感路径。"""
    audit = audit_python_code(malicious_code)
    assert audit.safe is False
    assert len(audit.violations) >= 1


def test_runtime_path_jail_blocks_obfuscated_read_and_write_escape(tmp_path: Path) -> None:
    """第二道防线：即使恶意代码用字符拼接绕过 AST 静态字面量检查，运行时 Path Jail 也必须拦截！"""
    sandbox = _make_sandbox(tmp_path)
    secret_file = tmp_path / "secret_outside.txt"
    secret_file.write_text("TOP_SECRET_VALUE", encoding="utf-8")

    # 攻击 A：用 chr() 拼接隐藏的外部路径企图读取沙盒外文件
    encoded_path = ", ".join(str(ord(ch)) for ch in str(secret_file))
    attack_read = f"""
from pathlib import Path
target = "".join(chr(c) for c in [{encoded_path}])
data = Path(target).read_text(encoding="utf-8")
print("LEAKED:", data)
"""
    res_read = sandbox.execute(attack_read, run_id="atk_read", timeout_seconds=15.0)
    assert res_read.success is False
    assert res_read.blocked_by_security is True
    assert "TOP_SECRET_VALUE" not in res_read.stdout_tail
    assert any("PathJail" in v for v in res_read.security_violations)

    # 攻击 B：企图通过 Path.resolve().parent 逃出沙盒往外部写文件
    pwned_file = tmp_path / "runs" / "pwned_outside.txt"
    attack_write = """
from pathlib import Path
outside = Path(".").resolve().parent / "pwned_outside.txt"
outside.write_text("HACKED", encoding="utf-8")
"""
    res_write = sandbox.execute(attack_write, run_id="atk_write", timeout_seconds=15.0)
    assert res_write.success is False
    assert res_write.blocked_by_security is True
    assert not pwned_file.exists()


def test_timeout_kills_infinite_loop_process_tree(tmp_path: Path) -> None:
    """第三道防线：死循环代码必须在超时后被强杀进程树，绝不卡死。"""
    sandbox = _make_sandbox(tmp_path)
    infinite_code = """
import time
while True:
    time.sleep(0.1)
"""
    res = sandbox.execute(infinite_code, run_id="atk_loop", timeout_seconds=1.5)
    assert res.success is False
    assert res.timed_out is True
    assert res.wall_time_sec < 8.0
    assert "Timeout" in res.stderr_tail


def test_scrubbed_env_strips_api_keys(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """第四道防线：子进程环境必须彻底剥离 API 密钥，防止任何库间接读取。"""
    monkeypatch.setenv("MINIMAX_API_KEY", "sk-never-pass-to-sandbox")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-never-pass-either")
    monkeypatch.setenv("LLM_API_KEY", "sk-secret-llm")

    env = _build_scrubbed_env(tmp_path, gpu_memory_fraction=0.7)
    for k in env:
        assert "MINIMAX" not in k.upper()
        assert "SILICONFLOW" not in k.upper()
        assert "API_KEY" not in k.upper()
    assert env["MPLBACKEND"] == "Agg"


# ============================================================================
# 2. 六套极简白盒模板结构与三件套产物协议测试
# ============================================================================


def test_all_6_templates_pass_ast_and_have_standard_three_zones() -> None:
    """全部 6 套基础白盒模板必须通过 AST 安检并严格包含三段标记。"""
    expected_templates = [
        "tpl_lqr_riccati.py",
        "tpl_bvp_pmp.py",
        "tpl_direct_collocation.py",
        "tpl_pinn_hjb_hji.py",
        "tpl_rl_control_game.py",
        "tpl_plot_report.py",
    ]
    for name in expected_templates:
        path = TEMPLATES_DIR / name
        assert path.is_file(), f"缺少白盒模板: {name}"
        source = path.read_text(encoding="utf-8")
        assert "# [FIXED_IMPORTS_AND_IO]" in source
        assert "# [AGENT_EDIT_ZONE]" in source
        assert "# [END_AGENT_EDIT_ZONE]" in source
        assert "# [FIXED_SOLVER_DRIVER]" in source
        audit = audit_python_code(source)
        assert audit.safe is True, f"模板 {name} 未通过 AST 安检: {audit.violations}"


def test_lqr_bvp_collocation_and_plot_templates_execute_with_standard_artifacts(tmp_path: Path) -> None:
    """实测在临时沙盒中运行 LQR、BVP、Direct Collocation 与 Plot 模板，验证标准三件套与策略导出。"""
    sandbox = _make_sandbox(tmp_path)

    # 1. LQR Riccati 模板：验证三件套 + J_total 与 V0_analytic 精确一致 + policy_eval 独立可调
    lqr_code = (TEMPLATES_DIR / "tpl_lqr_riccati.py").read_text(encoding="utf-8")
    res_lqr = sandbox.execute(lqr_code, run_id="unit_lqr", timeout_seconds=30.0)
    assert res_lqr.success is True, res_lqr.stderr_tail
    for fname in STANDARD_ARTIFACT_FILES:
        assert res_lqr.artifacts_present[fname] is True
    assert res_lqr.metrics is not None
    assert res_lqr.metrics["solver_status"] == "converged"
    assert abs(res_lqr.metrics["J_total"] - res_lqr.metrics["V0_analytic"]) < 1e-3

    # 独立导入 policy_eval.py 验证 eval_policy(x, t) -> (u, d)
    policy_mod = _load_policy_module(Path(res_lqr.artifacts_dir) / "policy_eval.py")
    u_val, d_val = policy_mod.eval_policy(np.array([1.0, 0.0]), 0.0)
    assert u_val.shape == (1,)
    assert d_val.shape == (0,)
    assert np.all(np.isfinite(u_val))

    # 2. 在同一 run_id 目录下运行 Matplotlib 绘图模板，验证自动产出 PNG 图像
    plot_code = (TEMPLATES_DIR / "tpl_plot_report.py").read_text(encoding="utf-8")
    res_plot = sandbox.execute(plot_code, run_id="unit_lqr", timeout_seconds=30.0)
    assert res_plot.success is True, res_plot.stderr_tail
    assert len(res_plot.figure_files) >= 2
    assert all(Path(p).is_file() for p in res_plot.figure_files)

    # 3. BVP-PMP 同伦延拓模板
    bvp_code = (TEMPLATES_DIR / "tpl_bvp_pmp.py").read_text(encoding="utf-8")
    res_bvp = sandbox.execute(bvp_code, run_id="unit_bvp", timeout_seconds=30.0)
    assert res_bvp.success is True, res_bvp.stderr_tail
    assert all(res_bvp.artifacts_present.values())
    assert res_bvp.metrics["solver_status"] == "converged"

    # 4. Direct Collocation 饱和控制模板（验证控制零越界）
    col_code = (TEMPLATES_DIR / "tpl_direct_collocation.py").read_text(encoding="utf-8")
    res_col = sandbox.execute(col_code, run_id="unit_col", timeout_seconds=45.0)
    assert res_col.success is True, res_col.stderr_tail
    assert all(res_col.artifacts_present.values())
    assert res_col.metrics["control_violation_max"] <= 1e-6


# ============================================================================
# 3. @function_tool MiniMax 兼容铁律与零 Token 调用测试
# ============================================================================


def test_sandbox_tools_follow_minimax_rules_and_reject_traversal(tmp_path: Path) -> None:
    """验证 3 个沙盒工具满足 strict_json_schema=False + ASCII，且零 Token 调用正常。"""
    for tool in (list_solver_templates, read_solver_template, run_in_cuda_sandbox):
        assert isinstance(tool, FunctionTool)
        assert tool.strict_json_schema is False
        assert tool.name.isascii()

    sandbox = _make_sandbox(tmp_path)
    set_default_sandbox(sandbox, templates_dir=TEMPLATES_DIR)
    try:
        # 1. 列出模板
        ctx_list = ToolContext(context=None, tool_name=list_solver_templates.name, tool_call_id="c1", tool_arguments="{}")
        list_out = json.loads(asyncio.run(list_solver_templates.on_invoke_tool(ctx_list, "{}")))
        assert len(list_out["templates"]) == 10

        # 2. 尝试路径穿越读模板 -> 必须拦截
        bad_args = json.dumps({"template_name": "../README.md"})
        ctx_bad = ToolContext(context=None, tool_name=read_solver_template.name, tool_call_id="c2", tool_arguments=bad_args)
        bad_out = json.loads(asyncio.run(read_solver_template.on_invoke_tool(ctx_bad, bad_args)))
        assert bad_out["status"] == "error"

        # 3. 合法读取并执行 LQR 模板
        read_args = json.dumps({"template_name": "tpl_lqr_riccati.py"})
        ctx_read = ToolContext(context=None, tool_name=read_solver_template.name, tool_call_id="c3", tool_arguments=read_args)
        tpl_text = asyncio.run(read_solver_template.on_invoke_tool(ctx_read, read_args))
        assert "# [AGENT_EDIT_ZONE]" in tpl_text

        run_args = json.dumps({"code": tpl_text, "run_id": "tool_lqr_ok", "timeout_seconds": 30.0})
        ctx_run = ToolContext(context=None, tool_name=run_in_cuda_sandbox.name, tool_call_id="c4", tool_arguments=run_args)
        run_out = json.loads(asyncio.run(run_in_cuda_sandbox.on_invoke_tool(ctx_run, run_args)))
        assert run_out["success"] is True
        assert run_out["metrics"]["solver_name"] == "lqr_riccati"
    finally:
        set_default_sandbox(None)
