"""科研编程专员（Coder）与本地私有代码库零 Token 单元测试套件（隔离 tmp_path，真实数据零污染）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from agents import FunctionTool, Handoff, ModelSettings
from openai.types.shared import Reasoning
from PIL import Image

import dynopt.mcp_server as mcp_mod
from dynopt.agents import build_research_team
from dynopt.agents.coder import build_coder_instructions
from dynopt.agents.common import normalize_target_agent
from dynopt.hitl import HitlPolicy, evaluate_hitl_approval
from dynopt.tools.code_library import (
    clone_recipe_into_workspace,
    inspect_code_recipe_detail,
    read_code_recipe_source,
    register_workspace_as_code_recipe,
    render_code_library_l1_block,
    reset_code_library_root,
    search_code_recipes,
    set_code_library_root,
)
from dynopt.tools.workspace import reset_active_workspace_root, set_active_workspace_root

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_coder_agent_wiring_handoff_budget_and_isolation() -> None:
    """验证 Coder 接入 9 人团队、双向 handoff、完整思考预算、直连别名及 Plan Mode 硬隔离。"""
    team = build_research_team(
        model="dummy-model",
        model_settings=ModelSettings(reasoning=Reasoning(effort="high")),
    )
    coder = team.coder
    assert coder.name == "Coder"
    assert len(team.all_agents) == 9
    assert "Coder" in [ag.name for ag in team.all_agents]

    # 1. 核心代码库 + 工作区 + 后台训练工具齐备
    coder_tools = {t.name for t in coder.tools if isinstance(t, FunctionTool)}
    expected_tools = {
        "list_code_recipes",
        "inspect_code_recipe",
        "read_code_recipe_file",
        "clone_code_recipe_to_workspace",
        "register_local_code_recipe",
        "list_workspace_files",
        "inspect_file_outline",
        "read_workspace_file",
        "search_workspace_code",
        "edit_workspace_file",
        "run_workspace_command",
        "run_python_analysis",
        "start_background_job",
        "get_background_job_status",
        "cancel_background_job",
        "verify_symbolic_equations",
        "ask_user_options",
    }
    assert expected_tools.issubset(coder_tools)

    # 2. 双向 handoff 与 MiniMax 铁律
    coord_handoffs = {h.tool_name for h in team.coordinator.handoffs if isinstance(h, Handoff)}
    coder_handoffs = {h.tool_name for h in coder.handoffs if isinstance(h, Handoff)}
    assert "transfer_to_coder" in coord_handoffs
    assert "transfer_to_coordinator" in coder_handoffs

    # 3. 完整思考预算与防幻觉输出护栏
    assert coder.model_settings is not None
    assert coder.model_settings.reasoning is not None
    assert coder.model_settings.reasoning.effort == "high"
    assert coder.model_settings.max_tokens == 16384
    assert len(coder.output_guardrails) >= 1

    # 4. 轻量 L1 提示词防 Token 膨胀
    l1_prompt = build_coder_instructions()
    assert len(l1_prompt) < 6500, f"Coder L1 prompt too heavy: {len(l1_prompt)}"
    assert "list_code_recipes" in l1_prompt
    assert "start_background_job" in l1_prompt

    # 5. 中英文直连别名与续接路由
    for alias in ("Coder", "coder", "coding", "engineer", "编程", "写代码", "代码专员", "科研编程"):
        assert normalize_target_agent(alias) == "Coder"
    assert team.resolve_starting_agent("Coder").name == "Coder"
    assert team.resolve_starting_agent("auto", active_agent_name="Coder", has_history=True).name == "Coder"

    # 6. Plan Mode 严格剥离所有写盘/终端/训练工具，但保留只读代码库检索与精读
    plan_team = build_research_team(model="dummy-model", execution_mode="plan")
    plan_tools = {t.name for t in plan_team.coder.tools if isinstance(t, FunctionTool)}
    for blocked in (
        "clone_code_recipe_to_workspace",
        "register_local_code_recipe",
        "edit_workspace_file",
        "run_workspace_command",
        "start_background_job",
        "run_python_analysis",
    ):
        assert blocked not in plan_tools, f"Plan Mode 未屏蔽 {blocked}"
    for kept in ("list_code_recipes", "inspect_code_recipe", "read_code_recipe_file", "read_workspace_file"):
        assert kept in plan_tools, f"Plan Mode 误屏蔽只读工具 {kept}"


def test_coder_hitl_policy_across_all_permission_modes() -> None:
    """验证代码库克隆与沉淀入库工具在 4 档权限模式下的 HITL 行为。"""
    clone_args = {"recipe_id": "cleanrl", "target_subdir": "code/ppo_demo"}
    reg_args = {"recipe_id": "my_demo", "title": "My Demo", "source_subdir": "code/my_demo"}

    for tool_name, args in (
        ("clone_code_recipe_to_workspace", clone_args),
        ("register_local_code_recipe", reg_args),
    ):
        req_review = evaluate_hitl_approval(tool_name, args, policy=HitlPolicy(permission_mode="request_review"))
        assert req_review is not None and req_review.risk_level == "medium"

        req_default = evaluate_hitl_approval(tool_name, args, policy=HitlPolicy(permission_mode="default"))
        assert req_default is not None and req_default.risk_level == "medium"

        assert evaluate_hitl_approval(tool_name, args, policy=HitlPolicy(permission_mode="auto")) is None
        assert evaluate_hitl_approval(tool_name, args, policy=HitlPolicy(permission_mode="turbo")) is None


def test_code_library_three_layer_workflow_and_path_jail(tmp_path: Path) -> None:
    """在隔离 tmp_path 内端到端验证 L1 检索 -> L2 详情 -> L3 源码精读 -> 克隆改参 -> 沉淀入库与路径越狱拦截。"""
    lib_root = tmp_path / "code_library"
    ws_root = tmp_path / "workspace"
    recipe_dir = lib_root / "pinn" / "demo_pinn"
    recipe_dir.mkdir(parents=True)
    ws_root.mkdir(parents=True)

    (recipe_dir / "recipe.md").write_text("# Demo PINN\n修改 PDE 残差与边界条件即可。\n", encoding="utf-8")
    (recipe_dir / "train.py").write_text(
        "import torch\n\ndef pde_residual(x):\n    return x * 0.0\n\nif __name__ == '__main__':\n    print('ok')\n",
        encoding="utf-8",
    )
    (recipe_dir / "utils.py").write_text("SEED = 42\n", encoding="utf-8")
    (recipe_dir / ".env").write_text("SECRET=should_never_be_copied\n", encoding="utf-8")

    catalog = {
        "version": 1,
        "recipes": [
            {
                "recipe_id": "demo_pinn",
                "title": "Demo PINN Solver",
                "category": "pinn",
                "algorithms": ["PINN", "Burgers"],
                "framework": "PyTorch",
                "source_repo": "https://github.com/example/demo_pinn",
                "official_status": "测试配方",
                "rel_path": "pinn/demo_pinn",
                "entry_files": ["train.py"],
                "editable_params": ["pde_residual", "SEED"],
                "summary": "最小 PINN 验证骨架",
                "tags": ["pinn", "burgers", "pytorch"],
            }
        ],
    }
    (lib_root / "catalog.json").write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")

    lib_tok = set_code_library_root(lib_root)
    ws_tok = set_active_workspace_root(ws_root)
    try:
        # L1 摘要与检索
        l1_block = render_code_library_l1_block()
        assert "1 套" in l1_block
        res_l1 = search_code_recipes(category="pinn", query="Burgers")
        assert res_l1["status"] == "ok" and res_l1["matched_count"] == 1
        assert res_l1["recipes"][0]["recipe_id"] == "demo_pinn"

        # L2 详情与文件树
        res_l2 = inspect_code_recipe_detail("demo_pinn", include_tree=True)
        assert res_l2["status"] == "ok"
        assert "修改 PDE 残差" in res_l2["guide_markdown"]
        file_paths = {f["rel_path"] for f in res_l2["files"]}
        assert "train.py" in file_paths
        assert ".env" not in file_paths

        # L3 精确行号精读 + 路径越狱拦截
        res_l3 = read_code_recipe_source("demo_pinn", "train.py", start_line=1, end_line=4)
        assert res_l3["status"] == "ok" and "def pde_residual" in res_l3["content"]
        with pytest.raises(PermissionError):
            read_code_recipe_source("demo_pinn", "../../outside.txt")
        with pytest.raises(PermissionError):
            read_code_recipe_source("demo_pinn", ".env")

        # 精准单文件克隆（只拷 train.py）
        cloned = clone_recipe_into_workspace("demo_pinn", target_subdir="code/pinn_exp", files_only=["train.py"])
        assert cloned["status"] == "ok" and cloned["copied_count"] == 1
        assert (ws_root / "code/pinn_exp/train.py").is_file()
        assert not (ws_root / "code/pinn_exp/utils.py").exists()
        assert not (ws_root / "code/pinn_exp/.env").exists()

        # 防止意外覆盖 & 路径穿越拦截
        cloned_skip = clone_recipe_into_workspace("demo_pinn", target_subdir="code/pinn_exp", files_only=["train.py"])
        assert cloned_skip["copied_count"] == 0 and cloned_skip["skipped_count"] == 1
        with pytest.raises(PermissionError):
            clone_recipe_into_workspace("demo_pinn", target_subdir="../escape")

        # 沉淀入库往返（把工作区代码存回私有 code_library/custom）
        (ws_root / "code/pinn_exp/config.py").write_text("LR = 1e-3\n", encoding="utf-8")
        reg = register_workspace_as_code_recipe(
            recipe_id="custom_burgers_v1",
            title="Burgers PINN 自定义变体",
            source_subdir="code/pinn_exp",
            category="custom",
            algorithms=["PINN"],
            framework="PyTorch",
            summary="已验证通过的 Burgers 改参版本",
            editable_params=["LR"],
        )
        assert reg["status"] == "ok" and reg["files_saved"] == 2
        assert (lib_root / "custom/custom_burgers_v1/recipe.md").is_file()
        custom_search = search_code_recipes(category="custom", query="Burgers")
        assert custom_search["matched_count"] == 1
        assert custom_search["recipes"][0]["recipe_id"] == "custom_burgers_v1"
    finally:
        reset_active_workspace_root(ws_tok)
        reset_code_library_root(lib_tok)


def test_coder_mcp_registration_logo_frontend_and_gitignore() -> None:
    """验证 MCP 只读注册、C4 图标规格、前端构建产物及 .gitignore 隐私隔离。"""
    # 1. MCP Server 暴露只读代码库工具
    mcp_tools = set(mcp_mod.list_registered_tool_names())
    assert {"list_code_recipes", "inspect_code_recipe", "read_code_recipe_file"}.issubset(mcp_tools)

    # 2. C4 Logo PNG/WebP 存在且符合 512x512 RGBA #0066CC 镂空规范
    png_path = PROJECT_ROOT / "static" / "logos" / "agent-coder.png"
    webp_path = PROJECT_ROOT / "static" / "logos" / "agent-coder.webp"
    assert png_path.is_file() and png_path.stat().st_size > 1000
    assert webp_path.is_file() and webp_path.stat().st_size > 1000

    img = Image.open(png_path).convert("RGBA")
    assert img.size == (512, 512)
    arr = np.array(img)
    assert int(arr[0, 0, 3]) == 0, "C4 图标背景必须透明镂空"
    opaque = arr[arr[:, :, 3] > 200]
    assert len(opaque) > 5000
    assert abs(float(opaque[:, 0].mean()) - 0.0) < 5
    assert abs(float(opaque[:, 1].mean()) - 102.0) < 5
    assert abs(float(opaque[:, 2].mean()) - 204.0) < 5

    # 3. 前端产物包含 Coder 与 agent-coder.webp
    dist_assets = PROJECT_ROOT / "static" / "dist" / "assets"
    bundle_text = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in dist_assets.glob("*.js"))
    assert "agent-coder.webp" in bundle_text
    assert "科研编程" in bundle_text

    # 4. .gitignore 强制隔离本地私有代码库
    gitignore_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "data/code_library/" in gitignore_text


def test_real_private_code_library_catalog_integrity() -> None:
    """若本机已同步 Plan A 本地私有代码库，核验 catalog.json 完整性与零 .git 残留。"""
    lib_root = PROJECT_ROOT / "data" / "code_library"
    cat_file = lib_root / "catalog.json"
    if not cat_file.is_file():
        pytest.skip("本地尚未同步私有代码库（CI 环境跳过）")

    data = json.loads(cat_file.read_text(encoding="utf-8"))
    recipes = data.get("recipes", [])
    assert len(recipes) >= 30, f"Plan A 私有代码库数量偏少: {len(recipes)}"

    cats = {r["category"] for r in recipes}
    expected_cats = {"pinn", "rl", "parameterized_rl", "optimal_control", "ode_pde_fem", "deep_learning"}
    assert expected_cats.issubset(cats), f"缺少分类: {expected_cats - cats}"

    ids = {r["recipe_id"] for r in recipes}
    for must_have in (
        "raissi_pinns",
        "cleanrl",
        "mp_dqn_official",
        "scikit_fem",
        "casadi_dymos_ocp_recipes",
        "fem_spectral_pde_recipes",
        "safe_rl_lagrangian_recipes",
    ):
        assert must_have in ids, f"缺少核心配方: {must_have}"

    # 每条记录目录与 recipe.md 真实存在，且绝无 .git 嵌套目录残留
    for r in recipes:
        r_dir = lib_root / r["rel_path"]
        assert r_dir.is_dir(), f"配方目录缺失: {r_dir}"
        assert (r_dir / "recipe.md").is_file(), f"recipe.md 缺失: {r_dir}"
        assert not (r_dir / ".git").exists(), f"未清理 .git 目录: {r_dir}"
