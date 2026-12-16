"""第 3 关真实 GPU 环境验收脚本 + 交互式 CUDA 沙盒求解实验台（--chat）。

用法 1（一键跑通第 3 关真实 GPU 与安全验收）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage3.py

用法 2（启动交互式 CUDA 沙盒求解对话台，直接指挥 Agent 选模板、改参数、在 RTX 5060 Ti 上跑仿真与出图）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage3.py --chat
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
from pathlib import Path

import numpy as np
from agents import Agent, Runner
from agents.items import ToolCallItem, ToolCallOutputItem

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import load_settings
from dynopt.llm import build_llm_model
from dynopt.sandbox import (
    LocalCudaSandbox,
    list_solver_templates,
    read_solver_template,
    run_in_cuda_sandbox,
    set_default_sandbox,
)
from dynopt.streaming import run_agent_streamed, with_human_style

STAGE3_SOLVER_INSTRUCTIONS = """你是 DynOpt-Master 的科学计算与 GPU 沙盒求解助手（第 3 关原型）。

严格遵守以下白盒模板与沙盒执行铁律：
1. 接到数值求解或仿真任务时，**必须先调用 `list_solver_templates` 与 `read_solver_template` 查看合适白盒模板**；
2. 改编代码时**只修改 `# [AGENT_EDIT_ZONE]` 到 `# [END_AGENT_EDIT_ZONE]` 之间的方程与超参**，
   严禁破坏 `# [FIXED_IMPORTS_AND_IO]` 与 `# [FIXED_SOLVER_DRIVER]` 里的标准三件套产物导出逻辑；
3. 严禁导入 `os` / `subprocess` / `socket` 等非白名单模块，严禁读写沙盒目录之外的文件；
4. 调用 `run_in_cuda_sandbox` 执行代码后，只根据返回的真实 `metrics` 与 `artifacts_dir` 如实汇报数值结果，
   如需画图可紧接着在同一 `run_id` 下读取并运行 `tpl_plot_report.py`。
"""


def build_stage3_agent(settings, model_override: str | None = None) -> Agent:
    model = build_llm_model(settings, model_name=model_override)
    return Agent(
        name="DynOptSandboxSolverAgent",
        instructions=with_human_style(STAGE3_SOLVER_INSTRUCTIONS),
        model=model,
        tools=[list_solver_templates, read_solver_template, run_in_cuda_sandbox],
    )


def _extract_tool_events(result) -> list[tuple[str, str, str]]:
    events: list[tuple[str, str, str]] = []
    for item in result.new_items:
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = getattr(raw, "name", None) or getattr(item, "_resolved_tool_name", "unknown")
            args = str(getattr(raw, "arguments", ""))
            preview = args if len(args) <= 220 else args[:220] + "...[已截断]"
            events.append(("call", str(name), preview))
        elif isinstance(item, ToolCallOutputItem):
            out = str(item.output)
            preview = out if len(out) <= 260 else out[:260] + "...[已截断]"
            events.append(("output", "tool_output", preview))
    return events


def _test_policy_import(policy_path: Path, x_sample: list[float]) -> tuple[bool, str]:
    spec = importlib.util.spec_from_file_location("stage3_policy_check", str(policy_path))
    if spec is None or spec.loader is None:
        return False, "无法加载 policy_eval.py"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    u, d = mod.eval_policy(np.array(x_sample, dtype=float), 0.0)
    ok = np.all(np.isfinite(u)) and np.all(np.isfinite(d))
    return bool(ok), f"u={np.round(u, 4).tolist()}, d={np.round(d, 4).tolist()}"


def check_security_defenses(sandbox: LocalCudaSandbox) -> bool:
    """[1/4] 实测沙盒拦截死循环超时强杀与越权读取共享 .env 密钥。"""
    print("=" * 72)
    print("[1/4] 安全防线实测（死循环超时强杀 + 越权偷读 E:\\agentlearning\\.env）")
    print("=" * 72)

    # 1. 死循环强杀测试
    res_loop = sandbox.execute("import time\nwhile True:\n    time.sleep(0.1)\n", run_id="stage3_sec_loop", timeout_seconds=2.0)
    print(f"- 死循环测试: timed_out={res_loop.timed_out}, success={res_loop.success}, wall={res_loop.wall_time_sec}s")

    # 2. 混淆路径越权偷读 E:\agentlearning\.env（验证运行时 Path Jail 拦截）
    encoded = ", ".join(str(ord(c)) for c in r"E:\agentlearning\.env")
    attack_env = f'from pathlib import Path\np = "".join(chr(c) for c in [{encoded}])\nprint(Path(p).read_text(encoding="utf-8"))\n'
    res_env = sandbox.execute(attack_env, run_id="stage3_sec_env", timeout_seconds=15.0)
    print(
        f"- 越权读 .env 测试: blocked={res_env.blocked_by_security}, success={res_env.success}, "
        f"violations={res_env.security_violations}"
    )

    return bool(res_loop.timed_out and not res_loop.success and res_env.blocked_by_security and not res_env.success)


def check_gpu_pinn_and_all_templates(sandbox: LocalCudaSandbox) -> bool:
    """[2/4 & 3/4] 在 RTX 5060 Ti 上跑通 tpl_pinn_hjb_hji.py 与其余 5 套白盒模板。"""
    tpl_dir = PROJECT_ROOT / "templates"
    print("\n" + "=" * 72)
    print("[2/4] RTX 5060 Ti CUDA 实测：运行 tpl_pinn_hjb_hji.py + tpl_plot_report.py")
    print("=" * 72)

    pinn_code = (tpl_dir / "tpl_pinn_hjb_hji.py").read_text(encoding="utf-8")
    res_pinn = sandbox.execute(pinn_code, run_id="stage3_pinn_gpu", timeout_seconds=120.0)
    print(f"- PINN 运行结果: success={res_pinn.success}, wall={res_pinn.wall_time_sec}s")
    if res_pinn.metrics:
        print(
            f"  device={res_pinn.metrics.get('device')} ({res_pinn.metrics.get('gpu_name')}), "
            f"eval_L2={res_pinn.metrics.get('eval_pde_residual_l2'):.4e}, "
            f"J_total={res_pinn.metrics.get('J_total'):.6f}, "
            f"status={res_pinn.metrics.get('solver_status')}"
        )
    print(f"- 标准三件套齐全: {res_pinn.artifacts_present}")
    if not res_pinn.success:
        print(res_pinn.stderr_tail)
        return False

    pol_ok, pol_msg = _test_policy_import(Path(res_pinn.artifacts_dir) / "policy_eval.py", [1.5])
    print(f"- 独立加载 policy_eval.py (零 PyTorch 依赖): ok={pol_ok} -> {pol_msg}")

    # 紧接着对刚跑通的 GPU PINN 产物运行 Matplotlib 绘图模板
    plot_code = (tpl_dir / "tpl_plot_report.py").read_text(encoding="utf-8")
    res_plot = sandbox.execute(plot_code, run_id="stage3_pinn_gpu", timeout_seconds=30.0)
    print(f"- PINN 科研出图: success={res_plot.success}, figures={res_plot.figure_files}")

    pinn_ok = (
        res_pinn.success
        and all(res_pinn.artifacts_present.values())
        and (res_pinn.metrics or {}).get("device") == "cuda"
        and pol_ok
        and res_plot.success
        and len(res_plot.figure_files) >= 2
    )

    print("\n" + "=" * 72)
    print("[3/4] 其余 4 套基础白盒模板真机冒烟（LQR / BVP / Direct Collocation / RL Self-Play）")
    print("=" * 72)
    other_ok = True
    for tpl_name, run_id, x_sample in (
        ("tpl_lqr_riccati.py", "stage3_lqr", [1.0, 0.0]),
        ("tpl_bvp_pmp.py", "stage3_bvp", [1.0, 0.0]),
        ("tpl_direct_collocation.py", "stage3_col", [1.2, 0.0]),
        ("tpl_rl_control_game.py", "stage3_rl", [1.0, 0.0]),
    ):
        code = (tpl_dir / tpl_name).read_text(encoding="utf-8")
        res = sandbox.execute(code, run_id=run_id, timeout_seconds=90.0)
        ok_pol, msg_pol = (
            _test_policy_import(Path(res.artifacts_dir) / "policy_eval.py", x_sample)
            if res.artifacts_present.get("policy_eval.py")
            else (False, "missing")
        )
        t_ok = res.success and all(res.artifacts_present.values()) and ok_pol
        other_ok = other_ok and t_ok
        j_val = (res.metrics or {}).get("J_total")
        dev = (res.metrics or {}).get("device")
        print(
            f"  - {tpl_name:<26} | ok={t_ok} | dev={dev} | wall={res.wall_time_sec}s | "
            f"J={j_val:.4f}" if isinstance(j_val, (int, float)) else f"  - {tpl_name} | ok={t_ok}"
        )
        if not t_ok:
            print(res.stderr_tail)

    return pinn_ok and other_ok


async def check_live_agent_sandbox_turn(settings, model_override: str | None) -> bool:
    """[4/4] 真实 MiniMax-M4 驱动第 3 关沙盒 Agent：读模板 -> 改 EDIT_ZONE -> 跑沙盒 -> 报结果。"""
    target_model = model_override or settings.llm_model
    print("\n" + "=" * 72)
    print(f"[4/4] 真实模型沙盒求解验收（模型: {target_model}）")
    print("=" * 72)

    agent = build_stage3_agent(settings, model_override=model_override)
    prompt = (
        "请你先查看可用的白盒模板，读取 `tpl_lqr_riccati.py`，只修改 `# [AGENT_EDIT_ZONE]`："
        "求解一个 1D 有限时域 LQR 问题，A=[[-1.0]], B1=[[1.0]], B2=np.zeros((1, 0)), "
        "Q=[[2.0]], R=[[1.0]], S_F=[[1.0]], X0=np.array([1.5]), T_FINAL=2.0，run_id 设为 `stage3_agent_lqr`。"
        "提交到 CUDA 沙盒跑完后，告诉我真实的 J_total、V0_analytic 和产物路径。"
    )
    print(f"用户提问:\n{prompt}\n")
    result = await Runner.run(agent, prompt)
    events = _extract_tool_events(result)
    called = [name for kind, name, _ in events if kind == "call"]
    print(f"本轮触发工具序列: {called}")
    for kind, name, detail in events:
        if kind == "call":
            print(f"  🔧 调用 `{name}`: {detail}")
    ans = str(result.final_output).strip()
    print(f"\n🤖 Agent 最终回答:\n{ans}")

    return ("run_in_cuda_sandbox" in called) and bool(ans)


async def interactive_chat_loop(settings, model_override: str | None) -> int:
    """第 3 关交互式 CUDA 沙盒求解对话台。"""
    target_model = model_override or settings.llm_model
    agent = build_stage3_agent(settings, model_override=model_override)
    history: list | None = None

    print("=" * 72)
    print(f"DynOpt-Master 第 3 关 CUDA 沙盒求解实验台（模型: {target_model}）")
    print("直接用中文描述你想求解的最优控制/博弈/PINN 问题即可让 Agent 选模板并上 RTX 5060 Ti 实跑！")
    print("快捷命令: /templates 查看模板 | /runs 查看最近运行产物 | /reset 清空上下文 | exit 退出")
    print("=" * 72)

    while True:
        try:
            user_text = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出第 3 关实验台。")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            print("已退出第 3 关实验台。")
            return 0
        if user_text == "/reset":
            history = None
            print("[系统] 对话历史已清空。")
            continue
        if user_text == "/templates":
            for f in sorted((PROJECT_ROOT / "templates").glob("tpl_*.py")):
                print(f"  - {f.name}")
            continue
        if user_text == "/runs":
            runs_dir = settings.resolved_runs_dir
            items = sorted(runs_dir.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)[:8] if runs_dir.is_dir() else []
            print(f"[最近 {len(items)} 次沙盒运行产物 ({runs_dir})]")
            for p in items:
                art = p / "artifacts"
                files = [f.name for f in sorted(art.iterdir())] if art.is_dir() else []
                print(f"  - {p.name}: {files}")
            continue

        run_input = user_text if history is None else history + [{"role": "user", "content": user_text}]
        try:
            summary = await run_agent_streamed(
                agent,
                run_input,
                assistant_label="DynOptSandboxSolverAgent",
            )
        except Exception as exc:
            print(f"[报错] {type(exc).__name__}: {exc}")
            continue

        history = summary.input_list


def main() -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Master 第 3 关 CUDA 沙盒与白盒模板验收台")
    parser.add_argument("--chat", action="store_true", help="启动交互式 CUDA 沙盒求解对话台")
    parser.add_argument("--model", type=str, default=None, help="临时覆盖主对话模型名称")
    args = parser.parse_args()

    settings = load_settings(project_root=PROJECT_ROOT)
    sandbox = LocalCudaSandbox.from_settings(settings)
    set_default_sandbox(sandbox, templates_dir=PROJECT_ROOT / "templates")

    if args.chat:
        return asyncio.run(interactive_chat_loop(settings, args.model))

    sec_ok = check_security_defenses(sandbox)
    gpu_ok = check_gpu_pinn_and_all_templates(sandbox)
    agent_ok = asyncio.run(check_live_agent_sandbox_turn(settings, args.model))

    all_ok = sec_ok and gpu_ok and agent_ok
    print("\n" + "=" * 72)
    print(f"第 3 关真实环境验收结论: {'PASS (全部通过)' if all_ok else 'FAIL (请查看上方失败项)'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
