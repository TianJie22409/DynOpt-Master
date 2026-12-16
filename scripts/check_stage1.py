"""第 1 关真实环境验收脚本 + 交互式 SymPy 建模对话小工具。

用法 1（一键跑通第 1 关验收）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage1.py

用法 2（进入交互对话模式，亲自发题测试当前 Agent 调 SymPy 工具）：
    D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage1.py --chat

可选参数：
    --model <NAME>    临时覆写主对话模型（如 --model MiniMax-M3.1-Flash）
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from agents import Agent, Runner
from agents.items import ToolCallItem, ToolCallOutputItem

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import load_settings
from dynopt.llm import build_llm_model
from dynopt.schemas import ProblemSpec
from dynopt.streaming import run_agent_streamed, with_human_style
from dynopt.tools.symbolic import (
    derive_optimal_control_system,
    derive_symbolic_system,
    verify_symbolic_equations,
)

# 第 1 关演示用“理论建模与符号推导小助手”的系统提示词
STAGE1_AGENT_INSTRUCTIONS = """你是 DynOpt-Master 的理论建模与符号推导助手（第 1 关原型）。

核心工作铁律：
1. 凡是涉及推导最优控制、微分博弈、PDE 控制、随机最优控制（Stochastic HJB）或平均场博弈（MFG）的
   Hamiltonian、伴随方程、最优反馈律、HJB/HJI、Itô 二阶项或 FPK 方程时，**严禁纯靠心算**，
   必须调用 `derive_optimal_control_system` 工具由 SymPy 确定性算出精确结果。
2. 当用户发来一段手推公式让你“检查正负号/有没有漏 Itô 1/2 项/FPK 扩散号对不对”时，
   先构造 `ProblemSpec` 与 `SymbolicDerivation` JSON，调用 `verify_symbolic_equations` 做独立核验。
3. 全局采用极小化代价形式，并将完整代价表达式直接写入 `running_cost_expr` 和 `terminal_cost_expr`。
4. 拿到工具返回后，用清晰易懂的中文 + 标准 LaTeX 公式向用户展示推导结论，并明确注明已通过 SymPy 校验。
"""


def build_stage1_agent(settings, model_override: str | None = None) -> Agent:
    """构建挂载了 SymPy 符号推演与核验工具的第 1 关原型 Agent（已接入人类自然表达约束）。"""
    model = build_llm_model(settings, model_name=model_override)
    return Agent(
        name="DynOptSymbolicAgent",
        instructions=with_human_style(STAGE1_AGENT_INSTRUCTIONS),
        model=model,
        tools=[derive_optimal_control_system, verify_symbolic_equations],
    )


def _extract_tool_trace(result) -> list[dict[str, str]]:
    """从 Runner.run 的返回轨迹中提取本轮触发的工具名称与入参摘要，方便新手直观观察。"""
    trace: list[dict[str, str]] = []
    for item in result.new_items:
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = getattr(raw, "name", None) or getattr(item, "_resolved_tool_name", None) or "unknown_tool"
            args = getattr(raw, "arguments", "")
            trace.append({"event": "call", "tool": str(name), "detail": str(args)})
        elif isinstance(item, ToolCallOutputItem):
            out_text = str(item.output)
            preview = out_text if len(out_text) <= 360 else out_text[:360] + " ...[已截断]"
            trace.append({"event": "output", "tool": "tool_output", "detail": preview})
    return trace


def check_local_sympy_benchmarks() -> bool:
    """[1/3] 本地确定性演示 4 大经典标杆（LQR / Van der Pol / Stochastic HJB / LQ-MFG）。"""
    print("=" * 72)
    print("[1/3] 本地 SymPy 符号引擎四大标杆演示（0 Token，确定性校验）")
    print("=" * 72)

    benchmarks = [
        ProblemSpec(
            problem_id="L1-01",
            title="1D LQR",
            problem_type="optimal_control",
            horizon_type="finite",
            state_vars=["x"],
            control_vars=["u"],
            dynamics_exprs=["a*x + b*u"],
            running_cost_expr="0.5*(q*x**2 + r*u**2)",
            terminal_cost_expr="0.5*s_f*x**2",
        ),
        ProblemSpec(
            problem_id="L2-01",
            title="Van der Pol",
            problem_type="optimal_control",
            horizon_type="infinite",
            state_vars=["x1", "x2"],
            control_vars=["u"],
            dynamics_exprs=["x2", "mu*(1 - x1**2)*x2 - x1 + u"],
            running_cost_expr="0.5*(x1**2 + x2**2 + r*u**2)",
        ),
        ProblemSpec(
            problem_id="L5-02",
            title="Stochastic HJB",
            problem_type="stochastic_control",
            horizon_type="finite",
            state_vars=["x"],
            control_vars=["u"],
            dynamics_exprs=["a*x + b*u"],
            diffusion_exprs=["sigma*x"],
            running_cost_expr="0.5*(q*x**2 + r*u**2)",
            terminal_cost_expr="0.5*x**2",
        ),
        ProblemSpec(
            problem_id="L6-01",
            title="1D LQ-MFG",
            problem_type="mean_field_game",
            horizon_type="finite",
            state_vars=["x"],
            control_vars=["u"],
            dynamics_exprs=["a*x + b*u"],
            diffusion_exprs=["nu"],
            running_cost_expr="0.5*(q*x**2 + r*u**2)",
            mean_field_coupling_expr="kappa*m",
            terminal_cost_expr="0.5*x**2",
        ),
    ]

    all_ok = True
    for spec in benchmarks:
        deriv = derive_symbolic_system(spec)
        all_ok = all_ok and deriv.sympy_check_passed
        print(f"\n▸ [{spec.problem_id}] {spec.title} ({spec.problem_type}) -> check={deriv.sympy_check_passed}")
        print(f"    H         = {deriv.hamiltonian_expr}")
        print(f"    costate   = {dict(zip(deriv.costate_vars, deriv.costate_odes))}")
        print(f"    u*        = {deriv.optimal_control_law}")
        print(f"    HJB/HJI   = {deriv.hjb_or_hji_pde_expr} = 0")
        if deriv.ito_diffusion_term:
            print(f"    Ito term  = {deriv.ito_diffusion_term}")
        if deriv.fpk_pde_expr:
            print(f"    FPK PDE   = {deriv.fpk_pde_expr} = 0")
    return all_ok


def check_minimax_tool_schemas() -> bool:
    """[2/3] 验证所有工具满足 MiniMax 兼容铁律（strict_json_schema=False 且纯英文 ASCII）。"""
    print("\n" + "=" * 72)
    print("[2/3] 检查 @function_tool MiniMax 兼容铁律")
    print("=" * 72)
    ok = True
    for tool in (derive_optimal_control_system, verify_symbolic_equations):
        tool_ok = (tool.strict_json_schema is False) and tool.name.isascii()
        ok = ok and tool_ok
        print(
            f"- 工具 `{tool.name}`: strict_json_schema={tool.strict_json_schema}, "
            f"ascii={tool.name.isascii()} -> {'PASS' if tool_ok else 'FAIL'}"
        )
    return ok


async def check_live_agent_tool_call(settings, model_override: str | None) -> bool:
    """[3/3] 真实 MiniMax-M4 驱动 Agent 调用 SymPy 工具实战验收。"""
    target_model = model_override or settings.llm_model
    print("\n" + "=" * 72)
    print(f"[3/3] 真实模型工具调用验收（模型: {target_model}）")
    print("=" * 72)

    agent = build_stage1_agent(settings, model_override=model_override)
    prompt = (
        "请帮我推导下面这个一维随机最优控制问题（Stochastic HJB）：\n"
        "受控 SDE 为 dX_t = (-X_t + u_t) dt + sigma * X_t dW_t，\n"
        "有限时域代价为 J = E[ 0.5*X(T)^2 + 0.5*int_0^T (2*X_t^2 + u_t^2) dt ]。\n"
        "请务必调用 SymPy 工具推导 Hamiltonian、最优控制律 u*、Itô 二阶扩散项与完整 Stochastic HJB 方程。"
    )
    print(f"用户提问:\n{prompt}\n")

    try:
        result = await Runner.run(agent, prompt)
    except Exception as exc:
        print(f"[失败] Agent 执行异常: {type(exc).__name__}: {exc}")
        return False

    trace = _extract_tool_trace(result)
    called_tools = [t["tool"] for t in trace if t["event"] == "call"]
    print(f"本轮真实触发的工具调用: {called_tools}")
    for entry in trace:
        if entry["event"] == "call":
            print(f"  🔧 调用 `{entry['tool']}` 入参: {entry['detail']}")
        else:
            print(f"  📦 工具返回摘要: {entry['detail']}")

    reply = str(result.final_output).strip()
    print(f"\n🤖 Agent 最终回答:\n{reply}")

    tool_used = "derive_optimal_control_system" in called_tools
    if not tool_used:
        print("\n[失败] 模型没有调用 derive_optimal_control_system 工具，疑似纯口算！")
        return False
    return bool(reply)


async def interactive_chat_loop(settings, model_override: str | None) -> int:
    """交互式对话模式：让你亲手输入题目或错误公式，实时观察第 1 关 Agent 调用 SymPy 工具。"""
    target_model = model_override or settings.llm_model
    agent = build_stage1_agent(settings, model_override=model_override)
    history: list | None = None

    print("=" * 72)
    print(f"DynOpt-Master 第 1 关交互体验台（模型: {target_model} | 工具: SymPy 推导 + 核验）")
    print("输入科研控制/博弈/随机/MFG 问题即可对话；输入 /reset 清空上下文；输入 exit 退出。")
    print("=" * 72)

    while True:
        try:
            user_text = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出第 1 关交互体验台。")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            print("已退出第 1 关交互体验台。")
            return 0
        if user_text == "/reset":
            history = None
            print("[系统] 对话历史已清空。")
            continue

        run_input = user_text if history is None else history + [{"role": "user", "content": user_text}]
        try:
            summary = await run_agent_streamed(
                agent,
                run_input,
                assistant_label="DynOptSymbolicAgent",
            )
        except Exception as exc:
            print(f"[报错] {type(exc).__name__}: {exc}")
            continue

        history = summary.input_list


def main() -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Master 第 1 关验收脚本与交互对话台")
    parser.add_argument("--chat", action="store_true", help="启动交互式命令行对话，亲手测试第 1 关 Agent")
    parser.add_argument("--model", type=str, default=None, help="临时覆盖主对话模型名称")
    args = parser.parse_args()

    settings = load_settings(project_root=PROJECT_ROOT)

    if args.chat:
        return asyncio.run(interactive_chat_loop(settings, args.model))

    sym_ok = check_local_sympy_benchmarks()
    schema_ok = check_minimax_tool_schemas()
    live_ok = asyncio.run(check_live_agent_tool_call(settings, args.model))

    print("\n" + "=" * 72)
    all_ok = sym_ok and schema_ok and live_ok
    print(f"第 1 关真实环境验收结论: {'PASS (全部通过)' if all_ok else 'FAIL (请查看上方失败项)'}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
