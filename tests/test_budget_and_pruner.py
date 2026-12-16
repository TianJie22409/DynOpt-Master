"""DeepSeek Harness 风格分层软硬预算、工具输出前置剪枝与主控/子专家共享记账零 Token 测试。

覆盖验收项：
    1. 第一级零 Token 工具输出前置剪枝（`prune_oversized_tool_results`）：保留最近完整输出、折叠旧大输出、
       保留关键数值/状态键、保证 `call_id` 严格配对、不修改入参且幂等；
    2. 分层预算解析（Plan 24/12、Standard 120/30、Goal 320/40）与环境变量覆盖；
    3. 软预算收敛（80% Token 阈值）：自动触发 `软预算收敛提示`、自适应压低单步 `max_tokens` 并注入收敛指令，
       引导模型体面自己收尾而不撞硬上限；
    4. 硬 Token 预算止损：触达 100% 后平滑切入无工具收尾总结（`预算上限收尾`），零报错且保留完整历史；
    5. 两级瘦身协作：分段检查点优先触发第一级剪枝，把历史压回阈值内从而省去整段摘要调用；
    6. 主控与 `as_tool` 子专家共享同一本 `BudgetLedger`：子专家真实 Token 消耗自动回记入主账本。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import pytest
from agents import Agent, Model, ModelResponse, ModelSettings, function_tool
from agents.usage import Usage
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseTextDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from dynopt.agents.common import make_compat_as_tool
from dynopt.budget import BudgetConfig, resolve_budget_config
from dynopt.context import RunState
from dynopt.context_compact import (
    PRUNED_TOOL_OUTPUT_MARKER,
    CompactionConfig,
    prune_oversized_tool_results,
    validate_tool_call_pairing,
)
from dynopt.runner import stream_agent_turn


def _make_response(
    rid: str,
    output: list[Any],
    *,
    input_tokens: int = 0,
    output_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> Response:
    usage = None
    if input_tokens > 0 or output_tokens > 0:
        usage = ResponseUsage(
            input_tokens=input_tokens,
            input_tokens_details=InputTokensDetails.model_construct(cached_tokens=0, cache_write_tokens=0),
            output_tokens=output_tokens,
            output_tokens_details=OutputTokensDetails.model_construct(reasoning_tokens=reasoning_tokens),
            total_tokens=input_tokens + output_tokens,
        )
    return Response(
        id=rid,
        created_at=0.0,
        error=None,
        incomplete_details=None,
        instructions=None,
        metadata={},
        model="fake-dsh-budget-model",
        object="response",
        output=output,
        parallel_tool_calls=False,
        temperature=None,
        tool_choice="auto",
        tools=[],
        top_p=None,
        status="completed",
        usage=usage,
    )


def _text_msg(mid: str, text: str) -> ResponseOutputMessage:
    return ResponseOutputMessage(
        id=mid,
        content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
        role="assistant",
        status="completed",
        type="message",
    )


def _call_item(cid: str, name: str, args: dict[str, Any]) -> ResponseFunctionToolCall:
    return ResponseFunctionToolCall(
        id=f"fc_{cid}",
        call_id=cid,
        name=name,
        arguments=json.dumps(args, ensure_ascii=False),
        type="function_call",
    )


def test_tool_result_pruner_preserves_recent_and_call_id_pairing() -> None:
    """第一级前置剪枝：折叠旧大输出、保留最近 3 条原始输出、保留关键指标与 call_id 配对且幂等。"""
    big_json = json.dumps(
        {
            "status": "ok",
            "run_id": "run_20261216_pinn",
            "J_total": 1.4825,
            "stdout": "Epoch log line " + ("x" * 5200) + " END_MARKER_ALPHA",
        },
        ensure_ascii=False,
    )
    big_file = "HEAD_CODE_BLOCK\n" + ("def helper(): return 42\n" * 240) + "TAIL_CODE_BLOCK\n"

    history: list[Any] = [
        {"role": "user", "content": "请检查旧实验和最新训练结果"},
        {"type": "function_call", "call_id": "c1", "name": "run_in_cuda_sandbox", "arguments": '{"run_id": "run_20261216_pinn"}'},
        {"type": "function_call_output", "call_id": "c1", "output": big_json},
        {"type": "function_call", "call_id": "c2", "name": "read_workspace_file", "arguments": '{"rel_path": "code/train.py"}'},
        {"type": "function_call_output", "call_id": "c2", "output": big_file},
        {"type": "function_call", "call_id": "c3", "name": "read_workspace_file", "arguments": '{"rel_path": "recent1.py"}'},
        {"type": "function_call_output", "call_id": "c3", "output": "RECENT_1_" + ("a" * 4000)},
        {"type": "function_call", "call_id": "c4", "name": "read_workspace_file", "arguments": '{"rel_path": "recent2.py"}'},
        {"type": "function_call_output", "call_id": "c4", "output": "RECENT_2_" + ("b" * 4000)},
        {"type": "function_call", "call_id": "c5", "name": "read_workspace_file", "arguments": '{"rel_path": "recent3.py"}'},
        {"type": "function_call_output", "call_id": "c5", "output": "RECENT_3_" + ("c" * 4000)},
    ]
    orig_c1_len = len(history[2]["output"])

    pruned, rep = prune_oversized_tool_results(
        history,
        keep_recent_tool_outputs=3,
        max_tool_output_chars=1500,
    )
    assert rep.pruned is True
    assert rep.pruned_outputs == 2
    assert rep.total_tool_outputs == 5
    assert rep.kept_recent_outputs == 3
    assert rep.chars_saved > 5000
    assert rep.pairing_valid is True
    assert "run_in_cuda_sandbox" in rep.pruned_tools
    assert "read_workspace_file" in rep.pruned_tools

    # 原入参未被原地修改
    assert len(history[2]["output"]) == orig_c1_len

    # 旧 2 条被折叠且保真保留核心信息
    out1 = pruned[2]["output"]
    out2 = pruned[4]["output"]
    assert PRUNED_TOOL_OUTPUT_MARKER in out1
    assert "run_20261216_pinn" in out1
    assert "END_MARKER_ALPHA" in out1
    assert PRUNED_TOOL_OUTPUT_MARKER in out2
    assert "rel_path=code/train.py" in out2
    assert "TAIL_CODE_BLOCK" in out2

    # 最近 3 条原样保留
    assert pruned[6]["output"].startswith("RECENT_1_") and len(pruned[6]["output"]) > 4000
    assert pruned[8]["output"].startswith("RECENT_2_") and len(pruned[8]["output"]) > 4000
    assert pruned[10]["output"].startswith("RECENT_3_") and len(pruned[10]["output"]) > 4000

    # 工具调用配对 100% 完整，且重复剪枝幂等
    ok, issues = validate_tool_call_pairing(pruned)
    assert ok is True, issues
    pruned_again, rep2 = prune_oversized_tool_results(
        pruned,
        keep_recent_tool_outputs=3,
        max_tool_output_chars=1500,
    )
    assert rep2.pruned is False
    assert pruned_again == pruned


def test_tiered_budget_config_and_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """校验 Plan / Standard / Goal 三档分层预算及环境变量覆盖。"""
    for key in (
        "DYNOPT_MAX_TURNS",
        "DYNOPT_SEGMENT_MAX_TURNS",
        "DYNOPT_MAX_TOKENS_BUDGET",
        "DYNOPT_MAX_WALL_SECONDS",
        "DYNOPT_SOFT_BUDGET_RATIO",
    ):
        monkeypatch.delenv(key, raising=False)

    p = resolve_budget_config(execution_mode="plan")
    s = resolve_budget_config(execution_mode="standard")
    g = resolve_budget_config(execution_mode="goal")
    assert (p.max_turns, p.segment_max_turns, p.max_total_tokens, p.max_wall_seconds) == (24, 12, 200_000, 300.0)
    assert (s.max_turns, s.segment_max_turns, s.max_total_tokens, s.max_wall_seconds) == (120, 30, 800_000, 900.0)
    assert (g.max_turns, g.segment_max_turns, g.max_total_tokens, g.max_wall_seconds) == (320, 40, 2_400_000, 2400.0)

    monkeypatch.setenv("DYNOPT_MAX_TOKENS_BUDGET", "150000")
    monkeypatch.setenv("DYNOPT_MAX_WALL_SECONDS", "600")
    monkeypatch.setenv("DYNOPT_SOFT_BUDGET_RATIO", "0.75")
    custom = resolve_budget_config(execution_mode="standard")
    assert custom.max_total_tokens == 150_000
    assert custom.max_wall_seconds == 600.0
    assert custom.soft_ratio == 0.75


def test_soft_budget_convergence_nudge_and_output_step_down() -> None:
    """80% Token 软预算触发后自动压低 max_tokens、注入收敛提醒，并引导模型体面自己收尾。"""
    seen_max_tokens: list[Any] = []
    saw_soft_prompt: list[bool] = []

    @function_tool(strict_mode=False)
    def probe_metric(step: int) -> str:
        """读取步骤指标。"""
        return json.dumps({"status": "ok", "step": step, "J_total": 1.234})

    class _SoftBudgetModel(Model):
        def __init__(self) -> None:
            self.call_idx = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            raise NotImplementedError

        def stream_response(
            self,
            system_instructions: Any,
            input: Any,
            model_settings: Any,
            tools: Any,
            output_schema: Any,
            handoffs: Any,
            tracing: Any,
            **kwargs: Any,
        ) -> AsyncIterator[Any]:
            self.call_idx += 1
            step = self.call_idx
            seen_max_tokens.append(getattr(model_settings, "max_tokens", None))
            input_blob = json.dumps(input, ensure_ascii=False, default=str)
            saw_soft_prompt.append("【系统软预算收敛提示】" in input_blob)

            async def _gen() -> AsyncIterator[Any]:
                if step == 1:
                    tc = _call_item("c_soft_1", "probe_metric", {"step": 1})
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=1,
                        response=_make_response("r1", [tc], input_tokens=3000, output_tokens=1500),
                    )
                elif step == 2:
                    # 累计 9000 / 10000 = 90% >= 80% 软预算，触发优雅收敛
                    tc = _call_item("c_soft_2", "probe_metric", {"step": 2})
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=1,
                        response=_make_response("r2", [tc], input_tokens=3000, output_tokens=1500),
                    )
                else:
                    msg = "收到软预算收敛提示，已立即收尾：J_total=1.234，验证通过。"
                    yield ResponseTextDeltaEvent(
                        type="response.output_text.delta",
                        content_index=0,
                        delta=msg,
                        item_id="m_soft_final",
                        logprobs=[],
                        output_index=0,
                        sequence_number=1,
                    )
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=2,
                        response=_make_response("r3", [_text_msg("m_soft_final", msg)], input_tokens=400, output_tokens=200),
                    )

            return _gen()

    agent = Agent[RunState](
        name="Coordinator",
        instructions="科研测试总控",
        model=_SoftBudgetModel(),
        model_settings=ModelSettings(max_tokens=16384),
        tools=[probe_metric],
    )
    state = RunState()
    cfg = BudgetConfig(
        mode="standard",
        max_turns=20,
        segment_max_turns=10,
        max_total_tokens=10_000,
        max_wall_seconds=300.0,
        soft_ratio=0.80,
    )

    async def _run() -> list[Any]:
        return [
            ev
            async for ev in stream_agent_turn(
                agent,
                "请分析指标并汇报",
                run_state=state,
                budget_config=cfg,
                auto_compact=False,
            )
        ]

    evs = asyncio.run(_run())
    soft_stages = [e for e in evs if e.event_type == "stage_change" and e.metadata.get("soft_budget_nudge")]
    assert len(soft_stages) == 1
    assert soft_stages[0].metadata["dimension"] == "tokens"
    assert saw_soft_prompt[-1] is True, "软预算收敛提示未注入下一轮上下文"
    assert seen_max_tokens[-1] is not None and seen_max_tokens[-1] < 16384, f"max_tokens 未自适应收敛: {seen_max_tokens}"

    done_ev = [e for e in evs if e.event_type == "done"][-1]
    assert done_ev.metadata["soft_budget_nudge_emitted"] is True
    assert done_ev.metadata["budget_hard_triggered"] is False
    assert "J_total=1.234" in done_ev.content
    assert state.budget_summary is not None
    assert state.budget_summary["total_tokens"] == 9600


def test_hard_token_budget_triggers_graceful_no_tool_wrapup() -> None:
    """触达 100% Token 硬预算时平滑切入无工具收尾总结，不报错、不丢历史。"""

    @function_tool(strict_mode=False)
    def keep_probing(step: int) -> str:
        """持续探测。"""
        return json.dumps({"status": "ok", "step": step, "note": "collected"})

    class _HardBudgetModel(Model):
        def __init__(self) -> None:
            self.call_idx = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            raise NotImplementedError

        def stream_response(
            self,
            system_instructions: Any,
            input: Any,
            model_settings: Any,
            tools: Any,
            output_schema: Any,
            handoffs: Any,
            tracing: Any,
            **kwargs: Any,
        ) -> AsyncIterator[Any]:
            self.call_idx += 1
            step = self.call_idx
            has_tools = bool(tools)

            async def _gen() -> AsyncIterator[Any]:
                if not has_tools:
                    # 无工具收尾合成阶段
                    msg = "已达到 Token 硬预算上限，基于前 2 步收集的真实数据给出阶段性总结，回复继续可接着跑。"
                    yield ResponseTextDeltaEvent(
                        type="response.output_text.delta",
                        content_index=0,
                        delta=msg,
                        item_id="m_hard_wrap",
                        logprobs=[],
                        output_index=0,
                        sequence_number=1,
                    )
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=2,
                        response=_make_response("r_wrap", [_text_msg("m_hard_wrap", msg)], input_tokens=100, output_tokens=50),
                    )
                    return

                # 连续两步消耗 6000 + 6000 = 12000 >= 10000 硬预算
                tc = _call_item(f"c_hard_{step}", "keep_probing", {"step": step})
                yield ResponseCompletedEvent(
                    type="response.completed",
                    sequence_number=1,
                    response=_make_response(f"r_hard_{step}", [tc], input_tokens=4000, output_tokens=2000),
                )

            return _gen()

    agent = Agent[RunState](
        name="Coordinator",
        instructions="硬预算测试总控",
        model=_HardBudgetModel(),
        tools=[keep_probing],
    )
    state = RunState()
    cfg = BudgetConfig(
        mode="standard",
        max_turns=20,
        segment_max_turns=10,
        max_total_tokens=10_000,
        max_wall_seconds=300.0,
        soft_ratio=0.90,
    )

    async def _run() -> list[Any]:
        return [
            ev
            async for ev in stream_agent_turn(
                agent,
                "持续探测全部文件",
                run_state=state,
                budget_config=cfg,
                auto_compact=False,
            )
        ]

    evs = asyncio.run(_run())
    assert not any(e.event_type == "error" for e in evs)
    wrap_stages = [e for e in evs if e.event_type == "stage_change" and e.stage == "预算上限收尾"]
    assert len(wrap_stages) == 1
    assert wrap_stages[0].metadata["budget_dimension"] == "tokens"

    done_ev = [e for e in evs if e.event_type == "done"][-1]
    assert done_ev.metadata["budget_hard_triggered"] is True
    assert done_ev.metadata["budget_hard_dimension"] == "tokens"
    assert "阶段性总结" in done_ev.content
    assert len(done_ev.metadata["input_list"]) >= 4


def test_two_tier_pruning_prevents_unnecessary_full_compaction() -> None:
    """分段检查点优先运行第一级剪枝：把历史压回 max_chars 以下后，无需触发第二级整段摘要。"""

    @function_tool(strict_mode=False)
    def read_large_log(idx: int) -> str:
        """返回大段仿真日志。"""
        return json.dumps(
            {
                "status": "ok",
                "run_id": f"run_log_{idx}",
                "payload": f"LOG_{idx}_" + ("Z" * 4200) + f"_TAIL_{idx}",
            }
        )

    class _LargeLogModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            raise NotImplementedError

        def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            self.step += 1
            cur = self.step

            async def _gen() -> AsyncIterator[Any]:
                if cur <= 2:
                    tc = _call_item(f"c_log_{cur}", "read_large_log", {"idx": cur})
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=1,
                        response=_make_response(f"r_l_{cur}", [tc], input_tokens=500, output_tokens=100),
                    )
                else:
                    msg = "两段日志均已读完并完成分析。"
                    yield ResponseTextDeltaEvent(
                        type="response.output_text.delta",
                        content_index=0,
                        delta=msg,
                        item_id="m_l_done",
                        logprobs=[],
                        output_index=0,
                        sequence_number=1,
                    )
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=2,
                        response=_make_response("r_l_done", [_text_msg("m_l_done", msg)], input_tokens=300, output_tokens=50),
                    )

            return _gen()

    agent = Agent[RunState](
        name="Coordinator",
        instructions="两级剪枝测试",
        model=_LargeLogModel(),
        tools=[read_large_log],
    )
    state = RunState()
    # 两步日志合计约 9000+ 字符，超过 8500*0.65 且超过 8500，但剪枝第 1 条（留最近 1 条）即可降到 ~5500 < 8500
    c_cfg = CompactionConfig(
        max_chars=8500,
        target_keep_turns=1,
        min_turns_to_compact=2,
        enable_tool_result_pruner=True,
        prune_trigger_ratio=0.65,
        prune_keep_recent_outputs=1,
        prune_tool_output_max_chars=1200,
    )

    async def _run() -> list[Any]:
        return [
            ev
            async for ev in stream_agent_turn(
                agent,
                "请依次读取两份日志后汇总",
                run_state=state,
                max_turns=10,
                segment_max_turns=2,
                auto_compact=True,
                compaction_config=c_cfg,
                compaction_mode="rule",
            )
        ]

    evs = asyncio.run(_run())
    prune_stages = [e for e in evs if e.event_type == "stage_change" and e.stage == "工具输出前置剪枝"]
    assert len(prune_stages) >= 1
    done_ev = [e for e in evs if e.event_type == "done"][-1]
    assert done_ev.metadata["mid_run_prunes"] >= 1
    assert done_ev.metadata["mid_run_compactions"] == 0, "剪枝已压回阈值内，不应多余触发第二级整段压缩"
    assert state.budget_summary is not None
    assert state.budget_summary["pruned_tool_outputs"] >= 1
    assert state.budget_summary["pruned_chars_saved"] > 2000


def test_parent_and_subagent_shared_budget_accounting() -> None:
    """主控通过 as_tool 调用子专家时，子专家真实 Token 消耗自动合算进同一本会话预算账本。"""

    class _SubModel(Model):
        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            raise NotImplementedError

        def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            async def _gen() -> AsyncIterator[Any]:
                msg = "SymPy 推导完成：u* = -R^{-1} B^T p"
                yield ResponseTextDeltaEvent(
                    type="response.output_text.delta",
                    content_index=0,
                    delta=msg,
                    item_id="m_sub",
                    logprobs=[],
                    output_index=0,
                    sequence_number=1,
                )
                yield ResponseCompletedEvent(
                    type="response.completed",
                    sequence_number=2,
                    response=_make_response(
                        "r_sub",
                        [_text_msg("m_sub", msg)],
                        input_tokens=1200,
                        output_tokens=300,
                        reasoning_tokens=150,
                    ),
                )

            return _gen()

    class _ParentModel(Model):
        def __init__(self) -> None:
            self.step = 0

        async def get_response(self, *args: Any, **kwargs: Any) -> ModelResponse:
            raise NotImplementedError

        def stream_response(self, *args: Any, **kwargs: Any) -> AsyncIterator[Any]:
            self.step += 1
            cur = self.step

            async def _gen() -> AsyncIterator[Any]:
                if cur == 1:
                    tc = _call_item("c_sub_1", "call_formulator", {"input": "推导 LQR 控制律"})
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=1,
                        response=_make_response("r_p1", [tc], input_tokens=800, output_tokens=200),
                    )
                else:
                    msg = "已汇总 Formulator 推导结果：u* = -R^{-1} B^T p。"
                    yield ResponseTextDeltaEvent(
                        type="response.output_text.delta",
                        content_index=0,
                        delta=msg,
                        item_id="m_p2",
                        logprobs=[],
                        output_index=0,
                        sequence_number=1,
                    )
                    yield ResponseCompletedEvent(
                        type="response.completed",
                        sequence_number=2,
                        response=_make_response("r_p2", [_text_msg("m_p2", msg)], input_tokens=900, output_tokens=100),
                    )

            return _gen()

    sub_agent = Agent[RunState](
        name="Formulator",
        instructions="理论推导子专家",
        model=_SubModel(),
    )
    sub_tool = make_compat_as_tool(
        sub_agent,
        tool_name="call_formulator",
        tool_description="调用 Formulator 做推导",
        max_turns=12,
    )
    parent = Agent[RunState](
        name="Coordinator",
        instructions="主控",
        model=_ParentModel(),
        tools=[sub_tool],
    )
    state = RunState()

    async def _run() -> list[Any]:
        return [
            ev
            async for ev in stream_agent_turn(
                parent,
                "推导 LQR 控制律",
                run_state=state,
                auto_compact=False,
            )
        ]

    evs = asyncio.run(_run())
    done_ev = [e for e in evs if e.event_type == "done"][-1]
    snap = done_ev.metadata["budget_summary"]
    assert snap["parent_tokens"] == 2000  # (800+200) + (900+100)
    assert snap["subagent_tokens"] == 1500  # 1200 + 300
    assert snap["total_tokens"] == 3500
    assert snap["reasoning_tokens"] == 150
    assert snap["subagent_requests"] == 1
    assert snap["subagent_breakdown"].get("Formulator") == 1500
    assert state.budget_summary == snap
