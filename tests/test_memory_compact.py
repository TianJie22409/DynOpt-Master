"""第 7 关零 Token 单元测试：SQLite WAL 长期科研记忆、动态提示词注入与轮次级安全上下文压缩。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from agents import FunctionTool, RunContextWrapper
from agents.tool_context import ToolContext

from dynopt.agents import build_research_team
from dynopt.context import RunState
from dynopt.context_compact import (
    COMPACTION_HEADER,
    CompactionConfig,
    compact_history,
    compact_history_async,
    group_history_into_atomic_turns,
    validate_tool_call_pairing,
)
from dynopt.memory import (
    ResearchMemoryStore,
    delete_research_memory,
    save_research_memory,
    search_research_memory,
    set_default_memory_store,
)


# ============================================================================
# 1. SQLite WAL 长期科研记忆库：CRUD、幂等覆盖、跨实例持久化与关键词召回
# ============================================================================


def test_memory_store_wal_crud_upsert_and_cross_instance_persistence(tmp_path: Path) -> None:
    """验证 SQLite WAL 模式、key 幂等覆盖、重要度排序、中英检索与跨实例持久化。"""
    db_file = tmp_path / "memory.sqlite"
    store1 = ResearchMemoryStore(db_file)

    # 确认已启用 WAL 模式
    with store1._connect() as conn:
        journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(journal_mode).lower() == "wal"

    # 写入两条记忆，再覆盖同一 key
    e1 = store1.upsert("target_journal", "默认投 Elsevier 期刊", category="preference", importance=4)
    assert e1.key == "target_journal"
    e1_updated = store1.upsert(
        "target_journal",
        "默认投 IEEE Transactions on Automatic Control (10 页双栏)",
        category="preference",
        importance=5,
    )
    assert e1_updated.importance == 5
    store1.upsert("cost_convention", "统一使用全局极小化代价泛函约定", category="convention", importance=4)

    # 重新打开一个全新实例模拟“重启工作台”，确认数据持久存在且无重复键
    store2 = ResearchMemoryStore(db_file)
    all_entries = store2.list_memories()
    assert len(all_entries) == 2
    assert all_entries[0].key == "target_journal"
    assert "IEEE" in all_entries[0].content

    # 中英文混合关键词检索与 hit_count 递增
    hits = store2.search("投稿期刊 IEEE")
    assert len(hits) >= 1
    assert hits[0].key == "target_journal"
    reloaded = store2.get("target_journal")
    assert reloaded is not None and reloaded.hit_count == 1

    # 动态注入提示词块格式检查
    block = store2.render_prompt_block(limit=5)
    assert "target_journal" in block
    assert "cost_convention" in block

    # 删除记忆
    assert store2.delete("cost_convention") is True
    assert store2.delete("nonexistent_key") is False
    assert len(store2.list_memories()) == 1


def test_memory_function_tools_minimax_rules_and_dynamic_coordinator_injection(tmp_path: Path) -> None:
    """验证 3 个记忆工具遵守 MiniMax 铁律，且 Coordinator 动态提示词实时反映最新记忆。"""
    for tool in (save_research_memory, search_research_memory, delete_research_memory):
        assert isinstance(tool, FunctionTool)
        assert tool.strict_json_schema is False
        assert tool.name.isascii()

    store = ResearchMemoryStore(tmp_path / "coord_memory.sqlite")
    try:
        set_default_memory_store(store)
        team = build_research_team(model="dummy-minimax-model")

        # 空库时提示词不含“长期科研记忆”段落（零冗余 Token）
        prompt_empty = asyncio.run(team.coordinator.get_system_prompt(RunContextWrapper(RunState())))
        assert prompt_empty is not None
        assert "长期科研记忆（优先遵守" not in prompt_empty

        # 模拟 Agent 调用 save_research_memory 工具
        save_args = json.dumps(
            {
                "key": "gpu_cap",
                "content": "RTX 5060 Ti 沙盒训练默认显存上限保持 0.7",
                "category": "project_fact",
                "importance": 5,
            }
        )
        save_ctx = ToolContext(
            context=None,
            tool_name=save_research_memory.name,
            tool_call_id="c_mem_save",
            tool_arguments=save_args,
        )
        save_res = json.loads(asyncio.run(save_research_memory.on_invoke_tool(save_ctx, save_args)))
        assert save_res["status"] == "ok"

        # 无需重建 Coordinator，下一轮 get_system_prompt 自动实时注入刚存的记忆
        prompt_with_mem = asyncio.run(team.coordinator.get_system_prompt(RunContextWrapper(RunState())))
        assert prompt_with_mem is not None
        assert "gpu_cap" in prompt_with_mem
        assert "RTX 5060 Ti" in prompt_with_mem

        # 检索与删除工具联测
        search_args = json.dumps({"query": "显存"})
        search_ctx = ToolContext(
            context=None,
            tool_name=search_research_memory.name,
            tool_call_id="c_mem_search",
            tool_arguments=search_args,
        )
        search_res = json.loads(asyncio.run(search_research_memory.on_invoke_tool(search_ctx, search_args)))
        assert search_res["count"] == 1

        del_args = json.dumps({"key": "gpu_cap"})
        del_ctx = ToolContext(
            context=None,
            tool_name=delete_research_memory.name,
            tool_call_id="c_mem_del",
            tool_arguments=del_args,
        )
        del_res = json.loads(asyncio.run(delete_research_memory.on_invoke_tool(del_ctx, del_args)))
        assert del_res["deleted"] is True

        prompt_after_del = asyncio.run(team.coordinator.get_system_prompt(RunContextWrapper(RunState())))
        assert prompt_after_del is not None and "gpu_cap" not in prompt_after_del
    finally:
        set_default_memory_store(None)


# ============================================================================
# 2. 轮次级原子分组与安全上下文压缩（绝不拆散工具调用对）
# ============================================================================


def _build_realistic_sdk_history() -> list[dict]:
    """构造 6 轮包含并行/多步工具调用与长文本的真实 SDK input_list 结构。"""
    big_log = "收敛残差记录: " + ("step residual=1.2e-4; " * 45)
    return [
        # Turn 1：带并行双工具调用
        {"role": "user", "content": "请先查一下 Duffing 振子标准型并推导方程。"},
        {"type": "function_call", "call_id": "call_1a", "name": "search_research_literature", "arguments": '{"query":"Duffing"}'},
        {"type": "function_call", "call_id": "call_1b", "name": "derive_optimal_control_system", "arguments": '{"problem_id":"duffing"}'},
        {"type": "function_call_output", "call_id": "call_1a", "output": "命中 [canonical_control_benchmarks | Duffing | P.1] " + big_log},
        {"type": "function_call_output", "call_id": "call_1b", "output": '{"status":"ok","sympy_check_passed":true}'},
        {"role": "assistant", "content": "已推导完成 Duffing 振子的 Hamiltonian 与伴随方程。"},
        # Turn 2：带链式沙盒求解与确定性校验工具对
        {"role": "user", "content": "帮我在沙盒跑一下并执行硬校验。"},
        {"type": "function_call", "call_id": "call_2a", "name": "run_in_cuda_sandbox", "arguments": '{"code":"print(1)"}'},
        {"type": "function_call_output", "call_id": "call_2a", "output": '{"run_id":"run_20261214_duff","J_total":1.7999,"artifacts_dir":"runs/run_20261214_duff/artifacts"} ' + big_log},
        {"type": "function_call", "call_id": "call_2b", "name": "verify_solution_artifacts", "arguments": '{"run_id":"run_20261214_duff"}'},
        {"type": "function_call_output", "call_id": "call_2b", "output": '{"passed":true,"ode_rollout_max_error":2.68e-5}'},
        {"role": "assistant", "content": "Hard Gate PASS，run_20261214_duff 测得 J_total = 1.7999，ode_rollout_max_error = 2.68e-5。"},
        # Turn 3：较长讨论轮
        {"role": "user", "content": "再帮我解释一下为什么同伦延拓能稳定两点边值问题？"},
        {"role": "assistant", "content": "同伦延拓从线性问题出发逐步增大非线性系数，避免牛顿迭代陷入奇异雅可比。" + (" 补充细节。" * 40)},
        # Turn 4：保留区起点的工具调用轮
        {"role": "user", "content": "检查一下白板摘要。"},
        {"type": "function_call", "call_id": "call_4a", "name": "read_run_state", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "call_4a", "output": '{"run_id":"run_20261214_duff"}'},
        {"role": "assistant", "content": "白板已同步 run_20261214_duff。"},
        # Turn 5：最近第 2 轮
        {"role": "user", "content": "接下来准备画一张论文框架图。"},
        {"role": "assistant", "content": "好的，随时可以移交 Illustrator 选模板。"},
        # Turn 6：最新一轮
        {"role": "user", "content": "先总结一下当前的全部关键指标。"},
    ]


def test_atomic_turn_grouping_and_pairing_validator() -> None:
    """验证原子分组准确切成 6 轮且每轮内部工具调用闭合，并能抓出孤儿 call_id。"""
    history = _build_realistic_sdk_history()
    turns = group_history_into_atomic_turns(history)
    assert len(turns) == 6
    for t in turns:
        ok, issues = validate_tool_call_pairing(t)
        assert ok is True, f"原子轮次内部工具配对异常: {issues}"

    # 故意拆散 call_1a 的输出，验证校验器精准报警
    broken_orphan_call = [
        {"role": "user", "content": "hi"},
        {"type": "function_call", "call_id": "c_orphan", "name": "foo", "arguments": "{}"},
    ]
    ok1, issues1 = validate_tool_call_pairing(broken_orphan_call)
    assert ok1 is False and any("c_orphan" in msg for msg in issues1)

    broken_orphan_out = [
        {"role": "user", "content": "hi"},
        {"type": "function_call_output", "call_id": "c_ghost", "output": "ok"},
    ]
    ok2, issues2 = validate_tool_call_pairing(broken_orphan_out)
    assert ok2 is False and any("c_ghost" in msg for msg in issues2)


def test_rule_compaction_reduces_chars_preserves_facts_and_keeps_pairing_valid() -> None:
    """验证规则压缩缩小上下文、保留关键指标与 run_id、不拆工具对且保持严格角色交替。"""
    history = _build_realistic_sdk_history()
    cfg = CompactionConfig(max_chars=600, target_keep_turns=3, min_turns_to_compact=4)
    new_items, rep = compact_history(history, config=cfg)

    assert rep.compacted is True
    assert rep.mode == "rule"
    assert rep.summarized_turns == 3
    assert rep.kept_turns == 3
    assert rep.compacted_chars < rep.original_chars
    assert rep.pairing_valid is True
    assert validate_tool_call_pairing(new_items)[0] is True

    # 严格 user -> assistant -> user 交替，避免国产 OpenAI 兼容接口报 400
    assert new_items[0]["role"] == "user"
    assert COMPACTION_HEADER in new_items[0]["content"]
    assert new_items[1]["role"] == "assistant"
    assert new_items[2]["role"] == "user"

    # 前序关键科研事实（run_id、J_total、Hard Gate PASS）必须被抢救进摘要
    summary_text = new_items[0]["content"]
    assert "run_20261214_duff" in summary_text
    assert "1.7999" in summary_text
    assert "Hard Gate PASS" in summary_text

    # 保留区第 4 轮的 call_4a 工具调用对必须原封不动存在
    kept_call_ids = {item.get("call_id") for item in new_items if isinstance(item, dict) and item.get("call_id")}
    assert "call_4a" in kept_call_ids
    assert "call_1a" not in kept_call_ids


def test_async_llm_compaction_and_graceful_fallback_on_error() -> None:
    """验证异步 LLM 摘要模式与网络故障自动降级规则摘要（绝不崩溃）。"""
    history = _build_realistic_sdk_history()
    cfg = CompactionConfig(max_chars=600, target_keep_turns=2, min_turns_to_compact=4)

    async def fake_llm_ok(transcript: str) -> str:
        assert "run_20261214_duff" in transcript
        return "已完成 Duffing 求解（run_20261214_duff，J_total = 1.7999，校验通过）。"

    new_items, rep = asyncio.run(
        compact_history_async(history, config=cfg, mode="llm", summarizer_fn=fake_llm_ok)
    )
    assert rep.compacted is True
    assert rep.mode == "llm"
    assert rep.pairing_valid is True
    assert "run_20261214_duff" in new_items[0]["content"]

    async def fake_llm_fail(_transcript: str) -> str:
        raise RuntimeError("simulated network timeout")

    fallback_items, fallback_rep = asyncio.run(
        compact_history_async(history, config=cfg, mode="llm", summarizer_fn=fake_llm_fail)
    )
    assert fallback_rep.compacted is True
    assert fallback_rep.mode == "rule_fallback"
    assert fallback_rep.pairing_valid is True
    assert validate_tool_call_pairing(fallback_items)[0] is True


def test_repeated_compaction_rolls_forward_without_duplicate_headers() -> None:
    """连续多轮触发二次压缩时，旧摘要干净滚动合并，不叠加多层套娃标题。"""
    history = _build_realistic_sdk_history()
    cfg = CompactionConfig(max_chars=500, target_keep_turns=2, min_turns_to_compact=3)
    once_items, rep1 = compact_history(history, config=cfg)
    assert rep1.compacted is True

    # 追加两轮新对话后二次强制压缩
    extended = once_items + [
        {"role": "assistant", "content": "已总结完毕。"},
        {"role": "user", "content": "再帮我核对一下控制边界条件。"},
        {"role": "assistant", "content": "控制边界条件已确认。"},
        {"role": "user", "content": "进入下一步吧。"},
    ]
    twice_items, rep2 = compact_history(extended, config=cfg, force=True)
    assert rep2.compacted is True
    assert validate_tool_call_pairing(twice_items)[0] is True
    assert twice_items[0]["content"].count(COMPACTION_HEADER) == 1
