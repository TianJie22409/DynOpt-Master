"""第 7 关真实环境联调验收脚本：跨会话长期科研记忆 + 轮次级安全上下文压缩（隔离临时 SQLite，绝不污染真实库）。"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.agents import build_research_team
from dynopt.config import load_settings
from dynopt.context import RunState
from dynopt.context_compact import (
    CompactionConfig,
    compact_history_async,
    validate_tool_call_pairing,
)
from dynopt.memory import ResearchMemoryStore, set_default_memory_store
from dynopt.runner import render_event_to_console, stream_agent_turn
from dynopt.tracing import enable_local_jsonl_tracing


async def check_1_cross_session_long_term_memory(temp_db: Path) -> None:
    print("\n================ [检查 1] 跨会话 SQLite 长期科研记忆实测 ================")
    if temp_db.exists():
        temp_db.unlink()

    settings = load_settings(project_root=PROJECT_ROOT)

    # 会话 1：让 Coordinator 记住一条具体且独特的科研习惯
    store_s1 = ResearchMemoryStore(temp_db)
    set_default_memory_store(store_s1)
    team_s1 = build_research_team(settings=settings)
    state_s1 = RunState()
    bag: dict = {"inline_text": False}

    prompt_s1 = (
        "请用长期记忆工具帮我永久记住一条科研偏好："
        "我的默认目标投稿期刊固定为 IEEE Transactions on Automatic Control（10 页双栏），"
        "并且我的个人实验编号前缀约定为 LAB-DYNOPT-42。存好后简单确认即可。"
    )
    print("  [会话 1] 告知偏好并写入 SQLite 长期记忆...")
    async for ev in stream_agent_turn(team_s1.coordinator, prompt_s1, run_state=state_s1, max_turns=6):
        render_event_to_console(ev, state_bag=bag)

    saved = store_s1.list_memories()
    assert len(saved) >= 1, "会话 1 未成功将记忆落库到 SQLite"
    print(f"  [会话 1 验证] SQLite 已落库 {len(saved)} 条记忆：{[e.key for e in saved]}")

    # 会话 2：模拟彻底关闭重开工作台（全新 Store 实例、全新 Team、全新空历史！）
    store_s2 = ResearchMemoryStore(temp_db)
    set_default_memory_store(store_s2)
    team_s2 = build_research_team(settings=settings)
    state_s2 = RunState()
    bag2: dict = {"inline_text": False}
    answer_s2 = ""

    prompt_s2 = "请直接告诉我：根据我之前保存的长期科研偏好，我的默认目标期刊和个人实验编号前缀分别是什么？"
    print("\n  [会话 2] 全新空历史重启工作台，验证自动动态注入与回忆...")
    async for ev in stream_agent_turn(team_s2.coordinator, prompt_s2, run_state=state_s2, max_turns=6):
        render_event_to_console(ev, state_bag=bag2)
        if ev.event_type == "done":
            answer_s2 = ev.content

    assert "IEEE" in answer_s2 or "Automatic Control" in answer_s2, f"会话 2 未能回忆出目标期刊: {answer_s2}"
    assert "LAB-DYNOPT-42" in answer_s2, f"会话 2 未能回忆出实验编号前缀: {answer_s2}"
    assert "**" not in answer_s2 and "——" not in answer_s2, f"输出残余 AI 味符号: {answer_s2}"
    print("  [通过] 跨会话长期科研记忆自动动态注入与回忆验证通过。")


async def check_2_turn_safe_compaction_with_live_minimax() -> None:
    print("\n================ [检查 2] 厂商中立轮次级安全压缩 + MiniMax-M4 续聊实测 ================")
    settings = load_settings(project_root=PROJECT_ROOT)
    team = build_research_team(settings=settings)
    state = RunState()

    # 构造带真实成对 function_call / function_call_output 的超长历史
    verbose_pad = "历史网格残差日志样本: " + ("node_err=3.1e-5; " * 55)
    long_history = [
        {"role": "user", "content": "帮我运行一次 Duffing 振子最优控制求解并做硬校验。"},
        {"type": "function_call", "call_id": "c_s7_1", "name": "run_in_cuda_sandbox", "arguments": '{"code":"duffing"}'},
        {
            "type": "function_call_output",
            "call_id": "c_s7_1",
            "output": '{"run_id":"run_stage7_duffing_99","J_total":1.7999,"ode_rollout_max_error":2.68e-5} ' + verbose_pad,
        },
        {"role": "assistant", "content": "本次 Duffing 求解已完成，run_id 为 run_stage7_duffing_99，J_total = 1.7999，确定性校验通过。"},
        {"role": "user", "content": "把求解日志里的步长和网格细节再记录一下。"},
        {"role": "assistant", "content": "本次采用 6 步同伦延拓，网格节点 121 个。" + verbose_pad},
        {"role": "user", "content": "请检查一下共享白板状态。"},
        {"type": "function_call", "call_id": "c_s7_3", "name": "read_run_state", "arguments": "{}"},
        {"type": "function_call_output", "call_id": "c_s7_3", "output": '{"run_id":"run_stage7_duffing_99","verification_passed":true}'},
        {"role": "assistant", "content": "共享白板已确认记录 run_stage7_duffing_99 且校验通过。"},
        {"role": "user", "content": "好的，接下来准备基于这次结果继续讨论。"},
        {"role": "assistant", "content": "没问题，随时告诉我下一步要查什么。"},
    ]

    # 使用真实 MiniMax-M4 执行 LLM 摘要压缩
    cfg = CompactionConfig(max_chars=700, target_keep_turns=2, min_turns_to_compact=3)
    compacted, rep = await compact_history_async(
        long_history,
        config=cfg,
        mode="llm",
        settings=settings,
    )
    assert rep.compacted is True
    assert rep.mode == "llm", f"期望 LLM 压缩模式，实际为 {rep.mode}"
    assert rep.pairing_valid is True and validate_tool_call_pairing(compacted)[0] is True
    assert rep.compacted_chars < rep.original_chars
    print(
        f"  [压缩审计] mode={rep.mode}, 条数 {rep.original_items}->{rep.compacted_items}, "
        f"字符 {rep.original_chars}->{rep.compacted_chars}, 摘要前 {rep.summarized_turns} 轮, 保留最近 {rep.kept_turns} 轮"
    )
    print(f"  [摘要预览] {rep.summary_preview}")

    # 将压缩后的历史（含保留的 c_s7_3 工具调用对）直接发给真实 MiniMax-M4 续聊，验证零 400 错且信息不丢
    followup = compacted + [
        {
            "role": "user",
            "content": "请不查工具直接回答：前面那次 Duffing 求解的 run_id 和 J_total 分别是多少？简短回复即可。",
        }
    ]
    bag: dict = {"inline_text": False}
    answer = ""
    had_error = False
    async for ev in stream_agent_turn(
        team.coordinator,
        followup,
        run_state=state,
        max_turns=4,
        auto_compact=False,
    ):
        render_event_to_console(ev, state_bag=bag)
        if ev.event_type == "error":
            had_error = True
        if ev.event_type == "done":
            answer = ev.content

    assert had_error is False, "压缩后续聊出现运行报错（疑似工具调用配对或角色交替异常）"
    assert "run_stage7_duffing_99" in answer, f"续聊丢失了压缩前的 run_id: {answer}"
    assert "1.7999" in answer, f"续聊丢失了压缩前的 J_total: {answer}"
    assert "**" not in answer and "——" not in answer, f"输出残余 AI 味符号: {answer}"
    print("  [通过] 压缩后续聊零 400 报错，且模型准确保留了压缩前的 run_id 与 J_total。")


async def main() -> None:
    enable_local_jsonl_tracing()
    temp_db = PROJECT_ROOT / "runs" / "stage7_check_memory.sqlite"
    try:
        await check_1_cross_session_long_term_memory(temp_db)
        await check_2_turn_safe_compaction_with_live_minimax()
    finally:
        set_default_memory_store(None)
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(temp_db) + suffix)
            if p.is_file():
                try:
                    p.unlink()
                except Exception:
                    pass

    print("\n============================================================")
    print("第 7 关（SQLite 长期科研记忆 + 轮次级安全上下文压缩）真实环境验收全部通过。")
    print("============================================================")


if __name__ == "__main__":
    asyncio.run(main())
