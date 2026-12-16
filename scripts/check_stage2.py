"""第 2 关真实环境验收脚本 + 本地文献管理（--sync / --ingest）+ 交互式文献问答台（--chat）。

常用命令（使用本机 MyPytorch 环境）：
    1. 一键运行第 2 关真实环境验收（自动同步种子语料 + bge-m3/rerank + MiniMax-M4 溯源问答与 0.05 拒答测试）：
       D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage2.py

    2. 把自己的 PDF / .tex / .md 丢进 data/papers/ 后一键增量同步入库：
       D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage2.py --sync

    3. 不挪原文件，直接按任意路径单篇导入本地文献：
       D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage2.py --ingest "D:\\path\\to\\paper.pdf" --cite-key "Author2025"

    4. 启动交互式科研文献问答台（支持对话中途用 /ingest 热插拔导入新论文）：
       D:\\anaconda3\\envs\\MyPytorch\\python.exe scripts\\check_stage2.py --chat
"""

from __future__ import annotations

import argparse
import asyncio
import shlex
import sys
from pathlib import Path

from agents import Agent, Runner
from agents.items import ToolCallItem, ToolCallOutputItem

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dynopt.config import load_settings
from dynopt.knowledge import (
    KnowledgeBase,
    list_indexed_literature,
    search_research_literature,
    set_default_knowledge_base,
)
from dynopt.llm import build_llm_model
from dynopt.streaming import run_agent_streamed, with_human_style

STAGE2_RAG_INSTRUCTIONS = """你是 DynOpt-Master 的科研文献检索与知识问答助手（第 2 关原型）。

严格遵守以下学术溯源与防幻觉铁律：
1. 回答任何涉及论文定理、方程、参数定义、算例标准型或排障经验的问题前，
   **必须先调用 `search_research_literature` 检索本地文献库**；如需查看库里有哪些论文，调用 `list_indexed_literature`。
2. 凡是引用文献库中的公式、结论或数值，**必须在对应句末原样附上工具返回的引用溯源标签 `[cite_key | 章节 | P.页码]`**，
   并善用返回结果中的 `prev_context` / `next_context` 解释公式中每个符号的物理含义。
3. **防幻觉硬闸门铁律**：当 `search_research_literature` 返回 `"grounded": false` 时，
   说明当前文献库中**没有**超过 0.05 置信度阈值的相关依据。此时你必须明确、诚实地告知用户
   “当前本地科研文献库未检索到相关依据（未通过 0.05 防幻觉闸门）”，**严禁凭记忆编造文献内容、定理编号或引用标签**！
"""


def build_stage2_agent(settings, model_override: str | None = None) -> Agent:
    model = build_llm_model(settings, model_name=model_override)
    return Agent(
        name="DynOptLiteratureAgent",
        instructions=with_human_style(STAGE2_RAG_INSTRUCTIONS),
        model=model,
        tools=[search_research_literature, list_indexed_literature],
    )


def _extract_tool_events(result) -> list[tuple[str, str, str]]:
    events: list[tuple[str, str, str]] = []
    for item in result.new_items:
        if isinstance(item, ToolCallItem):
            raw = item.raw_item
            name = getattr(raw, "name", None) or getattr(item, "_resolved_tool_name", "unknown")
            args = getattr(raw, "arguments", "")
            events.append(("call", str(name), str(args)))
        elif isinstance(item, ToolCallOutputItem):
            out = str(item.output)
            preview = out if len(out) <= 320 else out[:320] + " ...[已截断]"
            events.append(("output", "tool_output", preview))
    return events


def run_sync(kb: KnowledgeBase, settings, force: bool = False) -> bool:
    """增量同步 data/papers、data/knowledge/canonical、data/knowledge/pitfalls 全部文献（实时输出进度）。"""
    print("=" * 72, flush=True)
    print(f"[增量同步] 扫描目录: {settings.resolved_data_dir}", flush=True)
    print("=" * 72, flush=True)

    skipped_count = 0
    ingested_count = 0
    error_count = 0

    def _report(idx: int, total: int, r) -> None:
        nonlocal skipped_count, ingested_count, error_count
        if r.status == "skipped_unchanged":
            skipped_count += 1
            # 跳过大量已入库旧文件时保持刷屏整洁，每 25 篇或最后一篇简要汇报一次
            if total <= 20 or idx % 25 == 0 or idx == total:
                print(f"  [{idx}/{total}] ⏭️ 已跳过 {skipped_count} 篇未变更文献...", flush=True)
            return
        if r.status == "error":
            error_count += 1
            print(f"  [{idx}/{total}] ❌ 入库失败 | [{r.corpus_type}] {r.cite_key} | {r.error_message}", flush=True)
            return
        ingested_count += 1
        vec_info = f"向量:{r.embedding_model}" if r.used_dense_vectors else "纯BM25(无向量)"
        print(
            f"  [{idx}/{total}] 🆕 新入库/更新 | [{r.corpus_type}] {r.cite_key} | {r.chunk_count} 切块 | {vec_info}",
            flush=True,
        )

    results = kb.sync_directories(settings.resolved_data_dir, force=force, on_progress=_report)
    if not results:
        print("未在 data/papers 或 data/knowledge 下发现可入库文献（支持 .pdf/.tex/.md/.txt）。", flush=True)
        return False

    print(
        f"\n[同步统计] 共扫描 {len(results)} 篇：新入库/更新 {ingested_count} 篇，"
        f"未变更跳过 {skipped_count} 篇，失败 {error_count} 篇。",
        flush=True,
    )
    return error_count == 0


def run_ingest(
    kb: KnowledgeBase,
    file_path: str,
    corpus_type: str = "paper",
    cite_key: str | None = None,
    force: bool = False,
) -> bool:
    """导入单篇指定路径的本地文献（PDF / .tex / .md / .txt）。"""
    res = kb.ingest_file(
        file_path,
        corpus_type=corpus_type,  # type: ignore[arg-type]
        cite_key=cite_key,
        force=force,
    )
    vec_info = f"向量:{res.embedding_model}" if res.used_dense_vectors else "纯BM25(无向量)"
    print(
        f"[入库完成] status={res.status} | cite_key={res.cite_key} | "
        f"corpus={res.corpus_type} | chunks={res.chunk_count} | {vec_info}"
    )
    return True


async def run_live_acceptance(kb: KnowledgeBase, settings, model_override: str | None) -> bool:
    """运行第 2 关全套真实环境验收（同步入库 + 硅基流动 Hybrid 检索 + MiniMax-M4 溯源问答与 0.05 拒答）。"""
    # 1. 增量同步种子科研语料（含 .tex、双栏 .pdf、canonical、pitfalls）
    sync_ok = run_sync(kb, settings, force=False)
    docs = kb.list_documents()
    print(f"\n当前知识库总计已入库 {len(docs)} 篇文献（SQLite WAL: {kb.store.get_journal_mode()}）。")
    for d in docs:
        print(
            f"  - [{d.corpus_type}] {d.cite_key} ({d.file_type}) | "
            f"{d.chunk_count} chunks | emb={d.embedding_model} (dim={d.embedding_dim})"
        )

    # 2. 直测 Hybrid RAG 管线：库内语义+公式检索 vs 库外 0.05 闸门
    print("\n" + "=" * 72)
    print("[2/3] 直测 Hybrid RAG（BM25 + bge-m3 + RRF + bge-reranker-v2-m3 + 0.05 闸门）")
    print("=" * 72)

    in_resp = kb.search("平均场博弈 MFG 的耦合 HJB-FPK 方程中 nu 和 kappa 代表什么，为什么两个方程扩散项符号相反？", top_k=3)
    print(
        f"- 库内提问 -> grounded={in_resp.grounded}, top_score={in_resp.top_score:.4f}, "
        f"dense={in_resp.used_dense_retrieval}, reranker={in_resp.reranker_model}"
    )
    for h in in_resp.hits:
        print(f"    命中: {h.citation} (rerank={h.rerank_score:.4f}, bm25_rank={h.bm25_rank}, vec_rank={h.vector_rank})")

    pdf_resp = kb.search("H-infinity zero-sum game critical conjugate point gamma_star", top_k=2)
    print(f"- 双栏 PDF 提问 -> grounded={pdf_resp.grounded}, top_score={pdf_resp.top_score:.4f}")
    for h in pdf_resp.hits:
        print(f"    命中: {h.citation} (rerank={h.rerank_score:.4f})")

    out_resp = kb.search("四川正宗麻婆豆腐需要放多少克郫县豆瓣酱和花椒面？", top_k=3)
    print(
        f"- 库外无关提问 -> grounded={out_resp.grounded}, top_score={out_resp.top_score:.4f}, "
        f"refusal={'YES' if out_resp.refusal_reason else 'NO'}"
    )

    rag_ok = (
        in_resp.grounded
        and pdf_resp.grounded
        and any("| P." in h.citation for h in pdf_resp.hits)
        and (not out_resp.grounded)
    )

    # 3. 真实 MiniMax-M4 Agent 端到端两轮验收：库内溯源回答 + 库外如实拒答
    target_model = model_override or settings.llm_model
    print("\n" + "=" * 72)
    print(f"[3/3] 真实 MiniMax Agent 文献问答与防幻觉验收（模型: {target_model}）")
    print("=" * 72)
    agent = build_stage2_agent(settings, model_override=model_override)

    # 3A. 库内科研问题
    q_in = (
        "请查本地文献库回答：在耦合 HJB-FPK 平均场博弈（MFG）中，参数 nu 和 kappa 分别表示什么含义？"
        "两个方程的扩散项正负号有什么区别？以及 H_inf 零和博弈在双栏论文里的共轭点临界值是多少？请带上文献引用标签。"
    )
    print(f"\n[测试 A - 库内问题]\n用户: {q_in}")
    res_in = await Runner.run(agent, q_in)
    ev_in = _extract_tool_events(res_in)
    called_in = [name for kind, name, _ in ev_in if kind == "call"]
    print(f"  🔧 触发工具: {called_in}")
    ans_in = str(res_in.final_output).strip()
    print(f"🤖 回答:\n{ans_in}")

    # 3B. 库外无关问题（验收 0.05 闸门如实拒答）
    q_out = "请检索本地文献库告诉我：四川正宗麻婆豆腐需要放多少克郫县豆瓣酱？如果库里没有请如实说明。"
    print(f"\n[测试 B - 库外防幻觉拒答]\n用户: {q_out}")
    res_out = await Runner.run(agent, q_out)
    ev_out = _extract_tool_events(res_out)
    called_out = [name for kind, name, _ in ev_out if kind == "call"]
    print(f"  🔧 触发工具: {called_out}")
    ans_out = str(res_out.final_output).strip()
    print(f"🤖 回答:\n{ans_out}")

    llm_ok = (
        "search_research_literature" in called_in
        and "search_research_literature" in called_out
        and ("[" in ans_in and "|" in ans_in)
        and any(k in ans_out for k in ("未检索到", "没有", "未收录", "暂无", "0.05"))
    )

    all_ok = sync_ok and rag_ok and llm_ok
    print("\n" + "=" * 72)
    print(f"第 2 关真实环境验收结论: {'PASS (全部通过)' if all_ok else 'FAIL (请查看上方失败项)'}")
    print("=" * 72)
    return all_ok


async def interactive_chat_loop(kb: KnowledgeBase, settings, model_override: str | None) -> int:
    """第 2 关交互式科研文献问答台（支持对话中途 /ingest 热插拔新论文、/sync、/list）。"""
    target_model = model_override or settings.llm_model
    agent = build_stage2_agent(settings, model_override=model_override)
    history: list | None = None

    print("=" * 72)
    print(f"DynOpt-Master 第 2 关文献 RAG 交互台（模型: {target_model}）")
    print("快捷命令:")
    print('  /ingest "D:\\path\\to\\paper.pdf" [cite_key]  -- 即时导入一篇本地 PDF/.tex/.md 文献')
    print("  /sync                                       -- 增量扫描 data/papers 与 data/knowledge")
    print("  /list                                       -- 查看当前库中已入库的全部文献")
    print("  /reset                                      -- 清空对话上下文 | exit 退出")
    print("=" * 72)

    while True:
        try:
            user_text = input("\n你 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出第 2 关文献交互台。")
            return 0

        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit", "q"}:
            print("已退出第 2 关文献交互台。")
            return 0
        if user_text == "/reset":
            history = None
            print("[系统] 对话历史已清空。")
            continue
        if user_text == "/sync":
            run_sync(kb, settings, force=False)
            continue
        if user_text == "/list":
            docs = kb.list_documents()
            print(f"[知识库共 {len(docs)} 篇文献]")
            for d in docs:
                print(f"  - [{d.corpus_type}] {d.cite_key} ({d.file_type}, {d.chunk_count} chunks): {d.title}")
            continue
        if user_text.startswith("/ingest"):
            try:
                parts = shlex.split(user_text, posix=False)
                if len(parts) < 2:
                    print('用法: /ingest "文件路径" [可选 cite_key]')
                    continue
                raw_path = parts[1].strip('"').strip("'")
                ck = parts[2].strip('"').strip("'") if len(parts) >= 3 else None
                run_ingest(kb, raw_path, corpus_type="paper", cite_key=ck)
            except Exception as exc:
                print(f"[入库失败] {type(exc).__name__}: {exc}")
            continue

        run_input = user_text if history is None else history + [{"role": "user", "content": user_text}]
        try:
            summary = await run_agent_streamed(
                agent,
                run_input,
                assistant_label="DynOptLiteratureAgent",
            )
        except Exception as exc:
            print(f"[报错] {type(exc).__name__}: {exc}")
            continue

        history = summary.input_list


def main() -> int:
    parser = argparse.ArgumentParser(description="DynOpt-Master 第 2 关科研文献 Hybrid RAG 工具与验收台")
    parser.add_argument("--sync", action="store_true", help="增量扫描 data/papers 与 data/knowledge 入库")
    parser.add_argument("--force", action="store_true", help="强制重新解析并向量化所有文献")
    parser.add_argument("--ingest", type=str, default=None, help="指定单个本地 PDF/.tex/.md/.txt 路径入库")
    parser.add_argument(
        "--corpus",
        type=str,
        default="paper",
        choices=["paper", "canonical_system", "pitfall_card"],
        help="单篇导入时的语料分仓类别（默认 paper）",
    )
    parser.add_argument("--cite-key", type=str, default=None, help="单篇导入时自定义引用键")
    parser.add_argument("--chat", action="store_true", help="启动交互式科研文献问答台")
    parser.add_argument("--model", type=str, default=None, help="临时覆盖主对话模型名称")
    args = parser.parse_args()

    settings = load_settings(project_root=PROJECT_ROOT)
    kb = KnowledgeBase.from_settings(settings)
    set_default_knowledge_base(kb)

    if args.ingest:
        ok = run_ingest(kb, args.ingest, corpus_type=args.corpus, cite_key=args.cite_key, force=args.force)
        return 0 if ok else 1

    if args.sync:
        ok = run_sync(kb, settings, force=args.force)
        return 0 if ok else 1

    if args.chat:
        return asyncio.run(interactive_chat_loop(kb, settings, args.model))

    ok = asyncio.run(run_live_acceptance(kb, settings, args.model))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
