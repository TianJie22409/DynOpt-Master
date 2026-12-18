"""零 Token 确定性前置意图路由器（Plan A：高置信单领域直达专员 + 混合多阶段留给总控 + 跨领域平滑重路由）。

设计原则：
    1. 零 LLM 消耗、零副作用、毫秒级确定性评分；
    2. 严禁劫持短续接回复（如「继续」「好」「下一步」）：若当前会话已在某专员接管中，短续接原样留在原专员；
    3. 严禁劫持跨多阶段全链路任务（如「查文献找创新点 + 写代码仿真 + 写完整论文」）：多专员得分并列/竞争时交回 Coordinator 统筹；
    4. 支持跨领域热切换：即便上一轮在 PaperWriter，只要用户新指令明确发出高置信跨领域信号（如「现在帮我做投稿前内审」「用 Nature-Figure 重画图 3」），自动切往新专员；
    5. 用户显式指定（`target_agent != "auto"`）永远拥有最高优先级，不被前置路由器覆盖。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional

RouteConfidence = Literal["high", "medium", "low"]

HANDOFF_SPECIALIST_NAMES: frozenset[str] = frozenset(
    {"Coder", "Debugger", "Illustrator", "PaperWriter", "Reviewer"}
)

# 明确短续接 / 确认口令：若会话已有活跃专员，绝不触发跨专员抢跳
_SHORT_CONTINUATION_RE = re.compile(
    r"^(?:"
    r"继续|jixu|continue|go\s*on|next|下一步|接着做|继续做|继续吧|好|好的|可以|行|同意|确认|"
    r"开始|开始吧|做吧|执行|按方案\s*\d+|选\s*[a-z0-9]+|写完了吗|改好了吗|画完了吗|跑完了吗|审完了吗"
    r")[\s。！!？?，,.]*$",
    re.IGNORECASE,
)

# 显式指派某位专员的强信号（+8）
_EXPLICIT_AGENT_PATTERNS: dict[str, re.Pattern[str]] = {
    "Reviewer": re.compile(
        r"(?:让|交给|移交|切到|换|用|叫|请)\s*(?:reviewer|学术审查员|审查员|审稿人)\b|\btransfer_to_reviewer\b",
        re.IGNORECASE,
    ),
    "Illustrator": re.compile(
        r"(?:让|交给|移交|切到|换|用|叫|请)\s*(?:illustrator|绘图专员|画图专员|学术绘图)\b|\btransfer_to_illustrator\b",
        re.IGNORECASE,
    ),
    "PaperWriter": re.compile(
        r"(?:让|交给|移交|切到|换|用|叫|请)\s*(?:paper\s*writer|paperwriter|论文专员|写作专员)\b|\btransfer_to_paper_writer\b",
        re.IGNORECASE,
    ),
    "Coder": re.compile(
        r"(?:让|交给|移交|切到|换|用|叫|请)\s*(?:coder|编程专员|代码专员|科研编程)\b|\btransfer_to_coder\b",
        re.IGNORECASE,
    ),
    "Debugger": re.compile(
        r"(?:让|交给|移交|切到|换|用|叫|请)\s*(?:debugger|排障专员|物理排障)\b|\btransfer_to_debugger\b",
        re.IGNORECASE,
    ),
}

# 显式多阶段全链路特征（命中后提高直达门槛，确保由 Coordinator 统筹拆解）
_MULTI_STAGE_ORCHESTRATION_RE = re.compile(
    r"(?:全链路|端到端|一条龙|从零到投稿|从选题到论文|选题交叉|找几个.*选题|做论文选题)",
    re.IGNORECASE,
)

# 各专员核心意图规则：(正则表达式, 权重, 可读中文标签)
_DOMAIN_RULES: dict[str, list[tuple[re.Pattern[str], int, str]]] = {
    "Reviewer": [
        (re.compile(r"投稿前内审|投前自审|内部审查|自稿内审|对抗式内审|模拟审稿|reviewer\s*#?2|referee\s*report", re.IGNORECASE), 6, "投稿前内审/Referee 审稿"),
        (re.compile(r"审稿报告|审稿意见书|同行评议|外部审稿|帮我审稿|审一下.*(?:稿|论文|pdf|tex)|审阅.*(?:稿件|论文|pdf|投稿)|五方一致性|只出报告|不改稿", re.IGNORECASE), 5, "独立学术审稿"),
        (re.compile(r"rebuttal.*核查|二审.*核查|逐条核查.*回复|列出.*待修改(?:项目)?清单|排雷清单|审稿体检", re.IGNORECASE), 5, "审稿清单/二审核查"),
        (re.compile(r"有待投稿.*(?:论文|稿件)|检查.*(?:硬伤|漏洞|ai\s*腔)", re.IGNORECASE), 3, "稿件硬伤核查"),
    ],
    "Illustrator": [
        (re.compile(r"^/skill\s+nature[-_]?figure\b|nature[-_]?figure", re.IGNORECASE), 7, "Nature-Figure 科研绘图"),
        (re.compile(r"方法框架图|框架图|架构图|技术路线图|\.pptx\b|可编辑.*ppt|ppt.*框架图|dl_framework", re.IGNORECASE), 6, "可编辑 PPTX 方法框架图"),
        (re.compile(r"状态轨迹图|脉冲控制图|控制轨迹图|相图|消融热图|森林图|雷达图|多面板图|stem\s*图|plot_control_trajectories", re.IGNORECASE), 6, "出版级控制与多面板科研曲线"),
        (re.compile(r"科研绘图|论文配图|数据可视化|重画.*图|润色.*(?:图|可视化)|画一张.*图|出图.*(?:svg|pdf|png)|调整.*图.*排布|图片.*大小.*排布", re.IGNORECASE), 4, "科研数据可视化与版式精修"),
    ],
    "PaperWriter": [
        (re.compile(r"换模板|改投\s*(?:ieee|elsevier|springer|automatica|tac|asr|aiaa|siam|neurips|nature|mdpi)|ieeetran|elsarticle|sn-jnl|siamart|new-aiaa", re.IGNORECASE), 6, "顶刊 LaTeX 模板迁移与排版"),
        (re.compile(r"写论文|论文写作|(?:撰写|写出|写成|写一下|写一份|写一篇).*(?:论文|稿件|章节|摘要|引言|实验部分|实验章节|方法部分|结论|latex)|投稿级.*(?:论文|latex|稿件)|一步成稿|latex\s*稿件", re.IGNORECASE), 5, "学术论文章节撰写"),
        (re.compile(r"引文审计|参考文献.*(?:规则|目录|配额|补充|对齐)|bibtex|refs\.bib|compile_latex|编译.*(?:pdf|latex|tex)|arxiv.*(?:打包|上传包)|overfull", re.IGNORECASE), 5, "LaTeX 编译与 BibTeX 引文治理"),
        (re.compile(r"(?:修改|润色|改写|重写).*(?:论文|稿件|正文|摘要|引言|\.tex)|\.tex\b", re.IGNORECASE), 4, "论文改稿与 TeX 修订"),
    ],
    "Coder": [
        (re.compile(r"私有代码库|本地代码库|代码库.*(?:复用|检索|查找|克隆|沉淀)|list_code_recipes|沉淀入库|存进代码库|存回代码库", re.IGNORECASE), 7, "私有科研代码库复用与沉淀"),
        (re.compile(r"\b(?:mp[-_]?dqn|p[-_]?dqn|h[-_]?ppo|h[-_]?sac|hyar|cleanrl|deepxde|pinns[-_]?torch|raissi|pinnacle|neuraloperator|scikit[-_]?fem|fipy|pysindy|pykoopman|pydmd|torchdiffeq|torchsde|scvx|ilqgames|deepreach)\b", re.IGNORECASE), 5, "经典算法基线复现与改参"),
        (re.compile(r"(?:写|编写|实现|搭建|重构|改写).*(?:代码|脚本|工程|训练程序|训练脚本|算法|环境|求解代码)|复现.*(?:代码|算法|论文代码)|参数化动作.*(?:代码|实现|训练)", re.IGNORECASE), 5, "多文件科研工程代码开发"),
        (re.compile(r"后台训练|启动.*训练|重训|跑训练|冒烟测试|消融.*脚本|有限元.*(?:代码|求解器)|有限体积.*(?:代码|求解器)|谱方法.*(?:代码|脚本)", re.IGNORECASE), 4, "科研训练工程与冒烟调度"),
    ],
    "Debugger": [
        (re.compile(r"\bE[0-5]_[A-Z_]+\b|物理校验(?:失败|不通过)|确定性校验(?:失败|不通过)|校验没通过", re.IGNORECASE), 6, "E0–E5 物理校验失败排障"),
        (re.compile(r"traceback|报错.*排查|排查.*报错|求解失败|为什么.*(?:发散|nan|报错|崩溃)|梯度爆炸|数值发散.*修|物理排障", re.IGNORECASE), 5, "报错根因排查与物理修复"),
    ],
}

# 反信号规则：避免把“根据审稿清单改稿/跑实验”误派给只读 Reviewer
_REVIEWER_ANTI_RE = re.compile(
    r"(?:按|根据|照着).*(?:修改清单|审稿意见|清单).*(?:修改|完善|做|改稿|重写|落实|修)|"
    r"(?:帮我|直接)\s*(?:改稿|修改论文|重写|补实验|跑仿真)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AgentRouteDecision:
    """前置确定性意图路由结果。"""

    target_agent: str
    confidence: RouteConfidence
    reason: str
    auto_routed: bool
    switched_from: Optional[str] = None
    scores: tuple[tuple[str, int], ...] = ()


def route_user_intent(
    message: str,
    *,
    active_agent_name: Optional[str] = None,
    has_history: bool = False,
) -> AgentRouteDecision:
    """按零 Token 确定性规则判定本轮对话最适合的起始专员（供 `target_agent='auto'` 模式调用）。"""
    text = (message or "").strip()
    cur_specialist = active_agent_name if (has_history and active_agent_name in HANDOFF_SPECIALIST_NAMES) else None

    if not text:
        if cur_specialist:
            return AgentRouteDecision(
                target_agent=cur_specialist,
                confidence="low",
                reason="空文本附件输入，沿用当前活跃专员",
                auto_routed=False,
            )
        return AgentRouteDecision(
            target_agent="Coordinator",
            confidence="low",
            reason="默认由科研总控统筹",
            auto_routed=False,
        )

    # 1. 短续接指令或后台任务自动唤醒通知一律沿用当前活跃专员，防止中途打断/唤醒被误切换
    if text.startswith("【系统后台任务完成自动唤醒通知】"):
        return AgentRouteDecision(
            target_agent=cur_specialist or "Coordinator",
            confidence="high",
            reason="后台任务完成唤醒，沿用原负责专员读取结果继续汇报",
            auto_routed=False,
        )

    if cur_specialist and _SHORT_CONTINUATION_RE.match(text):
        return AgentRouteDecision(
            target_agent=cur_specialist,
            confidence="high",
            reason=f"承接当前活跃专员 {cur_specialist} 继续推进",
            auto_routed=False,
        )

    # 2. 显式点名某位专员（如「交给 Coder」「移交 Reviewer」）
    for ag_name, pat in _EXPLICIT_AGENT_PATTERNS.items():
        if pat.search(text):
            return AgentRouteDecision(
                target_agent=ag_name,
                confidence="high",
                reason=f"识别到明确指定移交 {ag_name}",
                auto_routed=True,
                switched_from=cur_specialist if (cur_specialist and cur_specialist != ag_name) else None,
                scores=((ag_name, 10),),
            )

    # 3. 逐领域计算确定性信号分与命中原因
    scores: dict[str, int] = {}
    reasons: dict[str, list[str]] = {}
    for ag_name, rules in _DOMAIN_RULES.items():
        total = 0
        hits: list[str] = []
        for pat, weight, label in rules:
            if pat.search(text):
                total += weight
                hits.append(label)
        if total > 0:
            scores[ag_name] = total
            reasons[ag_name] = hits

    # Reviewer 反信号保护：要求“按清单改稿/修论文/补实验”时绝不误进只读 Reviewer
    if "Reviewer" in scores and _REVIEWER_ANTI_RE.search(text):
        scores.pop("Reviewer", None)
        reasons.pop("Reviewer", None)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked_tuple = tuple(ranked)

    # 4. 明确多阶段全链路需求（例如同时要求写代码+写论文、或选题交叉全流程）交由 Coordinator 统筹拆解
    is_multi_stage = bool(_MULTI_STAGE_ORCHESTRATION_RE.search(text))
    strong_domains = [name for name, sc in ranked if sc >= 4]
    if is_multi_stage and len(strong_domains) >= 2:
        return AgentRouteDecision(
            target_agent="Coordinator",
            confidence="high",
            reason="检测到跨阶段全链路科研任务，交由 Coordinator 统筹拆解并分步派单",
            auto_routed=False,
            scores=ranked_tuple,
        )

    if ranked:
        top_agent, top_score = ranked[0]
        runner_up_score = ranked[1][1] if len(ranked) >= 2 else 0
        margin = top_score - runner_up_score

        # 特殊兼容：`/skill nature-figure ... 插入文章编译` 以 Illustrator 优先出图，图完再交回总控/PaperWriter
        is_nature_skill_cmd = bool(re.match(r"^/skill\s+nature[-_]?figure\b", text, re.IGNORECASE))
        if is_nature_skill_cmd:
            return AgentRouteDecision(
                target_agent="Illustrator",
                confidence="high",
                reason="命中 `/skill nature-figure`，直达学术绘图专员 Illustrator（内置 Nature-Figure QA 门禁）",
                auto_routed=True,
                switched_from=cur_specialist if (cur_specialist and cur_specialist != "Illustrator") else None,
                scores=ranked_tuple,
            )

        # 若当前已在某专员中，只有新领域明显占优（分数 >= 5 且领先 >= 2）才触发跨领域热切换
        if cur_specialist:
            if top_agent == cur_specialist:
                return AgentRouteDecision(
                    target_agent=cur_specialist,
                    confidence="high",
                    reason=f"延续当前专员 {cur_specialist}（{'、'.join(reasons[cur_specialist][:2])}）",
                    auto_routed=False,
                    scores=ranked_tuple,
                )
            if top_score >= 5 and margin >= 2 and not is_multi_stage:
                return AgentRouteDecision(
                    target_agent=top_agent,
                    confidence="high",
                    reason=f"检测到任务切换至「{'、'.join(reasons[top_agent][:2])}」，自动从 {cur_specialist} 切换至 {top_agent}",
                    auto_routed=True,
                    switched_from=cur_specialist,
                    scores=ranked_tuple,
                )
            # 新领域信号不够强或与原领域混合 -> 若多领域竞争回总控，否则留在当前专员
            if len(strong_domains) >= 2 and cur_specialist not in strong_domains:
                return AgentRouteDecision(
                    target_agent="Coordinator",
                    confidence="medium",
                    reason="检测到多领域复合新任务，交回 Coordinator 统筹调度",
                    auto_routed=True,
                    switched_from=cur_specialist,
                    scores=ranked_tuple,
                )
            return AgentRouteDecision(
                target_agent=cur_specialist,
                confidence="medium",
                reason=f"保持当前活跃专员 {cur_specialist} 继续上下文对话",
                auto_routed=False,
                scores=ranked_tuple,
            )

        # 无活跃专员（新会话或当前在 Coordinator）：单一领域高置信胜出（>=4 且领先 >=2）即首跳直达
        if top_score >= 4 and margin >= 2 and not is_multi_stage:
            return AgentRouteDecision(
                target_agent=top_agent,
                confidence="high" if top_score >= 5 else "medium",
                reason=f"命中「{'、'.join(reasons[top_agent][:2])}」，自动直达 {top_agent} 专员",
                auto_routed=True,
                scores=ranked_tuple,
            )

        # 两个以上强领域并列（例如既要写代码仿真又要写论文），留给 Coordinator 统筹
        if len(strong_domains) >= 2:
            return AgentRouteDecision(
                target_agent="Coordinator",
                confidence="medium",
                reason=f"任务横跨多个专业领域（{' + '.join(strong_domains[:3])}），由 Coordinator 统筹分步调度",
                auto_routed=False,
                scores=ranked_tuple,
            )

    # 5. 无明显单领域信号：若有活跃专员则保持，否则由 Coordinator 统筹
    if cur_specialist:
        return AgentRouteDecision(
            target_agent=cur_specialist,
            confidence="low",
            reason=f"沿用当前活跃专员 {cur_specialist}",
            auto_routed=False,
            scores=ranked_tuple,
        )
    return AgentRouteDecision(
        target_agent="Coordinator",
        confidence="low",
        reason="通用科研问答或文献调研，由 Coordinator 统筹处理",
        auto_routed=False,
        scores=ranked_tuple,
    )
