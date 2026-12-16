"""科研论文撰写与排版专员（PaperWriter，第 13 关）的 Pydantic 数据契约。

对应 README 第 5.2 节的 2 个核心模型：
    10. ManuscriptPlan        —— 投稿体裁、页数预算与核验引用清单
    11. ManuscriptAuditReport —— 四重防溢出、页数硬门禁与数据真值审计报告
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ManuscriptPlan(BaseModel):
    """科研论文体裁选择、分节页数预算与已验证素材清单。"""

    venue_type: Literal["elsevier", "ieee_journal", "conference"] = Field(
        description="目标投稿体裁：Elsevier（不限页）/ IEEE 期刊（10 页）/ 会议（8 页）"
    )
    max_pages: Optional[int] = Field(
        default=None,
        description="硬页数上限：elsevier=None, ieee_journal=10, conference=8",
    )
    refs_count_in_page_limit: bool = Field(
        default=True,
        description="参考文献是否计入页数上限（IEEE 期刊通常为 True，会议可按需设为 False）",
    )
    title: str = Field(description="论文标题")
    abstract_draft: str = Field(description="论文摘要草稿")
    section_budgets: dict[str, float] = Field(
        description="各章节目标页数预算，如 {'01_intro': 1.2, '03_method': 2.5}"
    )
    included_figures: list[str] = Field(
        description="纳入正文的实验数据图与框架图文件路径列表"
    )
    verified_cite_keys: list[str] = Field(
        description="仅允许使用经 RAG 或 arXiv 核验的真实 BibTeX 引用键"
    )


class ManuscriptAuditReport(BaseModel):
    """LaTeX 论文编译与四重防溢出/页数/真值审计报告。"""

    tex_dir: str = Field(description="模块化 LaTeX 源码工程目录路径")
    pdf_path: Optional[str] = Field(default=None, description="编译产出的 PDF 文件路径")
    compile_success: bool = Field(description="TeX Live 编译是否成功生成 PDF 且无致命错误")
    total_pages: int = Field(default=0, ge=0, description="PDF 总页数")
    body_pages: int = Field(default=0, ge=0, description="参考文献/附录前的正文页数")
    page_budget_passed: bool = Field(description="是否满足目标体裁的页数硬门禁要求")
    undefined_citations: list[str] = Field(
        default_factory=list, description="编译日志中未定义的引用键（避免正文出现 [?]）"
    )
    undefined_refs: list[str] = Field(
        default_factory=list, description="编译日志中未定义的图表/公式交叉引用"
    )
    overfull_hbox_items: list[str] = Field(
        default_factory=list,
        description="水平超宽告警列表（精确到文件、行号与超宽 pt 数）",
    )
    overfull_vbox_count: int = Field(default=0, ge=0, description="垂直溢出告警次数")
    float_too_large_warnings: list[str] = Field(
        default_factory=list, description="图片或表格浮体过大告警清单"
    )
    bbox_overflow_items: list[str] = Field(
        default_factory=list,
        description="PyMuPDF 逐页几何检测到的公式/图/表越出栏宽或页边距项目",
    )
    style_violations: list[str] = Field(
        default_factory=list,
        description="违反目标期刊/会议体裁规范的问题清单（如 IEEE 表题位置、竖线表）",
    )
    format_tampering_detected: list[str] = Field(
        default_factory=list,
        description="防作弊扫描检出的违规压页操作（如擅改字号、页边距或堆砌负 vspace）",
    )
    unverified_claims: list[str] = Field(
        default_factory=list,
        description="脱离真实校验产物或无真实 BibTeX 支撑的存疑数值与引用",
    )
    revision_hints: list[str] = Field(
        default_factory=list,
        description="驱动 PaperWriter 按节自动修复的精准修改指令",
    )
