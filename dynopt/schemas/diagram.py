"""学术框架图专员（Illustrator，第 8 关）的 Pydantic 数据契约。

对应 README 第 5.2 节的 2 个核心模型：
    8. DiagramPlan        —— 模板匹配与 1:1 变量/箭头映射设计方案
    9. DiagramAuditReport —— OOXML 静态体检与 PNG 视觉复检闭环报告
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class DiagramPlan(BaseModel):
    """学术框架图拓扑选型与模块/公式映射方案（用于 Illustrator 确认后编码）。"""

    template_id: str = Field(description="选定的 dl_framework 模板 ID，如 parallel_pinn_adaptive_loss")
    candidate_templates: list[str] = Field(description="供用户对比挑选的候选模板 ID 列表")
    rationale: str = Field(description="选择该模板拓扑结构的匹配理由")
    component_mapping: dict[str, str] = Field(
        description="论文真实模块 -> 模板语义区域的映射表"
    )
    variable_arrow_map: dict[str, list[str]] = Field(
        description="严格 1:1 对应的真实状态/控制/损失变量与箭头清单"
    )
    omml_equations: list[str] = Field(
        default_factory=list,
        description="需要嵌入框架图的原生 PowerPoint OMML 公式清单",
    )


class DiagramAuditReport(BaseModel):
    """可编辑 .pptx 框架图的确定性 XML 体检 + 高分 PNG 视觉自检报告。"""

    pptx_path: str = Field(description="生成的矢量可编辑 .pptx 文件路径")
    png_path: Optional[str] = Field(default=None, description="导出的高分预览 PNG 路径")
    pdf_path: Optional[str] = Field(default=None, description="可选导出的矢量 PDF 路径（供 LaTeX 嵌入）")
    xml_audit_passed: bool = Field(description="OOXML 线宽/字体/几何越界/重叠静态体检是否通过")
    line_widths_pt: dict[str, int] = Field(
        description="实测线宽（pt）频次分布，用于核对 4 级线宽白名单"
    )
    fonts: dict[str, int] = Field(
        description="实测字体族频次分布，用于核对 Arial + Cambria Math 规范"
    )
    omml_math_count: int = Field(
        default=0,
        ge=0,
        description="幻灯片中检测到的 PowerPoint 原生可编辑 OMML 公式块（<m:oMath>）数量",
    )
    font_violations: list[str] = Field(
        default_factory=list,
        description="超出 Arial / Cambria Math 学术字体规范的异常字体清单",
    )
    out_of_bounds_shapes: list[str] = Field(
        default_factory=list,
        description="超出画布边界的图形名称清单",
    )
    overlapping_text_pairs: list[str] = Field(
        default_factory=list,
        description="检测到发生明显碰撞重叠的同级文本框名称对",
    )
    visual_issues: list[str] = Field(
        default_factory=list,
        description="视觉复检发现的文字重叠、公式溢出或箭头穿模问题清单",
    )
    iteration_round: int = Field(default=1, ge=1, description="当前精修迭代轮次")
