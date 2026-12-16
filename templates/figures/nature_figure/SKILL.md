---
name: nature-figure
version: 2.8.0-dynopt
description: >-
  DynOpt-Master 内置 Nature-Figure 科研数据可视化技能包（正文路由 + 按需 references + 确定性 scripts 审计）。
  Illustrator 与 Analyst 绘制一切数据可视化图件时默认执行本规范，按 L1->L2->L3->L4 渐进按需加载，严禁浪费 Token。
---

# Nature Figure 科研数据可视化核心规范（L2 正文）

科研配图是服务于科学论点的视觉论证，不是孤立的美化图表。在写任何绘图代码前，先确立五点契约并遵循本规范的默认 Nature 出版风格；细则按需调用 `load_nature_figure_guide(section=...)` 读取 `references/`，完稿必跑 `audit_nature_figure(...)` 执行 `scripts/` 确定性体检。

## 一、默认绘图后端与输出铁律

1. **默认后端**：DynOpt-Master 统一默认采用 **Python（Matplotlib / Seaborn）** 绘制与导出（无需反问 Python 还是 R；仅当用户明确要求 R 语言时再加载 `references/r-workflow.md` 并严格独选用 R）。
2. **数据完整铁律**：必须使用全部用户提供的真实观测点与变量；禁止为图省事偷偷删点、挑列或伪造未给出的实验数据；对超大散点云优先使用 `rasterized=True`、hexbin 或密度表示。
3. **非协商性字体与矢量导出铁律（每份自定义绘图脚本顶部必写）**：
   ```python
   import matplotlib as mpl
   import matplotlib.pyplot as plt
   from figure_safety import interp_monotone, label_y_above
   from audit_panel_alignment import require_matplotlib_panel_alignment

   mpl.rcParams.update({
       "font.family": "sans-serif",
       "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "Microsoft YaHei", "sans-serif"],
       "svg.fonttype": "none",     # 保留 SVG 可编辑 <text> 节点，禁止转路径
       "pdf.fonttype": 42,         # 保留 PDF TrueType 可编辑文本
       "ps.fonttype": 42,
       "font.size": 7.5,           # 物理成图字号 6.5–8 pt，任何渲染字形底线 >= 5.0 pt
       "axes.spines.right": False,
       "axes.spines.top": False,
       "axes.linewidth": 0.8,
       "xtick.direction": "out",
       "ytick.direction": "out",
       "legend.frameon": False,
   })
   ```
4. **物理尺寸与同步三格式导出**：
   - 单栏宽度 `89 mm`（`3.50 in`），双栏宽度 `183 mm`（`7.20 in`），一栏半 `120–136 mm`；
   - 默认同步导出 **`.svg`（可编辑矢量主文件）+ `.pdf`（投稿矢量文件）+ `.png`（300–600 DPI 视觉预览）**，白底优先（仅显微镜/体渲染用黑底）。

## 二、五点绘图契约与 Nature 视觉审美立场

1. **五点契约（先定逻辑再写代码）**：
   - 核心结论：一句话写明整张图要证明的科学结论；
   - 证据链与子图分工：每个子图承担独立推断角色（发现 / 机制 / 对比 / 消融 / 鲁棒性），删并只换指标重复论证的冗余子图；
   - 版式原型：归类为 `quantitative grid`、`schematic-led composite`、`image plate + quant` 或 `asymmetric mixed-modality`；优先「主图 Hero Panel + 辅证子图」，避免把画布机械塞满等大格子；
   - 配色克制与层级：每图限用一套克制色系（1 套中性色 + 1 套主信号色 + 1 套强调色），确保 Hero 曲线视觉显著性强于基线；统一方法家族跨子图配色一致，绝不把连续渐变色表乱用到无关分类上；
   - 统计与标注内置：样本量 $n$、误差带定义（SD / SEM / 95% CI）、单位、切换时刻与跳变断点属于图本身，优先使用直标（direct label）减少视线来回扫视；保持模型名规范大小写（如 `PPO`、`DeepONet`、`HJB-PINN`，禁止盲用 `.title()`）。
2. **默认 Nature-Figure 双套核心调色板（详见 `references/api.md`）**：
   - **语义对比色板（`PALETTE`）**：主蓝 `#0F4D92`、次蓝 `#3775BA`、强红 `#B64342`、青绿 `#42949E`、柔绿 `#8BCF8B`、紫罗兰 `#9A4D8E`、深灰 `#4D4D4D`、中灰 `#767676`、浅灰 `#CFCECE`；
   - **密集多算法对比色板（`PALETTE_NMI_PASTEL`）**：基线冷蓝灰系 `#484878` / `#7884B4` / `#B4C0E4`，本文方法柔紫粉系 `#E4E4F0` / `#E4CCD8` / `#F0C0CC`，增益绿 `#2E9E44` / 下降红 `#E53935`。
3. **子图标签规范**：Nature 风格使用小写粗体无括号标签 `a`、`b`、`c`（`8–9 pt bold`，置于各子图左上角对齐锚点，避免被坐标轴标题遮挡）。

## 三、双轨出图路由

- **快轨（控制理论专用图）**：状态轨迹（含脉冲空心/实心跳变断点与局部放大）、脉冲控制序列、连续/MPC/Bang-Bang 控制轨迹与综合多面板图 -> 直接调用 `plot_control_trajectories`（现已默认采用 `journal_style="nature"` 并自动输出 `.svg` + `.pdf` + 300 DPI `.png` 与确定性体检摘要）。
- **定制轨（任意复杂数据可视化 / 多面板对比 / 消融热图 / 雷达 / 森林图 / 3D 轨道）**：使用 `run_python_analysis` 编写独立 Matplotlib 脚本（沙盒已自动将本技能 `scripts/` 加入 `PYTHONPATH`，可直接 `from figure_safety import ...` 与 `from audit_panel_alignment import require_matplotlib_panel_alignment`），务必传语义化 `save_script_name` 使源码自动落盘至 `code/`、图件自动镜像至 `figures/`。

## 四、强制四道确定性 QA 门禁（L4，出图后必跑）

任何多面板图或自定义脚本生成的图，交付前必须完成以下确定性门禁（单面板图自动跳过对齐检查）：

1. **多面板对齐门禁（渲染期）**：多面板自定义脚本在最终 `savefig` 前调用 `require_matplotlib_panel_alignment(fig, json_out=..., tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)`，同排/同列可比子图边沿、宽、高与间距误差不得超过 `1.5 pt`。
2. **统一一键体检工具**：导出 `.pdf` 后调用 `audit_nature_figure(pdf_path=..., source_py_path=...)`，一次执行三项内置脚本检查：
   - `scripts/validate_figure.py`：静态源码预检（语法、`svg.fonttype='none'`、`pdf.fonttype=42`、字体、脊线等）；
   - `scripts/audit_pdf_text.py`：扫描导出 PDF 全部 `Tf` 文本操作符，确保最低渲染字号 `>= 5.0 pt`（防上下标过小）；
   - `scripts/audit_figure_collisions.py`：PyMuPDF 几何碰撞检测，拦截文本重叠、曲线穿字与画布裁切（`FAIL` 必须修复后重导再检）。

## 五、按需参考目录（L3，用时再调用 `load_nature_figure_guide(section=...)`）

| 触发需求 | 传入 `section` 名称 | 对应文件 |
| :--- | :--- | :--- |
| 完整 Python 色板、通用绘图函数与安全辅助 API | `api` | `references/api.md` |
| 复杂多面板证据链规划、Hero Panel 与主图/附图拆分 | `multipanel` | `references/multipanel-evidence-architecture.md` |
| 五点图契约与审稿风险排雷方法 | `figure-contract` | `references/figure-contract.md` |
| 色彩理论、字体、物理尺寸与导出策略原理 | `design-theory` | `references/design-theory.md` |
| Hero 面板、独立图例轴、深色成像板、非对称布局 | `common-patterns` | `references/common-patterns.md` |
| 雷达图、3D 球面/轨道、误差带、散点、消融折线与流形图 | `chart-types` | `references/chart-types.md` |
| 交付前完整 QA 契约、对齐豁免与视觉自查清单 | `qa-contract` | `references/qa-contract.md` |
| 真实 Nature 2026 版式原型参考 | `nature-2026` | `references/nature-2026-observations.md` |
| 旗舰 Nature 期刊初审与终稿上传硬性规格 | `nature-article` | `references/nature-article-requirements.md` |
| 图注（Figure Legend）英文学术写法与统计标注规范 | `legend` | `references/figure-legend-conventions.md` |
| 现成 CSV 模板目录（火山/ROC/点图/边际密度/配对图） | `template-catalog` | `references/template-catalog.md` |
| 复用/改编已有脚本或示例模板的安全步骤 | `asset-adaptation` | `references/asset-adaptation.md` |
| 柱状图/趋势线/热图完整端到端示例 | `tutorials` | `references/tutorials.md` |
| R 语言 ggplot2/patchwork 专属流程（仅用户要求 R 时） | `r-workflow` | `references/r-workflow.md` |
