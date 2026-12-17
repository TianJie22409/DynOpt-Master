import React from "react";

export type AgentIdentityId =
  | "project"
  | "coordinator"
  | "formulator"
  | "solver"
  | "coder"
  | "debugger"
  | "analyst"
  | "illustrator"
  | "paper_writer"
  | "reviewer"
  | "verifier";

export interface AgentIdentity {
  id: AgentIdentityId;
  name: string;
  zhRole: string;
  shortTag: string;
  description: string;
  logo: string;
  accent: string;
  accentSoft: string;
  accentBorder: string;
}

export const PROJECT_IDENTITY: AgentIdentity = {
  id: "project",
  name: "DynOpt-Master",
  zhRole: "科研工作台",
  shortTag: "科研工作台",
  description: "最优控制 · 微分博弈 · PDE · BSDE · MFG · PIOL 端到端闭环",
  logo: "/static/logos/dynopt-master.webp?v=3",
  accent: "#0066CC",
  accentSoft: "rgba(0, 102, 204, 0.10)",
  accentBorder: "rgba(0, 102, 204, 0.28)",
};

export const AGENT_IDENTITIES: Record<Exclude<AgentIdentityId, "project">, AgentIdentity> = {
  coordinator: {
    id: "coordinator",
    name: "Coordinator",
    zhRole: "科研总控主管",
    shortTag: "科研总控",
    description: "统筹全局任务、长期记忆与技能插件，协调专家分工与汇总交付",
    logo: "/static/logos/agent-coordinator.webp?v=3",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  formulator: {
    id: "formulator",
    name: "Formulator",
    zhRole: "理论建模与符号推导",
    shortTag: "理论建模",
    description: "检索公式 RAG 文献，调用 SymPy 推导 Hamiltonian、伴随/HJB/Itô/FPK 方程",
    logo: "/static/logos/agent-formulator.webp?v=2",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  solver: {
    id: "solver",
    name: "Solver",
    zhRole: "科学计算与 SciML 求解",
    shortTag: "科学计算",
    description: "选配 10 套白盒求解模板，在本地 RTX CUDA 沙盒跑数值与神经算子求解",
    logo: "/static/logos/agent-solver.webp?v=2",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  coder: {
    id: "coder",
    name: "Coder",
    zhRole: "科研编程与代码复用",
    shortTag: "科研编程",
    description: "搭建多文件科研工程，检索克隆本地私有代码库基线并改参迁移、冒烟验证与后台长训",
    logo: "/static/logos/agent-coder.webp?v=1",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  debugger: {
    id: "debugger",
    name: "Debugger",
    zhRole: "物理排障专家",
    shortTag: "物理排障",
    description: "接管沙盒报错与校验失败，按 E0–E5 精准排障、范式降级并沉淀排障卡",
    logo: "/static/logos/agent-debugger.webp?v=2",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  analyst: {
    id: "analyst",
    name: "Analyst",
    zhRole: "实验数据分析与报告",
    shortTag: "数据分析",
    description: "解读校验指标、误差曲线与相图，受防幻觉门禁约束产出严谨科研报告",
    logo: "/static/logos/agent-analyst.webp?v=2",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  illustrator: {
    id: "illustrator",
    name: "Illustrator",
    zhRole: "学术绘图与框架图",
    shortTag: "学术绘图",
    description: "绘制顶刊级状态/脉冲控制科研曲线与 100% 可编辑 .pptx 方法框架图",
    logo: "/static/logos/agent-illustrator.webp?v=4",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  paper_writer: {
    id: "paper_writer",
    name: "PaperWriter",
    zhRole: "论文撰写与顶刊排版",
    shortTag: "论文排版",
    description: "按 14 类国际出版商官方模板分节写 LaTeX，本地 TeX Live 编译并四重审计",
    logo: "/static/logos/agent-paper-writer.webp?v=3",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  reviewer: {
    id: "reviewer",
    name: "Reviewer",
    zhRole: "学术审查与同行评议",
    shortTag: "学术审查",
    description: "双模式独立审稿：自稿投稿前五方联查排雷与期刊/会议正式 Referee Report（只出报告）",
    logo: "/static/logos/agent-reviewer.webp?v=2",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
  verifier: {
    id: "verifier",
    name: "DeterministicVerifier",
    zhRole: "六维确定性物理校验器",
    shortTag: "硬核校验",
    description: "纯 Python 铁面物理硬门禁：独立 DOP853 积分、守恒律、PDE 残差与 Nash 间隙校验",
    logo: "/static/logos/agent-verifier.webp?v=2",
    accent: "#0066CC",
    accentSoft: "rgba(0, 102, 204, 0.10)",
    accentBorder: "rgba(0, 102, 204, 0.28)",
  },
};

export const AGENT_SQUAD_LIST: AgentIdentity[] = [
  AGENT_IDENTITIES.coordinator,
  AGENT_IDENTITIES.formulator,
  AGENT_IDENTITIES.solver,
  AGENT_IDENTITIES.coder,
  AGENT_IDENTITIES.verifier,
  AGENT_IDENTITIES.debugger,
  AGENT_IDENTITIES.analyst,
  AGENT_IDENTITIES.illustrator,
  AGENT_IDENTITIES.paper_writer,
  AGENT_IDENTITIES.reviewer,
];

function matchExplicitSpecialist(raw: string): AgentIdentity | null {
  const s = raw.trim().toLowerCase();
  if (!s) return null;
  if (s.includes("formulator")) return AGENT_IDENTITIES.formulator;
  if (s.includes("solver")) return AGENT_IDENTITIES.solver;
  if (s.includes("coder") || s.includes("科研编程") || s.includes("代码专员")) {
    return AGENT_IDENTITIES.coder;
  }
  if (s.includes("debugger")) return AGENT_IDENTITIES.debugger;
  if (s.includes("analyst")) return AGENT_IDENTITIES.analyst;
  if (s.includes("illustrator")) return AGENT_IDENTITIES.illustrator;
  if (s.includes("paperwriter") || s.includes("paper_writer") || s.includes("paper writer")) {
    return AGENT_IDENTITIES.paper_writer;
  }
  if (s.includes("reviewer") || s.includes("referee") || s.includes("审查")) {
    return AGENT_IDENTITIES.reviewer;
  }
  if (s.includes("verifier") || s.includes("guardrail") || s.includes("hardgate")) {
    return AGENT_IDENTITIES.verifier;
  }
  return null;
}

function inferFromToolOrStage(hint: string): AgentIdentity | null {
  const s = hint.trim().toLowerCase();
  if (!s) return null;
  if (
    s.includes("call_formulator") ||
    s.includes("derive_optimal_control") ||
    s.includes("verify_symbolic") ||
    s.includes("stage1_formulation")
  ) {
    return AGENT_IDENTITIES.formulator;
  }
  if (
    s.includes("call_solver") ||
    s.includes("run_in_cuda_sandbox") ||
    s.includes("solver_template") ||
    s.includes("stage3_solve")
  ) {
    return AGENT_IDENTITIES.solver;
  }
  if (
    s.includes("verify_solution_artifacts") ||
    s.includes("stage4_verify") ||
    s.includes("deterministicverifier")
  ) {
    return AGENT_IDENTITIES.verifier;
  }
  if (
    s.includes("transfer_to_coder") ||
    s.includes("list_code_recipes") ||
    s.includes("inspect_code_recipe") ||
    s.includes("read_code_recipe_file") ||
    s.includes("clone_code_recipe_to_workspace") ||
    s.includes("register_local_code_recipe")
  ) {
    return AGENT_IDENTITIES.coder;
  }
  if (
    s.includes("transfer_to_debugger") ||
    s.includes("record_pitfall") ||
    s.includes("stage4_debug")
  ) {
    return AGENT_IDENTITIES.debugger;
  }
  if (s.includes("call_analyst") || s.includes("stage5_report")) {
    return AGENT_IDENTITIES.analyst;
  }
  if (
    s.includes("transfer_to_illustrator") ||
    s.includes("plot_control_trajectories") ||
    s.includes("framework_pptx") ||
    s.includes("framework_template") ||
    s.includes("diagram_script")
  ) {
    return AGENT_IDENTITIES.illustrator;
  }
  if (
    s.includes("transfer_to_reviewer") ||
    s.includes("list_review_rules") ||
    s.includes("load_review_rule") ||
    s.includes("audit_manuscript_review_checks") ||
    s.includes("save_review_report")
  ) {
    return AGENT_IDENTITIES.reviewer;
  }
  if (
    s.includes("transfer_to_paper_writer") ||
    s.includes("init_latex_project") ||
    s.includes("write_tex_section") ||
    s.includes("compile_latex_pdf") ||
    s.includes("audit_manuscript") ||
    s.includes("writing_norm") ||
    s.includes("package_arxiv")
  ) {
    return AGENT_IDENTITIES.paper_writer;
  }
  return null;
}

/**
 * 智能解析当前执行角色（兼顾显式 agent_name、handoff 与 Coordinator 的 as_tool 派单提示），
 * 让界面在任何执行环节都能准确亮出对应子 Agent 的专属黑曜石棱镜 Logo。
 */
export function resolveAgentIdentity(
  agentName?: string | null,
  contentHint?: string | null,
  stageHint?: string | null
): AgentIdentity {
  const explicit = matchExplicitSpecialist(agentName || "");
  if (explicit) return explicit;

  const inferred = inferFromToolOrStage(`${contentHint || ""} ${stageHint || ""}`);
  if (inferred) return inferred;

  const raw = (agentName || "").trim().toLowerCase();
  if (raw === "coordinator" || raw.includes("coordinator") || raw === "router") {
    return AGENT_IDENTITIES.coordinator;
  }
  if (raw === "dynopt-master" || raw === "workflowengine" || raw === "") {
    return PROJECT_IDENTITY;
  }
  return AGENT_IDENTITIES.coordinator;
}

interface ProjectLogoProps {
  size?: number;
  className?: string;
  alt?: string;
}

export const ProjectLogo: React.FC<ProjectLogoProps> = ({
  size = 40,
  className = "",
  alt = "DynOpt-Master",
}) => {
  return (
    <span
      style={{ width: size, height: size }}
      className={`relative inline-flex shrink-0 items-center justify-center bg-transparent ${className}`}
    >
      <img
        src={PROJECT_IDENTITY.logo}
        alt={alt}
        width={size}
        height={size}
        draggable={false}
        className="h-full w-full object-contain select-none dark:brightness-[1.35]"
      />
    </span>
  );
};

interface AgentAvatarProps {
  agentName?: string | null;
  contentHint?: string | null;
  stageHint?: string | null;
  identity?: AgentIdentity;
  size?: number;
  pulsing?: boolean;
  className?: string;
}

export const AgentAvatar: React.FC<AgentAvatarProps> = ({
  agentName,
  contentHint,
  stageHint,
  identity,
  size = 28,
  pulsing = false,
  className = "",
}) => {
  const meta = identity || resolveAgentIdentity(agentName, contentHint, stageHint);

  return (
    <span
      title={`${meta.name} · ${meta.zhRole}`}
      style={{
        width: size,
        height: size,
      }}
      className={`relative inline-flex shrink-0 items-center justify-center bg-transparent ${
        pulsing ? "opacity-100" : "opacity-95"
      } ${className}`}
    >
      <img
        src={meta.logo}
        alt={`${meta.name} (${meta.zhRole})`}
        width={size}
        height={size}
        draggable={false}
        className="h-full w-full object-contain select-none dark:brightness-[1.35]"
      />
    </span>
  );
};

interface AgentBadgePillProps {
  agentName?: string | null;
  contentHint?: string | null;
  stageHint?: string | null;
  identity?: AgentIdentity;
  live?: boolean;
  compact?: boolean;
  className?: string;
}

export const AgentBadgePill: React.FC<AgentBadgePillProps> = ({
  agentName,
  contentHint,
  stageHint,
  identity,
  live = false,
  compact = false,
  className = "",
}) => {
  const meta = identity || resolveAgentIdentity(agentName, contentHint, stageHint);
  return (
    <span
      title={`${meta.name} · ${meta.zhRole}`}
      className={`inline-flex max-w-full items-center gap-1.5 rounded-md border border-[var(--border)] bg-[var(--bg-rail)] py-0.5 pl-1 pr-2 text-[12px] font-medium text-[var(--ink)] ${className}`}
    >
      <AgentAvatar identity={meta} size={compact ? 16 : 18} pulsing={live} />
      <span className="truncate font-medium">{meta.name}</span>
      {!compact && (
        <span className="shrink-0 text-[12px] font-normal text-[var(--ink-muted)]">
          {meta.shortTag}
        </span>
      )}
    </span>
  );
};
