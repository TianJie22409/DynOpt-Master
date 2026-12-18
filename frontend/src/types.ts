export type TabId =
  | "workbench"
  | "files"
  | "terminal"
  | "browser"
  | "models"
  | "skills"
  | "plugins"
  | "runs"
  | "papers"
  | "rag"
  | "system"
  | "settings";

export type SettingsSectionId =
  | "appearance"
  | "preferences"
  | "models"
  | "skills"
  | "plugins"
  | "system";

export interface UserInfo {
  user_id: string;
  username: string;
}

export interface ChatSummary {
  chat_id: string;
  title: string;
  mode: "chat" | "solve";
  workspace_id?: string | null;
  workspace_root?: string | null;
  has_messages?: boolean;
  is_pinned?: boolean;
  pinned_at?: string | null;
  created_at?: string;
  updated_at?: string;
  is_running?: boolean;
}

export interface StoredChatItem {
  item_id: string;
  seq: number;
  role: string;
  event_type: string;
  payload: Record<string, any>;
  created_at?: string;
}

export type TaskStepStatus = "pending" | "in_progress" | "done" | "failed" | "cancelled";

export interface TaskStepItem {
  title: string;
  status: TaskStepStatus;
}

export interface QueuedMessageItem {
  id: string;
  text: string;
  images: PendingImage[];
  files?: PendingFile[];
  createdAt: number;
}

export interface EffortOption {
  value: string;
  label: string;
  short: string;
  desc: string;
}

export interface ContextOption {
  tokens: number;
  label: string;
}

export interface ModelCapabilities {
  profile_id: string;
  family_label: string;
  supports_effort: boolean;
  is_thinking_model?: boolean;
  effort_param: string;
  effort_options: EffortOption[];
  default_effort: string;
  can_disable_thinking: boolean;
  max_context_window: number;
  max_context_label: string;
  default_context_window: number;
  default_context_label: string;
  supported_protocols?: string[];
  recommended_protocol?: "chat_completions" | "responses";
  context_options: ContextOption[];
  doc_note: string;
}

export interface ModelConfigVO {
  config_id: string;
  name: string;
  provider: string;
  protocol: "chat_completions" | "responses";
  base_url: string;
  api_key_masked: string;
  model: string;
  reasoning_effort: string | null;
  context_window: number;
  context_window_label: string;
  capabilities: ModelCapabilities;
  protocol_warning?: string | null;
  is_default: boolean;
  created_at: string;
}

export interface ModelPreset {
  provider: string;
  protocol: "chat_completions" | "responses";
  base_url: string;
  model: string;
  context_window: number;
  context_window_label: string;
  reasoning_effort: string;
  capabilities: ModelCapabilities;
}

export interface KernelDefaultInfo {
  model: string;
  base_url: string;
  api_key_masked: string;
  context_window: number;
  context_window_label: string;
  reasoning_effort: string;
  capabilities: ModelCapabilities;
}

export interface SlashCommandItem {
  name: string;
  short_name?: string;
  usage: string;
  description: string;
  kind: "builtin" | "skill" | "plugin";
  action?: string;
}

export interface PendingImage {
  image_id: string;
  url: string;
  filename: string;
  width: number;
  height: number;
}

export interface PendingFile {
  file_id: string;
  filename: string;
  ext: string;
  size: number;
  format?: string;
  page_count?: number | null;
  slide_count?: number | null;
  sheet_count?: number | null;
  url: string;
  abs_path?: string;
}

export interface BackgroundJobItem {
  job_id: string;
  chat_id: string;
  user_id?: string;
  label: string;
  command: string;
  cwd: string;
  log_path: string;
  expected_outputs?: string[];
  on_complete_instruction?: string;
  auto_resume: boolean;
  auto_resume_depth: number;
  max_auto_resume_depth: number;
  timeout_seconds: number;
  status: "running" | "completed" | "failed" | "cancelled" | "timed_out";
  pid?: number | null;
  exit_code?: number | null;
  started_at: string;
  finished_at?: string | null;
  duration_seconds: number;
  error_message?: string;
  log_tail?: string;
}

export type PermissionMode = "request_review" | "default" | "auto" | "turbo";

export interface WorkspaceRecord {
  workspace_id: string;
  name: string;
  root_path: string;
  is_active: boolean;
  is_pinned?: boolean;
  pinned_at?: string | null;
  created_at?: string;
  permission_mode?: PermissionMode | null;
  effective_permission_mode?: PermissionMode;
  permission_source?: "settings" | "workspace";
  default_permission_mode?: PermissionMode;
}

export interface TreeEntry {
  name: string;
  rel_path: string;
  abs_path?: string;
  is_dir: boolean;
  size: number;
}

export interface HostBrowseDir {
  name: string;
  path: string;
  is_drive: boolean;
}

export interface HostBrowseShortcut {
  label: string;
  path: string;
}

export interface SkillMeta {
  name: string;
  description: string;
  source_root: string;
  skill_md_path: string;
}

export interface ExternalPluginItem {
  plugin_id: string;
  display_name: string;
  kind: "cli" | "http_openai" | "mcp_bridge";
  description: string;
  enabled: boolean;
  executable?: string;
  args_template?: string[];
  base_url?: string;
  model?: string;
  api_key_env?: string;
  available: boolean;
  status_note: string;
}

export interface ApprovalEventData {
  approval_id: string;
  chat_id?: string;
  tool_name: string;
  risk_level: string;
  reason: string;
  arguments_preview?: any;
  arguments?: any;
}

export interface FileLinkRequest {
  target: string;
  label?: string;
  page?: number;
  lineStart?: number;
  lineEnd?: number;
}

export interface SidebarPreviewDoc {
  path: string;
  name: string;
  display_path: string;
  ext: string;
  size: number;
  viewer_kind: "markdown" | "pdf" | "image" | "code" | "csv" | "office" | "binary";
  in_workspace: boolean;
  workspace_rel_path: string | null;
  raw_url: string;
  download_url: string;
  page?: number | null;
  page_count?: number | null;
  line_start?: number | null;
  line_end?: number | null;
  line_count?: number;
  language?: string;
  content?: string;
  truncated?: boolean;
  headers?: string[];
  rows?: string[][];
  total_rows?: number;
  office_format?: "docx" | "xlsx";
  paragraphs?: string[];
  tables?: string[][][];
  sheets?: Array<{ sheet: string; row_count_returned: number; rows: string[][] }>;
  sibling_preview_url?: string | null;
  sibling_kind?: "image" | "pdf" | null;
  note?: string;
}

export interface UserOptionChoice {
  index: number;
  label: string;
  description?: string;
  recommended: boolean;
}

export interface UserQuestionSpec {
  id: string;
  question: string;
  multi_select: boolean;
  allow_custom: boolean;
  options: UserOptionChoice[];
}

export interface UserOptionAnswer {
  question_id: string;
  question: string;
  selected: string[];
  custom_text?: string;
}

export type ExecutionMode = "standard" | "plan" | "goal";

export type TargetAgentOption =
  | "auto"
  | "Formulator"
  | "Solver"
  | "Coder"
  | "Debugger"
  | "Analyst"
  | "Illustrator"
  | "PaperWriter"
  | "Reviewer";

export interface McpServerStatusItem {
  name: string;
  transport?: string;
  enabled?: boolean;
  connected?: boolean;
  description?: string;
  error?: string | null;
}

export interface UserOptionsCardData {
  question_id: string;
  title: string;
  questions: UserQuestionSpec[];
  status: "pending" | "answered" | "cancelled";
  answers?: UserOptionAnswer[];
  summary?: string;
}
