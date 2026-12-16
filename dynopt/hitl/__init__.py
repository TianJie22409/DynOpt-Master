"""DynOpt-Master 分级人工审批与 4 档项目本地权限（HITL）包。"""

from dynopt.hitl.policy import (
    PERMISSION_MODE_CATALOG,
    VALID_PERMISSION_MODES,
    ApprovalRequest,
    HitlPolicy,
    PermissionMode,
    evaluate_hitl_approval,
    get_active_permission_mode,
    is_readonly_workspace_command,
    is_risky_command_for_auto_mode,
    make_sdk_needs_approval_hook,
    normalize_permission_mode,
    reset_active_permission_mode,
    set_active_permission_mode,
)

__all__ = [
    "ApprovalRequest",
    "HitlPolicy",
    "PERMISSION_MODE_CATALOG",
    "PermissionMode",
    "VALID_PERMISSION_MODES",
    "evaluate_hitl_approval",
    "get_active_permission_mode",
    "is_readonly_workspace_command",
    "is_risky_command_for_auto_mode",
    "make_sdk_needs_approval_hook",
    "normalize_permission_mode",
    "reset_active_permission_mode",
    "set_active_permission_mode",
]
