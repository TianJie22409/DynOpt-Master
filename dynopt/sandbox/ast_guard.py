"""科学计算沙盒第一道防线：AST 静态白名单与高危代码安检器。

大白话解释：
    在真正启动 Python 子进程运行大模型生成的代码前，先把代码解析成抽象语法树（AST）过一遍“X 光安检”：
    1. 只放行白名单里的科学计算与安全标准库（如 numpy/scipy/torch/gymnasium/matplotlib/sympy/pathlib/json），
       静态直接拒杀 `subprocess`、`os`、`shutil`、`socket`、`requests`、`ctypes` 等高危模块；
    2. 禁止 `eval`、`exec`、`compile`、`__import__`、`breakpoint`、`input` 等动态代码执行内置函数；
    3. 禁止 `__subclasses__`、`__globals__`、`__builtins__` 等经典 Python 沙盒逃逸反射属性；
    4. 静态扫描显式传入 `open()` / `Path()` 的越权路径字面量（如 `..`、`.env`、绝对盘符路径），
       并由 `runner.py` 内的运行时 Path Jail 提供第二道动态防线。
"""

from __future__ import annotations

import ast
import re
from pydantic import BaseModel, Field

# 允许沙盒内科学计算代码导入的顶级模块白名单
ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        # 核心科学计算 / 深度学习 / 强化学习 / 绘图库
        "numpy",
        "scipy",
        "torch",
        "sympy",
        "gymnasium",
        "matplotlib",
        "mpl_toolkits",
        "casadi",
        "PIL",
        # 安全无害的数学、数据结构、序列化与受控路径标准库
        "math",
        "cmath",
        "random",
        "statistics",
        "numbers",
        "decimal",
        "fractions",
        "json",
        "csv",
        "time",
        "pathlib",
        "dataclasses",
        "typing",
        "collections",
        "itertools",
        "functools",
        "copy",
        "enum",
        "warnings",
        "re",
        "io",
        "textwrap",
        "argparse",
        "__future__",
    }
)

# 静态禁止调用的危险内置函数
BANNED_CALL_NAMES: frozenset[str] = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "breakpoint",
        "input",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
    }
)

# 静态禁止访问的反射逃逸或系统命令属性
BANNED_ATTR_NAMES: frozenset[str] = frozenset(
    {
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__globals__",
        "__builtins__",
        "__code__",
        "__closure__",
        "__loader__",
        "__spec__",
        "__import__",
        "system",
        "popen",
        "spawn",
        "execv",
        "execl",
        "rmtree",
        "fork",
    }
)

# 静态敏感路径字面量特征（防止直接硬编码绝对路径、上级穿越或 .env 密钥）
_WINDOWS_ABS_PATH_RE = re.compile(r"^[A-Za-z]:[\\/]")
_SUSPICIOUS_PATH_RE = re.compile(
    r"(?:^|[\\/])\.\.(?:$|[\\/])|(?:^|[\\/])\.env(?:\.|$)|^/(?:etc|proc|root|home|var|usr)/|^~[\\/]",
    re.IGNORECASE,
)


class AstAuditResult(BaseModel):
    """AST 静态安检结果。"""

    safe: bool = Field(description="True 表示通过静态安全白名单检查")
    violations: list[str] = Field(default_factory=list, description="检出的安全违规条目清单")
    imported_modules: list[str] = Field(default_factory=list, description="代码实际导入的顶级模块列表")


def _extract_root_module(module_name: str) -> str:
    return module_name.split(".")[0].strip()


def _is_suspicious_path_literal(text: str) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    if _WINDOWS_ABS_PATH_RE.match(cleaned):
        return True
    if _SUSPICIOUS_PATH_RE.search(cleaned):
        return True
    return False


def audit_python_code(code: str) -> AstAuditResult:
    """对即将进入沙盒执行的 Python 源码执行确定性 AST 静态安全审查。"""
    if not code or not code.strip():
        return AstAuditResult(safe=False, violations=["代码内容为空，拒绝执行。"])

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return AstAuditResult(
            safe=False,
            violations=[f"语法错误 (SyntaxError) 第 {exc.lineno} 行: {exc.msg}"],
        )

    violations: list[str] = []
    imported: set[str] = set()

    for node in ast.walk(tree):
        # 1. 检查 import xxx
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = _extract_root_module(alias.name)
                imported.add(root)
                if root not in ALLOWED_IMPORT_ROOTS:
                    violations.append(
                        f"第 {node.lineno} 行禁止导入非白名单模块 `{alias.name}`（顶级模块 `{root}` 不在安全科学计算白名单中）。"
                    )

        # 2. 检查 from xxx import yyy
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                violations.append(f"第 {node.lineno} 行禁止使用相对导入逃逸沙盒。")
                continue
            if node.module:
                root = _extract_root_module(node.module)
                imported.add(root)
                if root not in ALLOWED_IMPORT_ROOTS:
                    violations.append(
                        f"第 {node.lineno} 行禁止从非白名单模块 `{node.module}` 导入对象。"
                    )

        # 3. 检查高危内置函数调用 & 显式路径越权字面量
        elif isinstance(node, ast.Call):
            func_name: str | None = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name in BANNED_CALL_NAMES:
                    violations.append(
                        f"第 {node.lineno} 行禁止调用高危内置函数 `{func_name}()`。"
                    )
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr

            # 检查传入 open() / Path() 的字符串常量是否存在明显路径越狱或读取 .env
            if func_name in ("open", "Path", "PurePath", "WindowsPath", "PosixPath"):
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if _is_suspicious_path_literal(arg.value):
                            violations.append(
                                f"第 {node.lineno} 行 `{func_name}()` 检测到越权路径或敏感文件访问: `{arg.value}`。"
                            )

        # 4. 检查反射逃逸与系统命令属性访问
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTR_NAMES:
                violations.append(
                    f"第 {node.lineno} 行禁止访问高危属性 `.{node.attr}`。"
                )

        # 5. 防止直接引用 __builtins__ 名称绕过
        elif isinstance(node, ast.Name):
            if node.id in {"__builtins__", "__import__"}:
                violations.append(f"第 {node.lineno} 行禁止直接访问 `{node.id}`。")

    # 去重并保持检出顺序
    unique_violations = list(dict.fromkeys(violations))
    return AstAuditResult(
        safe=len(unique_violations) == 0,
        violations=unique_violations,
        imported_modules=sorted(imported),
    )
