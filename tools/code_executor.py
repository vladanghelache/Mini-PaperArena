from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Tuple

from smolagents import Tool

import config

BLOCKED_MODULES = {
    "os",
    "sys",
    "io",
    "codecs",
    "tempfile",
    "subprocess",
    "shutil",
    "pathlib",
    "socket",
    "ctypes",
    "importlib",
    "urllib",
    "http",
    "requests",
    "httpx",
    "builtins",
    "pty",
    "fcntl",
    "resource",
    "signal",
    "glob",
    "webbrowser",
    "ftplib",
    "smtplib",
    "telnetlib",
}

BLOCKED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "breakpoint",
}

BLOCKED_ATTRIBUTES = {
    "system",
    "popen",
    "rmtree",
    "unlink",
    "rmdir",
    "removedirs",
    "open",
    "environ",
    "__subclasses__",
    "__bases__",
    "__mro__",
    "__builtins__",
    "__globals__",
    "__code__",
    "__import__",
}

FORBIDDEN_PATTERNS: List[Tuple[str, str]] = [
    (r"\bos\s*\.\s*system\b", "os.system"),
    (r"\bshutil\s*\.\s*rmtree\b", "shutil.rmtree"),
    (r"\bsubprocess\b", "subprocess"),
    (r"\bos\s*\.\s*popen\b", "os.popen"),
    (r"\b__import__\b", "__import__"),
    (r"\bimportlib\b", "importlib"),
]


def _check_code_safety(python_code: str) -> Optional[str]:
    for pattern, label in FORBIDDEN_PATTERNS:
        if re.search(pattern, python_code):
            return f"Blocked dangerous operation '{label}' in python_code."

    try:
        tree = ast.parse(python_code)
    except SyntaxError:
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod in BLOCKED_MODULES:
                    return f"Blocked unsafe import '{alias.name}' in python_code."

        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".", 1)[0]
            if root_mod in BLOCKED_MODULES:
                return f"Blocked unsafe import from '{node.module}' in python_code."

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
                return f"Blocked unsafe builtin call '{node.func.id}()' in python_code."
            if isinstance(node.func, ast.Attribute) and node.func.attr in BLOCKED_ATTRIBUTES:
                return f"Blocked unsafe method call '.{node.func.attr}()' in python_code."

        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_ATTRIBUTES:
                return f"Blocked unsafe attribute access '.{node.attr}' in python_code."

    return None


def _build_clean_env() -> Dict[str, str]:
    tmp = tempfile.gettempdir()
    clean: Dict[str, str] = {
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TEMP": tmp,
        "TMP": tmp,
    }
    for safe_var in ("PATH", "SYSTEMROOT", "WINDIR", "COMSPEC"):
        val = os.environ.get(safe_var)
        if val:
            clean[safe_var] = val
    return clean


def _truncate_output(text: str, max_chars: int = config.CODE_EXEC_MAX_OUTPUT_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    suffix = f"\n... [output truncated to {max_chars} characters]"
    return text[: max_chars - len(suffix)] + suffix


class CodeExecutorTool(Tool):

    name = "code_executor"
    description = (
        "Run a Python code snippet in an isolated subprocess (5-second timeout) to perform "
        "numerical calculations, formula evaluations, percentage growth, or statistics. "
        "Use print() to return computed outputs."
    )
    inputs = {
        "python_code": {
            "type": "string",
            "description": "Python code string to execute. Must print desired results to stdout.",
        }
    }
    output_type = "string"

    def __init__(self, timeout_sec: int = config.CODE_EXEC_TIMEOUT_SEC):
        super().__init__()
        self.timeout_sec = timeout_sec

    def forward(self, python_code: str) -> str:
        try:
            if not python_code or not str(python_code).strip():
                return "ERROR [code_executor]: Parameter 'python_code' cannot be empty."

            code_str = str(python_code)
            violation = _check_code_safety(code_str)
            if violation:
                return f"ERROR [code_executor]: {violation}"

            completed = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", "-c", code_str],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_sec,
                cwd=tempfile.gettempdir(),
                env=_build_clean_env(),
            )

            stdout = _truncate_output((completed.stdout or "").strip())
            stderr = _truncate_output((completed.stderr or "").strip())

            if completed.returncode != 0:
                detail = stderr or stdout or f"Process exited with code {completed.returncode}"
                return f"ERROR [code_executor]: {detail}"

            if stdout and stderr:
                return _truncate_output(f"{stdout}\n[stderr]: {stderr}")
            if stdout:
                return stdout
            if stderr:
                return f"[stderr]: {stderr}"
            return "Execution succeeded with no output (remember to use print())."
        except subprocess.TimeoutExpired:
            return f"ERROR [code_executor]: Execution timed out after {self.timeout_sec} seconds."
        except Exception as exc:
            return f"ERROR [code_executor]: {exc}"
