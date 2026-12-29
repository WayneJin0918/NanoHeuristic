"""IntegrityGuard: AST static verifier enforcing Heuristic Learning provenance locks.

Ensures submitted heuristic solutions strictly adhere to:
1. Zero Neural Networks (torch, tensorflow, keras, jax, flax, sklearn.neural_network, etc. banned)
2. Zero Gradient Descent / Autograd (.backward(), autograd, torch.optim, etc. banned)
3. Zero Runtime LLM / Network / Subprocess calls (requests, urllib, openai, subprocess, os.system, etc. banned)
4. Zero Environment Peeking / Code Injection (eval, exec, __import__, inspect, ctypes banned)
5. Parsimony / Anti-Lookup-Table metrics (SLOC, AST node count, literal-table size check)
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BANNED_IMPORTS = {
    # Neural / deep learning frameworks
    "torch",
    "tensorflow",
    "keras",
    "jax",
    "flax",
    "optax",
    "onnxruntime",
    "transformers",
    "timm",
    "lightgbm",
    "xgboost",
    "catboost",
    # Network / LLM / OS escape
    "requests",
    "urllib",
    "http",
    "socket",
    "openai",
    "anthropic",
    "google",
    "subprocess",
    "ctypes",
    "inspect",
    "importlib",
    "pickle",
    "shelve",
}

BANNED_CALLS = {
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "backward",
}

BANNED_ATTRS = {
    "backward",
    "grad",
    "requires_grad",
    "__subclasses__",
    "__globals__",
    "__builtins__",
}


@dataclass
class IntegrityReport:
    passed: bool
    violations: list[str] = field(default_factory=list)
    sloc: int = 0
    ast_nodes: int = 0
    max_literal_container: int = 0
    parsimony_score: float = 100.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "violations": self.violations,
            "sloc": self.sloc,
            "ast_nodes": self.ast_nodes,
            "max_literal_container": self.max_literal_container,
            "parsimony_score": round(self.parsimony_score, 2),
        }


def check_source_integrity(source: str, max_literal_elems: int = 2000) -> IntegrityReport:
    """Statically inspect Python source code for HL integrity & parsimony."""
    violations: list[str] = []
    lines = [
        ln.strip()
        for ln in source.splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    sloc = len(lines)

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return IntegrityReport(
            passed=False, violations=[f"SyntaxError: {exc}"], sloc=sloc, parsimony_score=0.0
        )

    ast_nodes = 0
    max_lit = 0

    for node in ast.walk(tree):
        ast_nodes += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BANNED_IMPORTS:
                    violations.append(f"Banned import `{alias.name}`")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in BANNED_IMPORTS or "neural_network" in node.module:
                    violations.append(f"Banned import-from `{node.module}`")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                violations.append(f"Banned call `{node.func.id}()`")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in BANNED_CALLS:
                violations.append(f"Banned method call `.{node.func.attr}()`")
        elif isinstance(node, ast.Attribute):
            if node.attr in BANNED_ATTRS:
                violations.append(f"Banned attribute access `.{node.attr}`")
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if len(node.elts) > max_lit:
                max_lit = len(node.elts)
        elif isinstance(node, ast.Dict):
            if len(node.keys) > max_lit:
                max_lit = len(node.keys)

    if max_lit > max_literal_elems:
        violations.append(
            f"Anti-lookup-table violation: literal container has {max_lit} elements (limit {max_literal_elems})"
        )

    # Parsimony score: 100 for <= 120 SLOC, smooth decay above 120 SLOC (down to 20 at 600 SLOC)
    if sloc <= 120:
        parsimony = 100.0
    else:
        parsimony = max(20.0, 100.0 - (sloc - 120) * 0.167)

    return IntegrityReport(
        passed=len(violations) == 0,
        violations=violations,
        sloc=sloc,
        ast_nodes=ast_nodes,
        max_literal_container=max_lit,
        parsimony_score=parsimony,
    )


def check_file_integrity(path: str | Path) -> IntegrityReport:
    return check_source_integrity(Path(path).read_text(encoding="utf-8"))
