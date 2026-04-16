"""
Code Parser — shared AST walking utilities used by the feature extractor
and future IDE / Language Server integrations.
"""

import ast
import re
from dataclasses import dataclass, field
from typing import List, Set, Tuple


@dataclass
class ParseResult:
    tree: ast.AST
    source: str
    lines: List[str] = field(default_factory=list)
    syntax_ok: bool = True
    syntax_error: str = ""


def parse_python(source: str) -> ParseResult:
    """Parse Python source and return ParseResult."""
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
        return ParseResult(tree=tree, source=source, lines=lines, syntax_ok=True)
    except SyntaxError as e:
        # Return a minimal tree so downstream code doesn't crash
        tree = ast.Module(body=[], type_ignores=[])
        return ParseResult(tree=tree, source=source, lines=lines,
                           syntax_ok=False, syntax_error=str(e))


def iter_nodes(tree: ast.AST, node_type):
    """Yield all nodes of given type(s) from the AST."""
    for node in ast.walk(tree):
        if isinstance(node, node_type):
            yield node


def get_called_names(tree: ast.AST) -> Set[str]:
    """Return the set of all function/method names called in the tree."""
    names: Set[str] = set()
    for node in iter_nodes(tree, ast.Call):
        if isinstance(node.func, ast.Name):
            names.add(node.func.id)
        elif isinstance(node.func, ast.Attribute):
            names.add(node.func.attr)
    return names


def get_imported_modules(tree: ast.AST) -> Set[str]:
    """Return set of top-level module names imported."""
    modules: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                modules.add(node.module.split(".")[0])
    return modules


def get_string_literals(tree: ast.AST) -> List[str]:
    """Return list of all string literals in the tree."""
    strings: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            strings.append(node.value)
    return strings


def get_max_nesting_depth(tree: ast.AST) -> int:
    """Calculate the maximum nesting depth of compound statements."""

    def _depth(node: ast.AST, current: int) -> int:
        compound = (ast.If, ast.For, ast.While, ast.With, ast.Try,
                    ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        max_d = current
        for child in ast.iter_child_nodes(node):
            if isinstance(child, compound):
                max_d = max(max_d, _depth(child, current + 1))
            else:
                max_d = max(max_d, _depth(child, current))
        return max_d

    return _depth(tree, 0)


def find_regex_matches(pattern: str, source: str, flags: int = re.IGNORECASE) -> List[Tuple[str, ...]]:
    """Helper wrapper around re.findall."""
    return re.findall(pattern, source, flags)
