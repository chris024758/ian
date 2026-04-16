"""
Feature Extractor — Session 1 core
Extracts 41+ security-relevant features from Python source code.
Analogous to network traffic feature extraction in classical IDS research.
"""

import ast
import re
from typing import Any, Dict, List

from .code_parser import (
    get_called_names,
    get_imported_modules,
    get_max_nesting_depth,
    get_string_literals,
    iter_nodes,
    parse_python,
)

# ─── Keyword / pattern libraries ─────────────────────────────────────────────

_CRYPTO_MODULES = {"cryptography", "Crypto", "hashlib", "hmac", "ssl", "jwt",
                   "bcrypt", "argon2", "nacl", "OpenSSL", "rsa"}
_NETWORK_MODULES = {"socket", "requests", "httpx", "aiohttp", "urllib",
                    "http", "ftplib", "smtplib", "paramiko", "websocket"}
_FILE_MODULES = {"os", "pathlib", "shutil", "glob", "io", "tempfile", "zipfile"}
_DB_MODULES = {"sqlite3", "psycopg2", "pymysql", "sqlalchemy", "pymongo",
               "redis", "motor", "aiosqlite", "cx_Oracle"}
_SUBPROCESS_MODULES = {"subprocess", "os", "shlex", "popen"}

_UNSAFE_CALLS = {"eval", "exec", "compile", "__import__", "execfile",
                 "input"}        # input() is unsafe when used erroneously
_DEPRECATED_CALLS = {"apply", "has_key", "execfile", "print",  # Py2 remnants
                     "cmp", "reduce", "raw_input", "xrange"}
_PICKLE_CALLS = {"pickle", "cPickle", "marshal", "shelve"}
_SENSITIVE_CALLS = {"open", "chmod", "chown", "setuid", "setgid",
                    "system", "popen", "execv", "fork",
                    "read", "write", "delete", "remove",
                    "grant", "revoke", "escalate"}
_AUTH_PATTERNS = {"login", "authenticate", "authorize", "verify_password",
                  "check_password", "validate_token", "decode_token"}

_DB_QUERY_RE = re.compile(
    r"(SELECT|INSERT|UPDATE|DELETE|DROP|CREATE|ALTER|EXEC)\b",
    re.IGNORECASE,
)
_SHELL_RE = re.compile(
    r'(os\.system|subprocess\.(run|call|Popen|check_output)|'
    r'commands\.getoutput|popen)\s*\(',
    re.IGNORECASE,
)
_SECRET_RE = re.compile(
    r'(?:password|passwd|secret|api_key|apikey|token|auth_token|'
    r'access_key|private_key|credential|passphrase)\s*=\s*["\'](.+)["\']',
    re.IGNORECASE,
)
_REGEX_USE_RE = re.compile(r'\bre\.(match|search|findall|sub|compile)\s*\(')
_LOGGING_RE = re.compile(r'\b(logging|logger)\.(debug|info|warning|error|critical)\s*\(')
_VALIDATION_RE = re.compile(
    r'\b(validate|sanitize|escape|is_valid|check_input|clean|'
    r'bleach\.clean|markupsafe\.escape)\s*\(', re.IGNORECASE
)
_ENCODING_RE = re.compile(
    r'\b(html\.escape|markupsafe\.escape|bleach\.clean|'
    r'urllib\.parse\.quote|base64\.b64encode)\s*\(', re.IGNORECASE
)

FRAMEWORK_SIGNATURES = {
    "django": {"django"},
    "flask": {"flask"},
    "fastapi": {"fastapi"},
    "sqlalchemy": {"sqlalchemy"},
    "numpy": {"numpy"},
    "pandas": {"pandas"},
    "tensorflow": {"tensorflow", "keras"},
    "pytorch": {"torch"},
    "standard": set(),
}


class CodeFeatureExtractor:
    """
    Extracts 41+ security-relevant code features.

    Feature categories mirror the NSL-KDD / UNSW-NB15 feature taxonomy:
      - Complexity     ≈ duration / packet features
      - Pattern type   ≈ protocol_type
      - Service flags  ≈ service
      - Flag features  ≈ TCP flags
      - Data flow      ≈ src_bytes / dst_bytes
      - Anomaly        ≈ land / wrong_fragment
      - Sensitive ops  ≈ hot / num_failed_logins
      - Connection     ≈ count / srv_count
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract_features(self, code: str, language: str = "python") -> Dict[str, Any]:
        """
        Extract all features from *code*.  Returns a flat dict ready for
        DataFrame construction.
        """
        result = parse_python(code)
        tree = result.tree
        source = result.source
        lines = result.lines

        f: Dict[str, Any] = {}

        # ── 1. Complexity features ────────────────────────────────────
        f["cyclomatic_complexity"] = self._cyclomatic_complexity(tree)
        f["cognitive_complexity"] = self._cognitive_complexity(tree)
        f["nesting_depth"] = get_max_nesting_depth(tree)
        f["lines_of_code"] = len([l for l in lines if l.strip()])
        f["comment_ratio"] = self._comment_ratio(lines)

        # ── 2. Pattern / framework ────────────────────────────────────
        imports = get_imported_modules(tree)
        f["framework_type"] = self._detect_framework(imports)
        f["external_dependencies"] = len(imports)

        # ── 3. Service flags ──────────────────────────────────────────
        f["uses_crypto"] = int(bool(imports & _CRYPTO_MODULES))
        f["uses_network"] = int(bool(imports & _NETWORK_MODULES))
        f["uses_file_io"] = int(bool(imports & _FILE_MODULES))
        f["uses_database"] = int(bool(imports & _DB_MODULES))
        f["uses_subprocess"] = int(bool(imports & _SUBPROCESS_MODULES))
        f["uses_logging"] = int(bool(_LOGGING_RE.search(source)))
        f["uses_regex"] = int(bool(_REGEX_USE_RE.search(source)))
        f["uses_threading"] = int("threading" in imports or "asyncio" in imports)
        f["uses_random"] = int("random" in imports or "secrets" in imports)

        # ── 4. Flag / unsafe operations ───────────────────────────────
        called = get_called_names(tree)
        f["has_unsafe_ops"] = int(bool(called & _UNSAFE_CALLS))
        f["has_deprecated"] = int(bool(called & _DEPRECATED_CALLS))
        f["has_eval"] = int(any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and
            n.func.id in {"eval", "exec"}
            for n in ast.walk(tree)
        ))
        f["has_pickle"] = int(bool(imports & _PICKLE_CALLS))

        # ── 5. Data-flow features ─────────────────────────────────────
        f["input_parameters"] = self._count_params(tree)
        f["output_returns"] = self._count_returns(tree)
        f["global_variables"] = self._count_globals(tree)
        f["string_literals_count"] = len(get_string_literals(tree))
        f["numeric_literals_count"] = self._count_numeric_literals(tree)

        # ── 6. Anomaly features ───────────────────────────────────────
        f["self_recursion"] = int(self._has_self_recursion(tree))
        f["circular_imports"] = 0  # static analysis limitation
        f["lambda_count"] = sum(1 for _ in iter_nodes(tree, ast.Lambda))
        f["yield_count"] = sum(1 for _ in iter_nodes(tree, (ast.Yield, ast.YieldFrom)))
        f["async_count"] = sum(1 for _ in iter_nodes(tree, (ast.AsyncFunctionDef, ast.Await)))

        # ── 7. Sensitive operation features ──────────────────────────
        f["hardcoded_secrets"] = len(_SECRET_RE.findall(source))
        f["num_sensitive_calls"] = len(called & _SENSITIVE_CALLS)
        f["num_auth_operations"] = len(called & _AUTH_PATTERNS)
        f["sql_query_count"] = len(_DB_QUERY_RE.findall(source))
        f["shell_command_count"] = len(_SHELL_RE.findall(source))

        # ── 8. Connection / call-graph features ───────────────────────
        f["function_calls"] = sum(1 for _ in iter_nodes(tree, ast.Call))
        f["api_calls"] = self._count_attribute_calls(tree)
        f["class_count"] = sum(1 for _ in iter_nodes(tree, ast.ClassDef))
        f["method_count"] = sum(
            1 for n in iter_nodes(tree, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        f["decorator_count"] = self._count_decorators(tree)
        f["comprehension_count"] = sum(
            1 for _ in iter_nodes(tree, (ast.ListComp, ast.DictComp, ast.SetComp, ast.GeneratorExp))
        )
        f["magic_method_count"] = self._count_magic_methods(tree)

        # ── 9. Control-flow features ──────────────────────────────────
        f["branch_count"] = sum(1 for _ in iter_nodes(tree, (ast.If, ast.IfExp)))
        f["loop_count"] = sum(1 for _ in iter_nodes(tree, (ast.For, ast.While, ast.AsyncFor)))
        f["exception_count"] = sum(1 for _ in iter_nodes(tree, ast.ExceptHandler))
        f["assertion_count"] = sum(1 for _ in iter_nodes(tree, ast.Assert))

        # ── 10. Security hygiene features ─────────────────────────────
        f["exception_handling"] = int(f["exception_count"] > 0)
        f["has_try_except_pass"] = int(self._has_try_except_pass(tree))
        f["has_bare_except"] = int(self._has_bare_except(tree))
        f["input_validation"] = int(bool(_VALIDATION_RE.search(source)))
        f["output_encoding"] = int(bool(_ENCODING_RE.search(source)))

        return f

    def get_feature_names(self) -> List[str]:
        """Return ordered list of feature names produced by extract_features."""
        dummy = self.extract_features("x = 1")
        return list(dummy.keys())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _cyclomatic_complexity(self, tree: ast.AST) -> int:
        complexity = 1
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor,
                                  ast.ExceptHandler, ast.With, ast.AsyncWith)):
                complexity += 1
            elif isinstance(node, ast.BoolOp):
                complexity += len(node.values) - 1
            elif isinstance(node, (ast.Assert, ast.comprehension)):
                complexity += 1
        return complexity

    def _cognitive_complexity(self, tree: ast.AST) -> int:
        """Simplified cognitive complexity approximation."""
        score = 0
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.For, ast.While)):
                score += 1
            elif isinstance(node, ast.BoolOp):
                score += 1
            elif isinstance(node, ast.Lambda):
                score += 1
        return score

    def _comment_ratio(self, lines: List[str]) -> float:
        total = len(lines) or 1
        comments = sum(1 for l in lines if l.strip().startswith("#"))
        return round(comments / total, 3)

    def _detect_framework(self, imports: set) -> str:
        for fw, sigs in FRAMEWORK_SIGNATURES.items():
            if sigs and sigs & imports:
                return fw
        return "standard"

    def _count_params(self, tree: ast.AST) -> int:
        total = 0
        for node in iter_nodes(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
            total += len(node.args.args) + len(node.args.posonlyargs)
        return total

    def _count_returns(self, tree: ast.AST) -> int:
        return sum(1 for _ in iter_nodes(tree, ast.Return))

    def _count_globals(self, tree: ast.AST) -> int:
        return sum(1 for _ in iter_nodes(tree, ast.Global))

    def _count_numeric_literals(self, tree: ast.AST) -> int:
        return sum(
            1 for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, (int, float, complex))
        )

    def _count_attribute_calls(self, tree: ast.AST) -> int:
        return sum(
            1 for n in iter_nodes(tree, ast.Call)
            if isinstance(n.func, ast.Attribute)
        )

    def _count_decorators(self, tree: ast.AST) -> int:
        total = 0
        for node in iter_nodes(tree, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            total += len(node.decorator_list)
        return total

    def _count_magic_methods(self, tree: ast.AST) -> int:
        return sum(
            1 for n in iter_nodes(tree, (ast.FunctionDef, ast.AsyncFunctionDef))
            if n.name.startswith("__") and n.name.endswith("__")
        )

    def _has_self_recursion(self, tree: ast.AST) -> bool:
        for func in iter_nodes(tree, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for call in iter_nodes(func, ast.Call):
                if isinstance(call.func, ast.Name) and call.func.id == func.name:
                    return True
        return False

    def _has_try_except_pass(self, tree: ast.AST) -> bool:
        for handler in iter_nodes(tree, ast.ExceptHandler):
            if len(handler.body) == 1 and isinstance(handler.body[0], ast.Pass):
                return True
        return False

    def _has_bare_except(self, tree: ast.AST) -> bool:
        for handler in iter_nodes(tree, ast.ExceptHandler):
            if handler.type is None:
                return True
        return False


# ─── CLI self-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    _SAMPLE = """
import os, sqlite3, hashlib

PASSWORD = "supersecret123"

def login(username, password):
    conn = sqlite3.connect('users.db')
    query = f"SELECT * FROM users WHERE user='{username}' AND pass='{password}'"
    cursor = conn.execute(query)
    return cursor.fetchone()

def admin_exec(cmd):
    os.system(cmd)
    eval(cmd)
"""
    extractor = CodeFeatureExtractor()
    features = extractor.extract_features(_SAMPLE)
    print("Extracted features:")
    for k, v in features.items():
        print(f"  {k:35s}: {v}")
    print(f"\nTotal features: {len(features)}")
