"""
Dataset Generator — Session 1
Generates a synthetic, labelled, imbalanced code-vulnerability dataset
mirroring the NSL-KDD class distribution philosophy.
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import (
    VULNERABILITY_TYPES,
    CLASS_DISTRIBUTION,
    FEATURES_CSV,
    N_SAMPLES_DEFAULT,
    RANDOM_STATE,
)

# ──────────────────────────────────────────────────────────────────────────────
# Per-class feature generators
# Each returns a dict of feature-name → value tuned to make that class
# distinguishable from others via ML.
# ──────────────────────────────────────────────────────────────────────────────

rng = np.random.default_rng(RANDOM_STATE)


def _base() -> dict:
    """Generate baseline (NORMAL) feature values."""
    return {
        # Complexity
        "cyclomatic_complexity": int(rng.integers(1, 12)),
        "cognitive_complexity": int(rng.integers(1, 10)),
        "nesting_depth": int(rng.integers(0, 4)),
        "lines_of_code": int(rng.integers(5, 150)),
        "comment_ratio": float(round(rng.uniform(0.05, 0.35), 3)),
        # Pattern
        "framework_type": rng.choice(["standard", "django", "flask", "fastapi",
                                       "sqlalchemy"], p=[0.4, 0.2, 0.2, 0.1, 0.1]),
        "external_dependencies": int(rng.integers(0, 10)),
        # Service
        "uses_crypto": int(rng.random() < 0.2),
        "uses_network": int(rng.random() < 0.3),
        "uses_file_io": int(rng.random() < 0.3),
        "uses_database": int(rng.random() < 0.2),
        "uses_subprocess": int(rng.random() < 0.05),
        "uses_logging": int(rng.random() < 0.5),
        "uses_regex": int(rng.random() < 0.3),
        "uses_threading": int(rng.random() < 0.1),
        "uses_random": int(rng.random() < 0.1),
        # Flags
        "has_unsafe_ops": 0,
        "has_deprecated": int(rng.random() < 0.05),
        "has_eval": 0,
        "has_pickle": int(rng.random() < 0.05),
        # Data flow
        "input_parameters": int(rng.integers(0, 6)),
        "output_returns": int(rng.integers(0, 4)),
        "global_variables": int(rng.integers(0, 3)),
        "string_literals_count": int(rng.integers(0, 20)),
        "numeric_literals_count": int(rng.integers(0, 15)),
        # Anomaly
        "self_recursion": int(rng.random() < 0.05),
        "circular_imports": 0,
        "lambda_count": int(rng.integers(0, 3)),
        "yield_count": int(rng.integers(0, 2)),
        "async_count": int(rng.integers(0, 3)),
        # Sensitive
        "hardcoded_secrets": 0,
        "num_sensitive_calls": int(rng.integers(0, 3)),
        "num_auth_operations": int(rng.integers(0, 2)),
        "sql_query_count": int(rng.integers(0, 2)),
        "shell_command_count": 0,
        # Call-graph
        "function_calls": int(rng.integers(2, 30)),
        "api_calls": int(rng.integers(0, 10)),
        "class_count": int(rng.integers(0, 5)),
        "method_count": int(rng.integers(1, 15)),
        "decorator_count": int(rng.integers(0, 5)),
        "comprehension_count": int(rng.integers(0, 4)),
        "magic_method_count": int(rng.integers(0, 3)),
        # Control-flow
        "branch_count": int(rng.integers(0, 8)),
        "loop_count": int(rng.integers(0, 5)),
        "exception_count": int(rng.integers(0, 3)),
        "assertion_count": int(rng.integers(0, 2)),
        # Hygiene
        "exception_handling": int(rng.random() < 0.7),
        "has_try_except_pass": int(rng.random() < 0.05),
        "has_bare_except": int(rng.random() < 0.05),
        "input_validation": int(rng.random() < 0.6),
        "output_encoding": int(rng.random() < 0.4),
    }


def _patch_injection(f: dict) -> dict:
    f["sql_query_count"] = int(rng.integers(3, 15))
    f["input_validation"] = 0
    f["output_encoding"] = 0
    f["uses_database"] = 1
    f["shell_command_count"] = int(rng.integers(0, 5))
    f["has_unsafe_ops"] = int(rng.random() < 0.4)
    f["exception_handling"] = int(rng.random() < 0.2)
    f["num_sensitive_calls"] = int(rng.integers(2, 10))
    return f


def _patch_info_disclosure(f: dict) -> dict:
    f["uses_logging"] = 1
    f["string_literals_count"] = int(rng.integers(10, 40))
    f["output_encoding"] = 0
    f["hardcoded_secrets"] = int(rng.integers(0, 2))
    f["exception_handling"] = int(rng.random() < 0.3)
    f["comment_ratio"] = float(round(rng.uniform(0.0, 0.05), 3))
    return f


def _patch_weak_auth(f: dict) -> dict:
    f["num_auth_operations"] = int(rng.integers(0, 2))
    f["uses_crypto"] = 0
    f["hardcoded_secrets"] = int(rng.integers(0, 3))
    f["input_validation"] = 0
    f["has_bare_except"] = int(rng.random() < 0.4)
    f["exception_handling"] = 0
    return f


def _patch_priv_escalation(f: dict) -> dict:
    f["has_unsafe_ops"] = 1
    f["has_eval"] = 1
    f["num_sensitive_calls"] = int(rng.integers(5, 20))
    f["shell_command_count"] = int(rng.integers(1, 8))
    f["uses_subprocess"] = 1
    f["global_variables"] = int(rng.integers(2, 8))
    return f


def _patch_backdoor(f: dict) -> dict:
    f["hardcoded_secrets"] = int(rng.integers(1, 6))
    f["has_unsafe_ops"] = 1
    f["has_eval"] = int(rng.random() < 0.6)
    f["shell_command_count"] = int(rng.integers(0, 4))
    f["comment_ratio"] = float(round(rng.uniform(0.0, 0.03), 3))
    f["uses_logging"] = 0
    f["num_auth_operations"] = 0
    return f


def _patch_input_validation(f: dict) -> dict:
    f["input_validation"] = 0
    f["exception_handling"] = int(rng.random() < 0.15)
    f["input_parameters"] = int(rng.integers(3, 12))
    f["assertion_count"] = 0
    f["has_bare_except"] = int(rng.random() < 0.5)
    return f


def _patch_logic_bomb(f: dict) -> dict:
    f["async_count"] = int(rng.integers(1, 6))
    f["loop_count"] = int(rng.integers(3, 10))
    f["cyclomatic_complexity"] = int(rng.integers(15, 40))
    f["cognitive_complexity"] = int(rng.integers(12, 30))
    f["branch_count"] = int(rng.integers(5, 15))
    f["has_unsafe_ops"] = int(rng.random() < 0.5)
    f["uses_logging"] = 0
    f["shell_command_count"] = int(rng.integers(1, 5))
    return f


_PATCH_MAP = {
    "NORMAL": lambda f: f,
    "INJECTION": _patch_injection,
    "INFO_DISCLOSURE": _patch_info_disclosure,
    "WEAK_AUTH": _patch_weak_auth,
    "PRIV_ESCALATION": _patch_priv_escalation,
    "BACKDOOR": _patch_backdoor,
    "INPUT_VALIDATION": _patch_input_validation,
    "LOGIC_BOMB": _patch_logic_bomb,
}


class VulnerabilityDatasetGenerator:
    """
    Generate a synthetic, labelled vulnerability dataset.

    Each row represents a code "sample" with extracted features and a
    vulnerability label — analogous to a network flow record in NSL-KDD.
    """

    def generate_dataset(self, n_samples: int = N_SAMPLES_DEFAULT,
                          distribution: Optional[Dict[str, float]] = None) -> pd.DataFrame:
        """
        Generate *n_samples* rows with class distribution defined by *distribution*.
        Returns a shuffled DataFrame ready for training.
        """
        dist = distribution or CLASS_DISTRIBUTION
        records = []

        for vuln_type, proportion in dist.items():
            n = int(n_samples * proportion)
            patch_fn = _PATCH_MAP[vuln_type]
            for _ in range(n):
                sample = patch_fn(_base())
                sample["vulnerability_type"] = vuln_type
                sample["is_vulnerable"] = 0 if vuln_type == "NORMAL" else 1
                records.append(sample)

        df = pd.DataFrame(records)
        df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        return df

    def save(self, df: pd.DataFrame, path=FEATURES_CSV):
        """Persist dataset to CSV."""
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        print(f"[✓] Dataset saved to {path}  shape={df.shape}")

    def load(self, path=FEATURES_CSV) -> pd.DataFrame:
        """Load dataset from CSV."""
        return pd.read_csv(path)


# ─── CLI ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate Antigravity dataset")
    parser.add_argument("--samples", type=int, default=N_SAMPLES_DEFAULT)
    parser.add_argument("--output", type=str, default=str(FEATURES_CSV))
    args = parser.parse_args()

    gen = VulnerabilityDatasetGenerator()
    df = gen.generate_dataset(n_samples=args.samples)
    gen.save(df, path=args.output)

    print("\nClass distribution:")
    print(df["vulnerability_type"].value_counts())
    print("\nFeature dtypes sample:")
    print(df.dtypes.head(10))
