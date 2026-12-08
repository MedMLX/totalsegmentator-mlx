"""Verify Z3 SMT-LIB2 arithmetic invariants under a strict per-proof timeout."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOF_FILES = (
    "geometry.smt2",
    "crop_ct.smt2",
    "cubic_zoom.smt2",
    "clean_body.smt2",
    "merge_part.smt2",
)


@pytest.mark.parametrize("filename", PROOF_FILES)
def test_z3_proofs_are_unsat(filename: str) -> None:
    """Every negated invariant obligation in the SMT-LIB2 script returns unsat."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 solver is not installed on PATH")
    proof = PROOFS_DIR / filename
    proc = subprocess.run(
        [z3, "-T:15", "-smt2", str(proof)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert "error" not in proc.stdout.lower(), proc.stdout
    statuses = [
        line.strip()
        for line in proc.stdout.splitlines()
        if line.strip() in {"unsat", "sat", "unknown"}
    ]
    assert statuses, f"No check-sat statuses found in {filename}: {proc.stdout}"
    assert all(status == "unsat" for status in statuses), (
        f"Unexpected Z3 status in {filename}: {statuses!r}\n{proc.stdout}"
    )
