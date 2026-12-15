"""TotalSegmentator body trunk and extremities (MRI) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    BODY_MR_MODEL,
    load_body_mr,
    run_body_mr,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(BODY_MR_MODEL, __name__)
run = run_body_mr
load_model = load_body_mr
