"""TotalSegmentator vertebrae (MRI) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    VERTEBRAE_MR_MODEL,
    load_vertebrae_mr,
    run_vertebrae_mr,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(VERTEBRAE_MR_MODEL, __name__)
run = run_vertebrae_mr
load_model = load_vertebrae_mr
