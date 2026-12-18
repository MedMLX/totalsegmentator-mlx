"""TotalSegmentator vertebrae (MRI) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    VERTEBRAE_MR_SPEC,
    load_vertebrae_mr,
    run_vertebrae_mr,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(VERTEBRAE_MR_SPEC, __name__)
run = run_vertebrae_mr
load_model = load_vertebrae_mr
