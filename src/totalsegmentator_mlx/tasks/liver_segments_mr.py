"""TotalSegmentator Couinaud liver segments (MRI) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_SEGMENTS_MR_MODEL,
    load_liver_segments_mr,
    run_liver_segments_mr,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(LIVER_SEGMENTS_MR_MODEL, __name__)
run = run_liver_segments_mr
load_model = load_liver_segments_mr
