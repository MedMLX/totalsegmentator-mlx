"""TotalSegmentator Couinaud liver segments (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_SEGMENTS_MODEL,
    load_liver_segments,
    run_liver_segments,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(LIVER_SEGMENTS_MODEL, __name__)
run = run_liver_segments
load_model = load_liver_segments
