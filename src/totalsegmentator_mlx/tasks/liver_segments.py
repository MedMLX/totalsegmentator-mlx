"""TotalSegmentator Couinaud liver segments (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_SEGMENTS_SPEC,
    load_liver_segments,
    run_liver_segments,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(LIVER_SEGMENTS_SPEC, __name__)
run = run_liver_segments
load_model = load_liver_segments
