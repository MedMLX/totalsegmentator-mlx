"""TotalSegmentator abdominal muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    ABDOMINAL_MUSCLES_SPEC,
    load_abdominal_muscles,
    run_abdominal_muscles,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(ABDOMINAL_MUSCLES_SPEC, __name__)
run = run_abdominal_muscles
load_model = load_abdominal_muscles
