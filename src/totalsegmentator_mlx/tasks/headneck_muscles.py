"""TotalSegmentator head and neck muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEADNECK_MUSCLES_SPEC,
    load_headneck_muscles,
    run_headneck_muscles,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(HEADNECK_MUSCLES_SPEC, __name__)
run = run_headneck_muscles
load_model = load_headneck_muscles
