"""TotalSegmentator head and neck muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEADNECK_MUSCLES_MODEL,
    load_headneck_muscles,
    run_headneck_muscles,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(HEADNECK_MUSCLES_MODEL, __name__)
run = run_headneck_muscles
load_model = load_headneck_muscles
