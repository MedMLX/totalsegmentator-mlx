"""TotalSegmentator head muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEAD_MUSCLES_MODEL,
    load_head_muscles,
    run_head_muscles,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(HEAD_MUSCLES_MODEL, __name__)
run = run_head_muscles
load_model = load_head_muscles
