"""TotalSegmentator abdominal muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    ABDOMINAL_MUSCLES_MODEL,
    load_abdominal_muscles,
    run_abdominal_muscles,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(ABDOMINAL_MUSCLES_MODEL, __name__)
run = run_abdominal_muscles
load_model = load_abdominal_muscles
