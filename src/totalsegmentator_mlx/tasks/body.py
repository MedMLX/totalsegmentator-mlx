"""TotalSegmentator body trunk and extremities (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    BODY_MODEL,
    load_body,
    run_body,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(BODY_MODEL, __name__)
run = run_body
load_model = load_body
