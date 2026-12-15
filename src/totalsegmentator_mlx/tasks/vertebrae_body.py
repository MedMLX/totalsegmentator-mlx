"""TotalSegmentator vertebral bodies and discs (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    VERTEBRAE_BODY_MODEL,
    load_vertebrae_body,
    run_vertebrae_body,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(VERTEBRAE_BODY_MODEL, __name__)
run = run_vertebrae_body
load_model = load_vertebrae_body
