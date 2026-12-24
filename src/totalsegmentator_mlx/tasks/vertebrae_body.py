"""TotalSegmentator vertebral bodies and discs (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    VERTEBRAE_BODY_SPEC,
    load_vertebrae_body,
    run_vertebrae_body,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(VERTEBRAE_BODY_SPEC, __name__)
run = run_vertebrae_body
load_model = load_vertebrae_body
