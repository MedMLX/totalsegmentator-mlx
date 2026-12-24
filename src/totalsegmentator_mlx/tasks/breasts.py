"""TotalSegmentator breasts (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    BREASTS_SPEC,
    load_breasts,
    run_breasts,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(BREASTS_SPEC, __name__)
run = run_breasts
load_model = load_breasts
