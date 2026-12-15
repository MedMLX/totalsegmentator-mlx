"""TotalSegmentator breasts (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    BREASTS_MODEL,
    load_breasts,
    run_breasts,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(BREASTS_MODEL, __name__)
run = run_breasts
load_model = load_breasts
