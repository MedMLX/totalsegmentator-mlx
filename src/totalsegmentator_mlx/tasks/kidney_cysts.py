"""TotalSegmentator kidney cysts (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    KIDNEY_CYSTS_MODEL,
    load_kidney_cysts,
    run_kidney_cysts,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(KIDNEY_CYSTS_MODEL, __name__)
run = run_kidney_cysts
load_model = load_kidney_cysts
