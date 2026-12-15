"""TotalSegmentator liver lesions (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_LESIONS_MODEL,
    load_liver_lesions,
    run_liver_lesions,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(LIVER_LESIONS_MODEL, __name__)
run = run_liver_lesions
load_model = load_liver_lesions
