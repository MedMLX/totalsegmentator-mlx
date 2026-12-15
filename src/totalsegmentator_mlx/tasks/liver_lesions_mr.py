"""TotalSegmentator liver lesions (MRI) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_LESIONS_MR_MODEL,
    load_liver_lesions_mr,
    run_liver_lesions_mr,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(LIVER_LESIONS_MR_MODEL, __name__)
run = run_liver_lesions_mr
load_model = load_liver_lesions_mr
