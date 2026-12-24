"""TotalSegmentator liver lesions (MRI) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_LESIONS_MR_SPEC,
    load_liver_lesions_mr,
    run_liver_lesions_mr,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(LIVER_LESIONS_MR_SPEC, __name__)
run = run_liver_lesions_mr
load_model = load_liver_lesions_mr
