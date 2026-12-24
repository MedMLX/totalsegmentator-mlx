"""TotalSegmentator liver lesions (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LIVER_LESIONS_SPEC,
    load_liver_lesions,
    run_liver_lesions,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(LIVER_LESIONS_SPEC, __name__)
run = run_liver_lesions
load_model = load_liver_lesions
