"""TotalSegmentator lung nodules (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LUNG_NODULES_SPEC,
    load_lung_nodules,
    run_lung_nodules,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(LUNG_NODULES_SPEC, __name__)
run = run_lung_nodules
load_model = load_lung_nodules
