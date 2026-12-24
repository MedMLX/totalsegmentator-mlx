"""TotalSegmentator lung vessels and airways (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    LUNG_VESSELS_SPEC,
    load_lung_vessels,
    run_lung_vessels,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(LUNG_VESSELS_SPEC, __name__)
run = run_lung_vessels
load_model = load_lung_vessels
