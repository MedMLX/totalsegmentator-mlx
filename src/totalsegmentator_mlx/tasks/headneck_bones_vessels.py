"""TotalSegmentator head and neck bones and vessels (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEADNECK_BONES_VESSELS_SPEC,
    load_headneck_bones_vessels,
    run_headneck_bones_vessels,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(HEADNECK_BONES_VESSELS_SPEC, __name__)
run = run_headneck_bones_vessels
load_model = load_headneck_bones_vessels
