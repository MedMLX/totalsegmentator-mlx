"""TotalSegmentator head and neck bones and vessels (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEADNECK_BONES_VESSELS_MODEL,
    load_headneck_bones_vessels,
    run_headneck_bones_vessels,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(HEADNECK_BONES_VESSELS_MODEL, __name__)
run = run_headneck_bones_vessels
load_model = load_headneck_bones_vessels
