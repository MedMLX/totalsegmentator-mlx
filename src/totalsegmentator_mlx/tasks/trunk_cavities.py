"""TotalSegmentator trunk cavities (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    TRUNK_CAVITIES_SPEC,
    load_trunk_cavities,
    run_trunk_cavities,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(TRUNK_CAVITIES_SPEC, __name__)
run = run_trunk_cavities
load_model = load_trunk_cavities
