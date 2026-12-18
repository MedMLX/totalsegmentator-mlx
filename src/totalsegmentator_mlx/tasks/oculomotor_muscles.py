"""TotalSegmentator oculomotor muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    OCULOMOTOR_MUSCLES_SPEC,
    load_oculomotor_muscles,
    run_oculomotor_muscles,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(OCULOMOTOR_MUSCLES_SPEC, __name__)
run = run_oculomotor_muscles
load_model = load_oculomotor_muscles
