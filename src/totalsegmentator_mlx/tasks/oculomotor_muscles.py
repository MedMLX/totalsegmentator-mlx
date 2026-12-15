"""TotalSegmentator oculomotor muscles (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    OCULOMOTOR_MUSCLES_MODEL,
    load_oculomotor_muscles,
    run_oculomotor_muscles,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(OCULOMOTOR_MUSCLES_MODEL, __name__)
run = run_oculomotor_muscles
load_model = load_oculomotor_muscles
