"""TotalSegmentator teeth and jaw (CT/CBCT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    TEETH_MODEL,
    load_teeth,
    run_teeth,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(TEETH_MODEL, __name__)
run = run_teeth
load_model = load_teeth
