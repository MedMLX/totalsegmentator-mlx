"""TotalSegmentator teeth and jaw (CT/CBCT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    TEETH_SPEC,
    load_teeth,
    run_teeth,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(TEETH_SPEC, __name__)
run = run_teeth
load_model = load_teeth
