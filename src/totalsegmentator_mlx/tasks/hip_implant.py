"""TotalSegmentator hip implant (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HIP_IMPLANT_SPEC,
    load_hip_implant,
    run_hip_implant,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(HIP_IMPLANT_SPEC, __name__)
run = run_hip_implant
load_model = load_hip_implant
