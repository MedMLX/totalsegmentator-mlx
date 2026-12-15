"""TotalSegmentator hip implant (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HIP_IMPLANT_MODEL,
    load_hip_implant,
    run_hip_implant,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(HIP_IMPLANT_MODEL, __name__)
run = run_hip_implant
load_model = load_hip_implant
