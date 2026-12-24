"""TotalSegmentator pleural and pericardial effusion (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    PLEURAL_EFFUSION_SPEC,
    load_pleural_effusion,
    run_pleural_effusion,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(PLEURAL_EFFUSION_SPEC, __name__)
run = run_pleural_effusion
load_model = load_pleural_effusion
