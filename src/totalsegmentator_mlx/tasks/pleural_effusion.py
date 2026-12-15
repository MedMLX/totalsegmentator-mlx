"""TotalSegmentator pleural and pericardial effusion (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    PLEURAL_EFFUSION_MODEL,
    load_pleural_effusion,
    run_pleural_effusion,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(PLEURAL_EFFUSION_MODEL, __name__)
run = run_pleural_effusion
load_model = load_pleural_effusion
