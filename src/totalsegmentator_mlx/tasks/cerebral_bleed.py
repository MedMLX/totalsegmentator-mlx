"""TotalSegmentator cerebral bleed (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    CEREBRAL_BLEED_MODEL,
    load_cerebral_bleed,
    run_cerebral_bleed,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(CEREBRAL_BLEED_MODEL, __name__)
run = run_cerebral_bleed
load_model = load_cerebral_bleed
