"""TotalSegmentator cerebral ventricle parts (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    VENTRICLE_PARTS_MODEL,
    load_ventricle_parts,
    run_ventricle_parts,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(VENTRICLE_PARTS_MODEL, __name__)
run = run_ventricle_parts
load_model = load_ventricle_parts
