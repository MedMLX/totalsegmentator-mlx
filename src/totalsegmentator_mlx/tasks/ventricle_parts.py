"""TotalSegmentator cerebral ventricle parts (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    VENTRICLE_PARTS_SPEC,
    load_ventricle_parts,
    run_ventricle_parts,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(VENTRICLE_PARTS_SPEC, __name__)
run = run_ventricle_parts
load_model = load_ventricle_parts
