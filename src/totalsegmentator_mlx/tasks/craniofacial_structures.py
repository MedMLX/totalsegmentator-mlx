"""TotalSegmentator craniofacial structures (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    CRANIOFACIAL_STRUCTURES_SPEC,
    load_craniofacial_structures,
    run_craniofacial_structures,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(CRANIOFACIAL_STRUCTURES_SPEC, __name__)
run = run_craniofacial_structures
load_model = load_craniofacial_structures
