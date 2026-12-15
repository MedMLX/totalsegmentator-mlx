"""TotalSegmentator craniofacial structures (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    CRANIOFACIAL_STRUCTURES_MODEL,
    load_craniofacial_structures,
    run_craniofacial_structures,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(CRANIOFACIAL_STRUCTURES_MODEL, __name__)
run = run_craniofacial_structures
load_model = load_craniofacial_structures
