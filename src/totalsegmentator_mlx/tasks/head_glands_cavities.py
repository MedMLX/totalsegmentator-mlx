"""TotalSegmentator head glands and cavities (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEAD_GLANDS_CAVITIES_MODEL,
    load_head_glands_cavities,
    run_head_glands_cavities,
    task_declaration,
)

MODEL: ModelDeclaration = task_declaration(HEAD_GLANDS_CAVITIES_MODEL, __name__)
run = run_head_glands_cavities
load_model = load_head_glands_cavities
