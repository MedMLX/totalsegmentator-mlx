"""TotalSegmentator head glands and cavities (CT) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import (
    HEAD_GLANDS_CAVITIES_SPEC,
    load_head_glands_cavities,
    run_head_glands_cavities,
    subtask_declaration,
)

MODEL: ModelDeclaration = subtask_declaration(HEAD_GLANDS_CAVITIES_SPEC, __name__)
run = run_head_glands_cavities
load_model = load_head_glands_cavities
