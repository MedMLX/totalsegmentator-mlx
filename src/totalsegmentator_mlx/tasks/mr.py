"""TotalSegmentator MRI (50 whole-body structures) MedMLX entry point."""

from medmlx_core.declarations import ModelDeclaration

from totalsegmentator_mlx.subtasks import MR_MODEL, load_mr, run_mr, task_declaration

MODEL: ModelDeclaration = task_declaration(MR_MODEL, __name__)
run = run_mr
load_model = load_mr
