"""Exact search baselines, uncertainty-aware world-model planning, and counterfactual API (P27)."""

from hai.planning.counterfactual import (
    build_counterfactual_pairs,
    compare_counterfactual_actions,
    compare_counterfactual_intervention,
    evaluate_counterfactual_benchmark,
    rank_branch_outcomes,
)
from hai.planning.search import (
    EXACT_PROVENANCE,
    EXACT_SOURCE_TYPE,
    SIMULATION_PROVENANCE,
    SIMULATION_SOURCE_TYPE,
    PlanningError,
    PlanResult,
    compact_state_key,
    execute_plan_in_env,
    gridworld_heuristic,
    plan_astar,
    plan_bfs,
    plan_random_walk,
)
from hai.planning.world_search import (
    SimulatorProtocol,
    WorldSearchPlanner,
    plan_world_model_search,
)

__all__ = [
    "EXACT_PROVENANCE",
    "EXACT_SOURCE_TYPE",
    "PlanResult",
    "PlanningError",
    "SIMULATION_PROVENANCE",
    "SIMULATION_SOURCE_TYPE",
    "SimulatorProtocol",
    "WorldSearchPlanner",
    "build_counterfactual_pairs",
    "compact_state_key",
    "compare_counterfactual_actions",
    "compare_counterfactual_intervention",
    "evaluate_counterfactual_benchmark",
    "execute_plan_in_env",
    "gridworld_heuristic",
    "plan_astar",
    "plan_bfs",
    "plan_random_walk",
    "plan_world_model_search",
    "rank_branch_outcomes",
]
