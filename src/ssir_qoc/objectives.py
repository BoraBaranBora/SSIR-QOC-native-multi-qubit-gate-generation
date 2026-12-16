"""Hardware-independent publication weighting of support-resolved costs."""
from .metrics import PAIRWISE_SUPPORTS, TRIPARTITE_SUPPORTS

PAIRWISE_WEIGHT = 0.20
TRIPARTITE_WEIGHT = 0.50
FOUR_BODY_WEIGHT = 0.70

def apply_publication_weights(metrics, diagonality_weight):
    """Apply the original per-support weights in place, retaining metric keys."""
    costs = metrics["support_cost_terms"]

    pairwise_part = float(
        PAIRWISE_WEIGHT
        * sum(
            costs[s]
            for s in PAIRWISE_SUPPORTS
        )
    )

    tripartite_part = float(
        TRIPARTITE_WEIGHT
        * sum(
            costs[s]
            for s in TRIPARTITE_SUPPORTS
        )
    )

    four_body_part = float(
        FOUR_BODY_WEIGHT
        * costs["ABCD"]
    )

    interaction = float(
        pairwise_part
        + tripartite_part
        + four_body_part
    )

    diagonality = float(
        metrics["diagonality_error"]
    )

    total = float(
        interaction
        + diagonality_weight
        * diagonality
    )

    metrics["interaction_objective"] = interaction
    metrics["objective"] = interaction
    metrics["quocs_objective"] = total

    metrics["pairwise_weight_per_support"] = (
        PAIRWISE_WEIGHT
    )
    metrics["tripartite_weight_per_support"] = (
        TRIPARTITE_WEIGHT
    )
    metrics["four_body_weight"] = (
        FOUR_BODY_WEIGHT
    )

    return {"FoM": total}
