"""
inference.py  (SageMaker Inference Entry Point)
=================================================
Implements the Hybrid Ranking Formula:

  Final Score =
    0.30 × cluster_score        (similar users liked this)
    + 0.35 × association_score  (bought together with past purchases)
    + 0.20 × popularity_score   (globally trending)
    + 0.10 × time_decay         (user is recently active)
    + 0.05 × region_boost       (aligns with regional taste)

WHY HYBRID instead of a single model?
───────────────────────────────────────
  • KMeans alone ignores what products go together in baskets.
  • FP-Growth alone ignores user demographic segments.
  • Popularity alone recommends the same items to everyone.
  • Time decay alone doesn't understand purchase patterns.
  • Together, they complement each other's blind spots.

SageMaker requires:
  - model_fn(model_dir)    → loads and returns the model object
  - predict_fn(input, model) → runs inference, returns JSON-serializable output

For local testing, call predict() directly.
"""

import json
import os
import pickle
import tarfile
import traceback
import numpy as np


# ─── Hybrid Weights ────────────────────────────────────────────────────────────
WEIGHTS = {
    "cluster_score":     0.30,
    "association_score": 0.35,
    "popularity_score":  0.20,
    "time_decay":        0.10,
    "region_boost":      0.05,
}

TOP_N = 5


# ─── SageMaker Required Functions ─────────────────────────────────────────────

def model_fn(model_dir: str) -> dict:
    """
    Called once when the SageMaker endpoint container starts.
    Loads and unpacks model.tar.gz, deserializes artifacts.pkl.

    Returns a dict containing all model artifacts.
    """
    tar_path = os.path.join(model_dir, "model.tar.gz")
    pkl_path = os.path.join(model_dir, "artifacts.pkl")

    # If not already extracted, extract now
    if not os.path.exists(pkl_path) and os.path.exists(tar_path):
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(model_dir)

    with open(pkl_path, "rb") as f:
        artifacts = pickle.load(f)

    print(f"[model_fn] Loaded artifacts with keys: {list(artifacts.keys())}")
    return artifacts


def input_fn(request_body: str, content_type: str = "application/json") -> dict:
    """
    Parse the incoming request body.
    Expected JSON: {"user_id": "U00042"}
    """
    if content_type == "application/json":
        return json.loads(request_body)
    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data: dict, model: dict) -> dict:
    """
    Core hybrid ranking engine.

    Steps:
      1. Validate user
      2. Get cluster_score for all products via KMeans cluster
      3. Get association_score from FP-Growth rules based on past purchases
      4. Get popularity_score (global, product-level)
      5. Get time_decay and region_boost (user-level, constant across products)
      6. Combine with weighted sum
      7. Filter out already-purchased items
      8. Return top 5
    """
    user_id = input_data.get("user_id", "").strip()

    if not user_id:
        return {"error": "user_id is required", "recommendations": []}

    # Unpack artifacts
    cluster_product_scores = model["cluster_product_scores"]
    product_to_rules       = model["product_to_rules"]
    popularity_scores      = model["popularity_scores"]
    user_cluster_map       = model["user_cluster_map"]
    region_boost_map       = model["region_boost_map"]
    time_decay_map         = model["time_decay_map"]
    user_history           = model["user_history"]
    products_list          = model["products_df"]

    # All product IDs
    all_products = {p["product_id"]: p for p in products_list}

    # ── Step 1: Cluster score ────────────────────────────────────────
    # Which cluster is this user in? What did their cluster like?
    cluster_id = user_cluster_map.get(user_id)
    if cluster_id is None:
        # Unknown user — use cluster 0 as default (cold start)
        cluster_id = 0
    cluster_scores = cluster_product_scores.get(cluster_id, {})

    # ── Step 2: Association score ────────────────────────────────────
    # Look at user's purchase history and aggregate FP-Growth recommendations
    past_products = set(user_history.get(user_id, []))
    assoc_scores  = {}

    for prod in past_products:
        rules = product_to_rules.get(prod, [])
        for rule in rules:
            rec = rule["recommended_product"]
            # Confidence × lift as strength signal
            strength = rule["confidence"] * np.log1p(rule["lift"])
            assoc_scores[rec] = assoc_scores.get(rec, 0) + strength

    # Normalize association scores to [0,1]
    if assoc_scores:
        max_assoc = max(assoc_scores.values()) + 1e-9
        assoc_scores = {k: v / max_assoc for k, v in assoc_scores.items()}

    # ── Step 3-5: User-level scalars ─────────────────────────────────
    time_decay  = float(time_decay_map.get(user_id, 0.5))   # default: moderate
    region_boost = float(region_boost_map.get(user_id, 0.5))

    # ── Step 6: Compute hybrid score for every product ───────────────
    scored = []
    for prod_id, prod_info in all_products.items():
        c_score  = cluster_scores.get(prod_id, 0.0)
        a_score  = assoc_scores.get(prod_id, 0.0)
        p_score  = popularity_scores.get(prod_id, 0.0)

        final_score = (
            WEIGHTS["cluster_score"]     * c_score
            + WEIGHTS["association_score"] * a_score
            + WEIGHTS["popularity_score"]  * p_score
            + WEIGHTS["time_decay"]        * time_decay
            + WEIGHTS["region_boost"]      * region_boost
        )

        scored.append({
            "product_id":        prod_id,
            "product_name":      prod_info["product_name"],
            "category":          prod_info["category"],
            "price":             prod_info["price"],
            "brand":             prod_info.get("brand", ""),
            "final_score":       round(final_score, 6),
            "cluster_score":     round(c_score, 4),
            "association_score": round(a_score, 4),
            "popularity_score":  round(p_score, 4),
            "time_decay":        round(time_decay, 4),
            "region_boost":      round(region_boost, 4),
        })

    # ── Step 7: Sort and filter ───────────────────────────────────────
    # Remove already-purchased items (don't recommend what they have)
    scored = [s for s in scored if s["product_id"] not in past_products]
    scored.sort(key=lambda x: x["final_score"], reverse=True)

    top_recommendations = scored[:TOP_N]

    return {
        "user_id":         user_id,
        "cluster_id":      int(cluster_id),
        "recommendations": top_recommendations,
        "score_weights":   WEIGHTS,
    }


def output_fn(prediction: dict, accept: str = "application/json") -> str:
    """Serialize prediction to JSON string for HTTP response."""
    return json.dumps(prediction, indent=2)


# ─── Convenience wrapper for local/test usage ──────────────────────────────────

def predict(user_id: str, model_dir: str = "models/") -> dict:
    """
    Local test helper — loads model and runs prediction.
    Usage:
        from src.inference import predict
        result = predict("U00042", model_dir="models/")
    """
    model  = model_fn(model_dir)
    result = predict_fn({"user_id": user_id}, model)
    return result


if __name__ == "__main__":
    import sys
    uid = sys.argv[1] if len(sys.argv) > 1 else "U00001"
    result = predict(uid)
    print(json.dumps(result, indent=2))
