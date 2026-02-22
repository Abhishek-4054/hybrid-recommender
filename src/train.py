"""
train.py  (SageMaker Training Job entry point)
=================================================
Implements three complementary models:

1. KMeans Segmentation
   ─────────────────────
   Groups users into behaviorally similar segments based on their
   RFM + category distribution features. Within each cluster,
   the most-purchased products become cluster recommendations.

   WHY KMeans: Simple, interpretable, fast. Captures "you're similar
   to users who bought X" without needing explicit item ratings.

2. FP-Growth (Market Basket Analysis)
   ────────────────────────────────────
   Finds products frequently bought TOGETHER in the same invoice.
   These become association rules: "users who buy A also buy B".

   WHY FP-Growth: Captures co-purchase signals invisible to collaborative
   filtering. Essential for cross-category suggestions.

3. Popularity Scoring
   ─────────────────────
   Each product gets a popularity score based on purchase frequency
   weighted by how recently it was bought (time-decay weighted).

   WHY Popularity: Cold-start fallback and diversity booster.

Usage (local):
    python src/train.py --data-dir data/ --model-dir models/

Usage (SageMaker):
    Automatically called by the training job with SM environment variables.
"""

import argparse
import json
import os
import pickle
import tarfile
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import datetime

# FP-Growth is optional — falls back to co-occurrence counting if mlxtend missing
try:
    from mlxtend.frequent_patterns import fpgrowth, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    HAS_MLXTEND = True
except ImportError:
    HAS_MLXTEND = False
    print("[WARN] mlxtend not found. Using co-occurrence fallback for market basket analysis.")
    print("       Install with: pip install mlxtend")

REFERENCE_DATE = datetime(2025, 1, 1)
DECAY_LAMBDA   = 30.0
N_CLUSTERS     = 8   # Segments: budget-grocery, premium-electronics, etc.

# ─── Helpers ─────────────────────────────────────────────────────────────────

def get_numeric_features(features_df: pd.DataFrame) -> np.ndarray:
    """
    Extract only numeric columns (exclude IDs, labels, string columns)
    for KMeans. Returns scaled numpy array.
    """
    exclude = ["user_id", "income_level", "preferred_category"]
    numeric_cols = [c for c in features_df.columns
                    if c not in exclude and features_df[c].dtype in [np.float64, np.int64, float, int]]
    X = features_df[numeric_cols].fillna(0).values
    return X, numeric_cols


# ─── Model 1: KMeans Segmentation ────────────────────────────────────────────

def train_kmeans(features_df: pd.DataFrame, txn_df: pd.DataFrame):
    """
    Train KMeans on user features.
    Returns:
      - kmeans model
      - scaler (for inference)
      - cluster_product_scores: {cluster_id: {product_id: score}}
    """
    X, feature_cols = get_numeric_features(features_df)

    # Scale features before clustering (KMeans is distance-based)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"[KMeans] Training on {X_scaled.shape[0]} users, {X_scaled.shape[1]} features")
    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # Assign cluster labels back to users
    features_df = features_df.copy()
    features_df["cluster"] = labels

    # For each cluster: which products are most popular?
    merged = txn_df.merge(features_df[["user_id", "cluster"]], on="user_id")
    cluster_product_scores = {}

    for cluster_id in range(N_CLUSTERS):
        cluster_txn = merged[merged["cluster"] == cluster_id]
        prod_freq = cluster_txn.groupby("product_id")["quantity"].sum()
        # Normalize to [0,1]
        total = prod_freq.sum() + 1e-9
        cluster_product_scores[cluster_id] = (prod_freq / total).to_dict()

    cluster_counts = pd.Series(labels).value_counts().sort_index()
    print(f"[KMeans] Cluster sizes:\n{cluster_counts.to_string()}")

    return kmeans, scaler, feature_cols, cluster_product_scores


# ─── Model 2: FP-Growth (Market Basket) ──────────────────────────────────────

def train_fpgrowth(txn_df: pd.DataFrame, min_support=0.005, min_confidence=0.2):
    """
    Build association rules from invoice-level baskets.

    min_support=0.005 → itemset must appear in ≥ 0.5% of invoices
    min_confidence=0.2 → rule must be correct ≥ 20% of the time

    WHY these thresholds: with 50k invoices and 500 products, stricter
    thresholds would give too few rules; looser would be noise.

    Returns:
      - rules DataFrame (antecedents → consequents + confidence, lift)
      - product_to_rules: {product_id: [recommended_product_ids]}
    """
    print("[FP-Growth] Building baskets from invoices...")

    baskets = txn_df.groupby("invoice_id")["product_id"].apply(list).tolist()

    if HAS_MLXTEND:
        te = TransactionEncoder()
        te_array = te.fit_transform(baskets)
        basket_df = pd.DataFrame(te_array, columns=te.columns_)
        print(f"[FP-Growth] Basket matrix: {basket_df.shape[0]} invoices × {basket_df.shape[1]} products")

        frequent_itemsets = fpgrowth(basket_df, min_support=min_support, use_colnames=True)
        print(f"[FP-Growth] Found {len(frequent_itemsets)} frequent itemsets")

        if len(frequent_itemsets) < 2:
            print("[FP-Growth] WARNING: Very few itemsets. Returning empty rules.")
            return pd.DataFrame(), {}

        rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
        rules = rules.sort_values("lift", ascending=False).reset_index(drop=True)
        print(f"[FP-Growth] Generated {len(rules)} rules | Top lift: {rules['lift'].max():.2f}")

        product_to_rules = {}
        for _, row in rules.iterrows():
            for antecedent in row["antecedents"]:
                if antecedent not in product_to_rules:
                    product_to_rules[antecedent] = []
                for consequent in row["consequents"]:
                    product_to_rules[antecedent].append({
                        "recommended_product": consequent,
                        "confidence": row["confidence"],
                        "lift": row["lift"],
                    })

        return rules, product_to_rules

    else:
        # ── Fallback: simple co-occurrence counting ──────────────────────────
        # For each pair of products that appear in the same basket, count occurrences.
        # This approximates FP-Growth's association rules without the mlxtend dependency.
        from collections import defaultdict
        cooccur = defaultdict(lambda: defaultdict(int))
        prod_count = defaultdict(int)
        n_baskets = len(baskets)

        for basket in baskets:
            basket_set = list(set(basket))  # deduplicate within invoice
            for p in basket_set:
                prod_count[p] += 1
            for i in range(len(basket_set)):
                for j in range(len(basket_set)):
                    if i != j:
                        cooccur[basket_set[i]][basket_set[j]] += 1

        # Convert to rules with support, confidence, lift
        product_to_rules = {}
        rule_count = 0
        for ant, consequents in cooccur.items():
            ant_support = prod_count[ant] / n_baskets
            if ant_support < min_support:
                continue
            for con, count in consequents.items():
                con_support = prod_count[con] / n_baskets
                joint_support = count / n_baskets
                if joint_support < min_support:
                    continue
                confidence = joint_support / (ant_support + 1e-9)
                lift = confidence / (con_support + 1e-9)
                if confidence >= min_confidence:
                    if ant not in product_to_rules:
                        product_to_rules[ant] = []
                    product_to_rules[ant].append({
                        "recommended_product": con,
                        "confidence": confidence,
                        "lift": lift,
                    })
                    rule_count += 1

        # Sort rules by lift
        for ant in product_to_rules:
            product_to_rules[ant].sort(key=lambda x: x["lift"], reverse=True)
            product_to_rules[ant] = product_to_rules[ant][:10]  # Keep top 10 per product

        print(f"[Co-occurrence Fallback] Generated {rule_count} rules for {len(product_to_rules)} products")
        return pd.DataFrame(), product_to_rules


# ─── Model 3: Popularity Scoring ─────────────────────────────────────────────

def compute_popularity(txn_df: pd.DataFrame) -> dict:
    """
    Global popularity score for each product.

    Score = time-decay-weighted purchase count, normalized to [0,1].

    A product bought 1000 times 2 years ago scores lower than one
    bought 500 times last week. This keeps recommendations fresh.
    """
    txn_df = txn_df.copy()
    txn_df["purchase_date"] = pd.to_datetime(txn_df["purchase_date"])
    txn_df["days_since"] = (REFERENCE_DATE - txn_df["purchase_date"]).dt.days
    txn_df["decay_weight"] = np.exp(-txn_df["days_since"] / DECAY_LAMBDA)

    pop = (txn_df
           .groupby("product_id")
           .apply(lambda g: (g["decay_weight"] * g["quantity"]).sum())
           .reset_index(name="raw_score"))

    min_s, max_s = pop["raw_score"].min(), pop["raw_score"].max()
    pop["popularity_score"] = (pop["raw_score"] - min_s) / (max_s - min_s + 1e-9)

    scores = pop.set_index("product_id")["popularity_score"].to_dict()
    top5 = sorted(scores, key=scores.get, reverse=True)[:5]
    print(f"[Popularity] Scored {len(scores)} products | Top5: {top5}")
    return scores


# ─── Main Training ─────────────────────────────────────────────────────────────

def main(data_dir: str, model_dir: str):
    os.makedirs(model_dir, exist_ok=True)

    print("=" * 60)
    print("  Hybrid Recommender — Model Training")
    print("=" * 60)

    # Load data
    features_df = pd.read_csv(os.path.join(data_dir, "user_features.csv"))
    txn_df      = pd.read_csv(os.path.join(data_dir, "transactions.csv"))
    products_df = pd.read_csv(os.path.join(data_dir, "products.csv"))
    users_df    = pd.read_csv(os.path.join(data_dir, "users.csv"))

    print(f"\nLoaded: {len(features_df)} users | {len(txn_df)} transactions | {len(products_df)} products")

    # Train all three models
    print("\n--- KMeans ---")
    kmeans, scaler, feature_cols, cluster_product_scores = train_kmeans(features_df, txn_df)

    print("\n--- FP-Growth ---")
    rules, product_to_rules = train_fpgrowth(txn_df)

    print("\n--- Popularity ---")
    popularity_scores = compute_popularity(txn_df)

    # Build user→cluster mapping (needed at inference)
    X, _ = get_numeric_features(features_df)
    X_scaled = scaler.transform(X)
    features_df["cluster"] = kmeans.predict(X_scaled)
    user_cluster_map = features_df.set_index("user_id")["cluster"].to_dict()

    # Build region boost and time decay lookup (precomputed for speed)
    region_boost_map = {}
    time_decay_map   = {}
    if "region_boost_score" in features_df.columns:
        region_boost_map = features_df.set_index("user_id")["region_boost_score"].to_dict()
    if "time_decay_score" in features_df.columns:
        time_decay_map = features_df.set_index("user_id")["time_decay_score"].to_dict()

    # User purchase history (for filtering already-bought items)
    user_history = txn_df.groupby("user_id")["product_id"].apply(list).to_dict()

    # ── Save all artifacts ───────────────────────────────────────────
    artifacts = {
        "kmeans":                 kmeans,
        "scaler":                 scaler,
        "feature_cols":           feature_cols,
        "cluster_product_scores": cluster_product_scores,
        "product_to_rules":       product_to_rules,
        "popularity_scores":      popularity_scores,
        "user_cluster_map":       user_cluster_map,
        "region_boost_map":       region_boost_map,
        "time_decay_map":         time_decay_map,
        "user_history":           user_history,
        "products_df":            products_df.to_dict("records"),
    }

    pkl_path = os.path.join(model_dir, "artifacts.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(artifacts, f)

    # SageMaker expects model.tar.gz
    tar_path = os.path.join(model_dir, "model.tar.gz")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(pkl_path, arcname="artifacts.pkl")

    print(f"\n[✓] Saved artifacts → {pkl_path}")
    print(f"[✓] Saved model archive → {tar_path}")

    # Training summary
    summary = {
        "n_users":    len(features_df),
        "n_products": len(products_df),
        "n_clusters": N_CLUSTERS,
        "n_rules":    len(rules) if len(rules) > 0 else 0,
        "cluster_sizes": {str(k): int(v) for k, v in
                          pd.Series(kmeans.labels_).value_counts().items()},
    }
    with open(os.path.join(model_dir, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[✓] Training complete.")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir",  default="data/",   type=str)
    parser.add_argument("--model-dir", default="models/", type=str)
    args = parser.parse_args()
    main(args.data_dir, args.model_dir)
