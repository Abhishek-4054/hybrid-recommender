"""
feature_engineering.py
========================
Builds the user feature matrix used by all downstream models.

Features computed:
  1. RFM  — Recency, Frequency, Monetary value (classic CRM signals)
  2. Category distribution — fraction of spend in each category
  3. Region one-hot encoding — geographic dummy variables
  4. Time-decay weight — recent purchases weighted more heavily
  5. Region boost score — per-user affinity boost for regional preferences

WHY each feature:
  - RFM captures WHO the customer is (engaged? big spender? churning?)
  - Category dist tells WHAT they buy
  - Region encoding lets the model learn geographic patterns
  - Time decay ensures we don't recommend things the user bought long ago
  - Region boost amplifies local bestsellers appropriately

Run:
    python src/feature_engineering.py
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os

REFERENCE_DATE = datetime(2025, 1, 1)   # "today" for recency calculation
DECAY_LAMBDA   = 30.0                   # Half-life: 30 days


def compute_rfm(txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Recency  – days since last purchase (lower = more recent = better)
    Frequency – total number of transactions
    Monetary  – total spend in INR

    These are normalized to [0,1] then stored as raw + scaled.
    """
    txn_df = txn_df.copy()
    txn_df["purchase_date"] = pd.to_datetime(txn_df["purchase_date"])

    rfm = txn_df.groupby("user_id").agg(
        last_purchase_date=("purchase_date", "max"),
        frequency=("transaction_id", "nunique"),
        monetary=("total_price", "sum"),
    ).reset_index()

    # Recency in days (lower = more recent)
    rfm["recency"] = (REFERENCE_DATE - rfm["last_purchase_date"]).dt.days
    rfm.drop(columns=["last_purchase_date"], inplace=True)

    # Min-max normalisation for each metric
    for col in ["recency", "frequency", "monetary"]:
        min_v, max_v = rfm[col].min(), rfm[col].max()
        rfm[f"{col}_norm"] = (rfm[col] - min_v) / (max_v - min_v + 1e-9)

    # Invert recency norm so higher = more recent (better)
    rfm["recency_norm"] = 1.0 - rfm["recency_norm"]

    print(f"[RFM] Computed for {len(rfm):,} users")
    return rfm


def compute_category_distribution(txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    For each user, compute what fraction of their spend went to each category.
    e.g. user spent 40% on Electronics, 30% Grocery, etc.
    These become user taste fingerprints.
    """
    spend_by_cat = txn_df.groupby(["user_id", "category"])["total_price"].sum().reset_index()
    total_spend  = txn_df.groupby("user_id")["total_price"].sum().reset_index(name="total_spend")

    spend_by_cat = spend_by_cat.merge(total_spend, on="user_id")
    spend_by_cat["cat_fraction"] = spend_by_cat["total_price"] / spend_by_cat["total_spend"]

    cat_dist = spend_by_cat.pivot(index="user_id", columns="category", values="cat_fraction").fillna(0)
    cat_dist.columns = [f"cat_{c.replace(' & ', '_').replace(' ', '_').lower()}" for c in cat_dist.columns]
    cat_dist = cat_dist.reset_index()

    print(f"[Category Dist] {cat_dist.shape[1]-1} category features for {len(cat_dist):,} users")
    return cat_dist


def compute_time_decay(txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Time-decay weight:
        decay_weight = exp(-days_since_purchase / 30)

    Aggregates the mean decay weight per user. Users who bought recently
    get high scores (near 1.0); users inactive for 90+ days get near 0.0.

    This prevents recommending categories the user stopped caring about.
    """
    txn_df = txn_df.copy()
    txn_df["purchase_date"] = pd.to_datetime(txn_df["purchase_date"])
    txn_df["days_since"] = (REFERENCE_DATE - txn_df["purchase_date"]).dt.days
    txn_df["decay_weight"] = np.exp(-txn_df["days_since"] / DECAY_LAMBDA)

    decay = txn_df.groupby("user_id")["decay_weight"].mean().reset_index(name="time_decay_score")

    print(f"[Time Decay] Computed for {len(decay):,} users | "
          f"Mean decay: {decay['time_decay_score'].mean():.4f}")
    return decay


def compute_region_boost(users_df: pd.DataFrame, txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Region boost: measures how much a user's purchase pattern aligns with
    the dominant buying pattern in their region.

    High boost → user buys what's popular in their region → region-based
    recommendations are more likely to resonate.

    Calculated as cosine similarity between:
      - user's category distribution
      - region's average category distribution
    """
    # Region-level category distribution
    merged = txn_df.merge(users_df[["user_id", "region"]], on="user_id")
    region_spend = merged.groupby(["region", "category"])["total_price"].sum()
    region_total = merged.groupby("region")["total_price"].sum()
    region_frac  = (region_spend / region_total).reset_index(name="region_cat_frac")
    region_pivot = region_frac.pivot(index="region", columns="category", values="region_cat_frac").fillna(0)

    # User category distribution
    user_spend = txn_df.groupby(["user_id", "category"])["total_price"].sum()
    user_total = txn_df.groupby("user_id")["total_price"].sum()
    user_frac  = (user_spend / user_total).reset_index(name="user_cat_frac")
    user_pivot = user_frac.pivot(index="user_id", columns="category", values="user_cat_frac").fillna(0)

    # Join users to their region vector
    user_region = users_df[["user_id", "region"]].set_index("user_id")

    records = []
    cats = sorted(txn_df["category"].unique())

    for uid in user_pivot.index:
        region = user_region.loc[uid, "region"]
        u_vec  = user_pivot.loc[uid, cats].values
        r_vec  = region_pivot.loc[region, cats].values

        # Cosine similarity
        denom = (np.linalg.norm(u_vec) * np.linalg.norm(r_vec)) + 1e-9
        boost = float(np.dot(u_vec, r_vec) / denom)
        records.append({"user_id": uid, "region_boost_score": boost})

    df = pd.DataFrame(records)
    print(f"[Region Boost] Computed for {len(df):,} users | "
          f"Mean boost: {df['region_boost_score'].mean():.4f}")
    return df


def compute_region_onehot(users_df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode Region: North, South, East, West → 4 binary columns.
    Models can learn region-specific patterns from these.
    """
    dummies = pd.get_dummies(users_df[["user_id", "region"]], columns=["region"], prefix="region")
    print(f"[Region OHE] Columns: {[c for c in dummies.columns if 'region_' in c]}")
    return dummies


def build_feature_matrix(users_df: pd.DataFrame, txn_df: pd.DataFrame) -> pd.DataFrame:
    """
    Assembles all features into a single user feature matrix.
    Left-joins everything on user_id so we have one row per user.
    Users with no transactions get zeros.
    """
    rfm      = compute_rfm(txn_df)
    cat_dist = compute_category_distribution(txn_df)
    decay    = compute_time_decay(txn_df)
    boost    = compute_region_boost(users_df, txn_df)
    region   = compute_region_onehot(users_df)

    # Start from all users
    features = users_df[["user_id", "income_level", "preferred_category"]].copy()

    for df in [rfm, cat_dist, decay, boost, region]:
        features = features.merge(df, on="user_id", how="left")

    # Fill NaN (users with no purchases)
    num_cols = features.select_dtypes(include=[np.number]).columns
    features[num_cols] = features[num_cols].fillna(0)

    print(f"\n[Feature Matrix] Shape: {features.shape}")
    print(f"  Columns: {list(features.columns)}")
    return features


if __name__ == "__main__":
    print("=" * 60)
    print("  Feature Engineering")
    print("=" * 60)

    users_df = pd.read_csv("data/users.csv")
    txn_df   = pd.read_csv("data/transactions.csv")

    features = build_feature_matrix(users_df, txn_df)
    os.makedirs("data", exist_ok=True)
    features.to_csv("data/user_features.csv", index=False)
    print("\n[✓] Saved: data/user_features.csv")
