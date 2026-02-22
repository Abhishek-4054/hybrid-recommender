# 🛒 Hybrid Recommendation System — AWS SageMaker

> A production-ready, end-to-end recommendation engine using KMeans clustering,
> FP-Growth market basket analysis, and popularity scoring combined into a single
> hybrid ranking formula. Deployable on AWS SageMaker with API Gateway integration.

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture Diagram](#architecture-diagram)
3. [Quick Start (Local — No AWS)](#quick-start-local--no-aws)
4. [Dataset](#dataset)
5. [Feature Engineering](#feature-engineering)
6. [Models](#models)
7. [Hybrid Ranking Formula](#hybrid-ranking-formula)
8. [SageMaker Workflow](#sagemaker-workflow)
9. [Pre-Deploy Testing](#pre-deploy-testing)
10. [Deployment Steps](#deployment-steps)
11. [API Gateway Integration](#api-gateway-integration)
12. [Project Structure](#project-structure)
13. [Tech Stack](#tech-stack)
14. [Future Improvements](#future-improvements)

---

## Project Overview

This project builds a **hybrid recommendation system** for an Indian e-commerce platform.  
It recommends the **top 5 products** for any user by combining:

| Signal | Source | Weight |
|--------|--------|--------|
| Cluster Score | Which products did similar users buy? (KMeans) | 30% |
| Association Score | What gets bought together? (FP-Growth) | 35% |
| Popularity Score | What's trending globally? | 20% |
| Time Decay | Is this user still active? | 10% |
| Region Boost | Does this align with their region's taste? | 5% |

**Why hybrid?** Each model covers a different blind spot:
- KMeans alone can't capture co-purchase patterns
- FP-Growth alone ignores user demographics
- Popularity alone gives everyone the same result
- Combined, they complement each other and produce diverse, relevant recommendations

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA LAYER                                  │
│  data/generate_dataset.py                                       │
│  ┌──────────┐  ┌──────────┐  ┌─────────────────────────────┐   │
│  │ 10K Users│  │500 Prods │  │ 50K Invoices + Transactions │   │
│  └────┬─────┘  └────┬─────┘  └──────────────┬──────────────┘   │
└───────┼─────────────┼────────────────────────┼─────────────────┘
        │             │                         │
┌───────▼─────────────▼─────────────────────────▼─────────────────┐
│                  FEATURE ENGINEERING                             │
│  src/feature_engineering.py                                      │
│  ┌───────┐ ┌───────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐  │
│  │  RFM  │ │ Category  │ │  Region  │ │  Time    │ │ Region │  │
│  │       │ │   Dist    │ │   OHE    │ │  Decay   │ │ Boost  │  │
│  └───┬───┘ └─────┬─────┘ └────┬─────┘ └────┬─────┘ └───┬────┘  │
└──────┼───────────┼────────────┼────────────┼───────────┼────────┘
       └───────────┴────────────┴────────────┴───────────┘
                               │
                    user_features.csv
                               │
┌──────────────────────────────▼────────────────────────────────────┐
│                        MODEL TRAINING                             │
│  src/train.py                                                     │
│  ┌───────────────┐  ┌──────────────────┐  ┌───────────────────┐  │
│  │  KMeans (k=8) │  │  FP-Growth MBA   │  │  Popularity Score │  │
│  │  User Segments│  │  Product Rules   │  │  Time-Weighted    │  │
│  └───────┬───────┘  └────────┬─────────┘  └─────────┬─────────┘  │
│          └──────────────────┼───────────────────────┘            │
│                             ▼                                     │
│                       artifacts.pkl → model.tar.gz               │
└──────────────────────────────┬────────────────────────────────────┘
                               │ S3
┌──────────────────────────────▼────────────────────────────────────┐
│                    SAGEMAKER PIPELINE                             │
│  pipeline.py                                                      │
│  ┌─────────────┐   ┌──────────────┐   ┌────────────────────┐     │
│  │ Processing  │──▶│  Training    │──▶│  Register Model    │     │
│  │ Job         │   │  Job         │   │  (Model Registry)  │     │
│  └─────────────┘   └──────────────┘   └────────────────────┘     │
└──────────────────────────────┬────────────────────────────────────┘
                               │ model.tar.gz
┌──────────────────────────────▼────────────────────────────────────┐
│                        INFERENCE                                  │
│  src/inference.py                                                 │
│                                                                   │
│  Hybrid Score = 0.30×cluster + 0.35×assoc + 0.20×pop             │
│               + 0.10×decay + 0.05×boost                          │
│                                                                   │
│  → Top 5 product recommendations                                  │
└──────────────────────────────┬────────────────────────────────────┘
                               │
              ┌────────────────▼────────────────┐
              │       SERVING LAYER             │
              │                                 │
              │  SageMaker Endpoint             │
              │       ▲                         │
              │       │ boto3                   │
              │  AWS Lambda                     │
              │       ▲                         │
              │       │ HTTP                    │
              │  API Gateway REST API           │
              │       ▲                         │
              │       │ GET /recommend?user_id= │
              │  Mobile App / Website           │
              └─────────────────────────────────┘
```

---

## Quick Start (Local — No AWS)

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/hybrid-recommender.git
cd hybrid-recommender

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run complete local pipeline (no AWS needed)
python scripts/run_local.py

# 4. Or use the Jupyter notebook
jupyter notebook notebooks/exploration.ipynb
```

This generates the dataset, engineers features, trains all three models,
and prints sample recommendations — all in under 5 minutes on a laptop.

---

## Dataset

### Users (`data/users.csv`) — 10,000 records

| Column | Description | Example |
|--------|-------------|---------|
| user_id | Unique identifier | U00001 |
| region | Geographic region | North, South, East, West |
| state | Indian state | Maharashtra |
| city | City | Mumbai |
| income_level | Low / Medium / High | Medium |
| preferred_category | Favorite shopping category | Electronics |
| signup_date | Registration date | 2022-03-14 |
| age | User age (18-65) | 32 |
| gender | M / F / Other | M |

**Income distribution:** Low 35% · Medium 45% · High 20%  
(reflects realistic economic stratification)

### Products (`data/products.csv`) — 500 records

Real brands across 5 categories with realistic pricing:

| Category | Price Range (₹) | Examples |
|----------|-----------------|---------|
| Electronics | 10,000 – 1,20,000 | Apple iPhone 14, Samsung Galaxy S23, Sony WH-1000XM5 |
| Grocery | 20 – 1,000 | Amul Taaza Milk, Aashirvaad Atta, Maggi Noodles |
| Fashion | 500 – 8,000 | Nike Air Max, Levi's 511 Jeans, Allen Solly Shirt |
| Healthcare | 100 – 5,000 | MuscleBlaze Whey Protein, Omron Thermometer, Dabur Chyawanprash |
| Home & Kitchen | 500 – 40,000 | Prestige Pressure Cooker, Philips Mixer, IKEA Table |

### Transactions (`data/transactions.csv`) — ~1,20,000 rows (from 50,000 invoices)

| Column | Description |
|--------|-------------|
| transaction_id | Unique line ID |
| invoice_id | Groups multiple items per purchase |
| user_id | Buyer |
| product_id | Product |
| quantity | Units purchased |
| unit_price | Price with ±5% variation |
| total_price | unit_price × quantity |
| purchase_date | Date of purchase |
| payment_type | UPI, Credit Card, etc. |

**Realistic biases built in:**
- **Seasonal**: Electronics peak in October (Diwali), Fashion in February (Valentine's)
- **Income**: High-income users buy more items per invoice (up to 5 items)
- **Regional**: South users buy more Electronics; East users buy more Grocery
- **UPI dominance**: 35% of payments via UPI (realistic for India)

---

## Feature Engineering

### 1. RFM (Recency, Frequency, Monetary)

Classic CRM framework adapted for e-commerce:

```
Recency  → days since last purchase (inverted: more recent = higher score)
Frequency → total unique transactions (more = higher engagement)
Monetary  → total spend in ₹ (higher = higher value customer)
```

All three are min-max normalized to [0,1]. A user who bought yesterday
(low recency), 50 times (high frequency) for ₹50,000 (high monetary) is
a high-value active user and will receive more personalized recommendations.

### 2. Category Distribution

For each user, what fraction of their total spend went to each category?

```
User A: Electronics 60%, Grocery 20%, Fashion 20%
User B: Grocery 70%, Healthcare 20%, Home 10%
```

These become "taste fingerprints" that KMeans uses to cluster similar users.

### 3. Region One-Hot Encoding

```
region → [region_North, region_South, region_East, region_West]
```

Allows the model to learn that users in certain regions prefer certain products
without manually hardcoding these rules.

### 4. Time Decay

```python
decay_weight = exp(-days_since_purchase / 30)
```

A purchase made today gets weight ≈ 1.0.  
A purchase made 30 days ago gets weight ≈ 0.37.  
A purchase made 90 days ago gets weight ≈ 0.05.  

This ensures we weight recent behavior more heavily and don't recommend
things that were fashionable 2 years ago.

### 5. Region Boost Score

Cosine similarity between a user's category distribution and their region's
average category distribution. High boost = user shops like their region's
typical customer, so regional bestsellers are likely relevant.

---

## Models

### KMeans Clustering (k=8 segments)

Groups the 10,000 users into 8 behaviorally distinct segments:

| Segment Type | Characteristics |
|-------------|-----------------|
| Budget Grocery Shoppers | Low income, high grocery frequency |
| Premium Electronics Buyers | High income, Electronics-focused |
| Fashion Enthusiasts | Medium income, Fashion-dominant |
| Health Conscious | Healthcare-heavy, medium frequency |
| Home Decorators | Home & Kitchen, seasonal peaks |
| Multi-Category Shoppers | Balanced distribution across all categories |
| Occasional Big Spenders | Low frequency, very high monetary |
| Churning Users | High recency (haven't bought recently) |

For each cluster, we precompute which products are most popular → these
become the cluster-based recommendations.

### FP-Growth (Market Basket Analysis)

Finds products frequently bought in the **same invoice**:

```
Example rules found:
  {Maggi Noodles} → {Parle-G Biscuits}          confidence=0.42, lift=3.1
  {Nike Air Max}  → {Adidas Running T-shirt}     confidence=0.38, lift=4.2
  {iPhone 14}     → {Apple Watch Series 8}       confidence=0.31, lift=5.6
```

Parameters:
- `min_support=0.005` → itemset must appear in ≥ 0.5% of baskets
- `min_confidence=0.2` → rule must hold ≥ 20% of the time

Score = `confidence × log(1 + lift)` — rewards rules that are both frequent and surprising.

### Popularity Scoring

```python
popularity_score = sum(decay_weight × quantity) per product, normalized to [0,1]
```

Prevents stale bestsellers from dominating. A product that sold 1,000 units
two years ago scores lower than one that sold 500 units last week.

---

## Hybrid Ranking Formula

```
Final Score =
  0.30 × cluster_score        (collaborative filtering via KMeans)
  + 0.35 × association_score  (co-purchase via FP-Growth)
  + 0.20 × popularity_score   (global trend signal)
  + 0.10 × time_decay         (user recency / activity level)
  + 0.05 × region_boost       (geographic affinity)
```

**Why these weights?**
- Association (0.35) gets the highest weight because co-purchase signals are
  the most direct "intent" signal available without explicit ratings.
- Cluster (0.30) provides personalization for users with limited history.
- Popularity (0.20) ensures we always have something to recommend (cold start).
- Time decay (0.10) adjusts recommendation aggressiveness based on user activity.
- Region boost (0.05) is a soft signal, just enough to break ties.

All scores are already normalized to [0,1], so the weighted sum is bounded
and comparable across users.

---

## SageMaker Workflow

```
pipeline.py creates 3 connected steps:

Step 1: ProcessingJob (SKLearnProcessor, ml.m5.large)
─────────────────────────────────────────────────────
  Input:  Raw CSV files from S3
  Action: Runs feature_engineering.py
  Output: user_features.csv → S3

Step 2: TrainingJob (SKLearn estimator, ml.m5.xlarge)
──────────────────────────────────────────────────────
  Input:  user_features.csv + transactions.csv from S3
  Action: Runs train.py → KMeans + FP-Growth + Popularity
  Output: model.tar.gz → S3

Step 3: RegisterModel (Model Registry)
───────────────────────────────────────
  Input:  model.tar.gz from Step 2
  Action: Registers model with approval status = PendingManualApproval
  Output: Model Package in SageMaker Model Registry
```

Every run is fully tracked with input/output lineage. You can retrigger
the pipeline automatically (e.g., nightly via EventBridge) to incorporate
new transaction data.

---

## Pre-Deploy Testing

**Run before every endpoint deployment:**

```bash
# Test with local models (free, instant)
python test_before_deploy.py --local

# Test with model downloaded from S3
python test_before_deploy.py --bucket YOUR_BUCKET --model-s3-key hybrid-recommender/model/model.tar.gz
```

**What it validates:**
1. `model.tar.gz` downloads and extracts correctly
2. `model_fn()` loads all required artifact keys
3. Known users get exactly 5 recommendations
4. Cold-start (unknown) users get popularity-based fallback
5. Empty `user_id` returns clean error (no exception)
6. JSON serialization roundtrip works
7. No duplicate products in recommendations

**Why this matters:** A SageMaker endpoint starts billing the moment it's created (~$0.06–$0.50/hr). Debugging a broken endpoint means destroying it, fixing the code, and waiting 10 minutes for recreation. This script catches 95% of bugs for free in under 60 seconds.

---

## Deployment Steps

### Local (No AWS)

```bash
python scripts/run_local.py
```

### AWS Full Deployment

```bash
# Step 1: Configure AWS credentials
aws configure
# Enter: Access Key ID, Secret Key, Region (ap-south-1), Output (json)

# Step 2: Create S3 bucket
aws s3 mb s3://YOUR_BUCKET-hybrid-recommender

# Step 3: Upload raw data
aws s3 cp data/ s3://YOUR_BUCKET/hybrid-recommender/data/ --recursive

# Step 4: Run SageMaker Pipeline (processes + trains + registers)
python pipeline.py \
    --bucket YOUR_BUCKET \
    --role   arn:aws:iam::123456789012:role/SageMakerExecutionRole \
    --run

# Step 5: Pre-deploy testing
python test_before_deploy.py \
    --bucket YOUR_BUCKET \
    --model-s3-key hybrid-recommender/model/model.tar.gz

# Step 6: Deploy endpoint (only after tests pass)
python deploy.py \
    --bucket YOUR_BUCKET \
    --role   arn:aws:iam::123456789012:role/SageMakerExecutionRole

# Step 7: Test the live endpoint
python test_endpoint.py --endpoint hybrid-recommender-endpoint --user U00001
python test_endpoint.py --endpoint hybrid-recommender-endpoint --batch

# Step 8: Clean up (important — stops billing)
python deploy.py --delete --endpoint hybrid-recommender-endpoint
```

### SageMaker IAM Role Setup

Your SageMaker execution role needs:
- `AmazonSageMakerFullAccess`
- `AmazonS3FullAccess` (or scoped to your bucket)

---

## API Gateway Integration

### Architecture

```
Client App
  │  GET https://API_ID.execute-api.ap-south-1.amazonaws.com/prod/recommend?user_id=U00001
  ▼
API Gateway (REST API)
  Resource: /recommend
  Method: GET
  Integration: Lambda Proxy
  ▼
Lambda Function (lambda_function.py)
  - Parse user_id from query params or request body
  - Validate format (must be U + 5 digits)
  - Invoke SageMaker endpoint via boto3
  - Return clean JSON response
  ▼
SageMaker Endpoint (hybrid-recommender-endpoint)
  - Load model from memory (warm container)
  - Compute hybrid scores
  - Return top 5 recommendations
```

### Setup Steps

1. **Create Lambda function**
   - Runtime: Python 3.11
   - Handler: `lambda_function.lambda_handler`
   - Paste code from `lambda_function.py`
   - Set env var: `ENDPOINT_NAME = hybrid-recommender-endpoint`
   - Timeout: 30 seconds
   - Memory: 256 MB

2. **IAM Policy for Lambda** (least privilege)
   ```json
   {
     "Effect": "Allow",
     "Action": "sagemaker:InvokeEndpoint",
     "Resource": "arn:aws:sagemaker:REGION:ACCOUNT:endpoint/hybrid-recommender-endpoint"
   }
   ```

3. **Create API Gateway**
   - Type: REST API
   - Resource: `/recommend`
   - Method: GET
   - Integration: Lambda Proxy → your function
   - Enable CORS
   - Deploy to stage: `prod`

4. **Test the API**
   ```bash
   curl "https://API_ID.execute-api.ap-south-1.amazonaws.com/prod/recommend?user_id=U00001"
   ```

### Example API Response

```json
{
  "user_id": "U00001",
  "cluster_id": 3,
  "count": 5,
  "recommendations": [
    {
      "product_id": "P0042",
      "product_name": "Samsung Galaxy S23",
      "category": "Electronics",
      "price": 79999,
      "brand": "Samsung",
      "score": 0.6821
    },
    ...
  ]
}
```

---

## Project Structure

```
hybrid-recommender/
│
├── data/
│   ├── generate_dataset.py     ← Creates users, products, transactions
│   ├── users.csv               ← Generated: 10,000 users
│   ├── products.csv            ← Generated: 500 products
│   ├── transactions.csv        ← Generated: ~120,000 transaction rows
│   └── user_features.csv       ← Generated: feature matrix
│
├── src/
│   ├── feature_engineering.py  ← RFM, category dist, region OHE, decay, boost
│   ├── train.py                ← KMeans + FP-Growth + Popularity training
│   └── inference.py            ← Hybrid ranking + SageMaker model_fn/predict_fn
│
├── scripts/
│   └── run_local.py            ← Full local pipeline (no AWS)
│
├── notebooks/
│   └── exploration.ipynb       ← Interactive analysis + visualizations
│
├── pipeline.py                 ← SageMaker Pipeline (Processing→Training→Register)
├── test_before_deploy.py       ← Pre-deployment validation
├── deploy.py                   ← SageMaker endpoint deployment
├── test_endpoint.py            ← Live endpoint testing via boto3
├── lambda_function.py          ← API Gateway → Lambda → SageMaker
├── requirements.txt            ← Python dependencies
└── README.md                   ← This file
```

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| Data Generation | Python, NumPy, Pandas |
| Feature Engineering | Pandas, NumPy, scikit-learn |
| KMeans Clustering | scikit-learn |
| Market Basket Analysis | mlxtend (FP-Growth) |
| Model Training | scikit-learn, mlxtend |
| ML Pipeline | AWS SageMaker Pipelines |
| Model Registry | SageMaker Model Registry |
| Model Serving | SageMaker Real-Time Endpoints |
| API Integration | AWS Lambda + API Gateway |
| Storage | Amazon S3 |
| SDK | boto3, sagemaker Python SDK |
| Cloud | AWS (ap-south-1 — Mumbai) |

---

## Future Improvements

| Improvement | Description | Complexity |
|-------------|-------------|------------|
| Collaborative Filtering | Add SVD/ALS for explicit rating signals | Medium |
| Deep Learning | Neural Collaborative Filtering (NCF) | High |
| Real-time features | Stream transactions via Kinesis for live decay | High |
| A/B Testing | SageMaker shadow deployments for model comparison | Medium |
| Auto-retraining | EventBridge trigger → pipeline on new data | Medium |
| Explainability | SHAP values for "why this recommendation" | Medium |
| Personalized emails | EventBridge + SES for weekly recommendation digest | Low |
| Multi-arm bandit | Explore/exploit for new product discovery | High |
| Vector similarity | Embed products/users in latent space (FAISS) | High |
| Monitoring | SageMaker Model Monitor for data drift alerts | Medium |

---

## Author Notes

This project is designed to be:
- **Runnable locally** without any AWS account
- **Deployable to AWS** with minimal configuration changes
- **Educational** with thorough inline comments explaining every decision
- **Production-realistic** without being over-engineered

All brand names used are for simulation purposes only.

---

*Built with ❤️ for the ML community. Star ⭐ if you found this useful!*
