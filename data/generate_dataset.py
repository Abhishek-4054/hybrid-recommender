"""
generate_dataset.py
====================
Generates realistic synthetic dataset:
  - 10,000 Users with demographics
  - 500 Products across 5 categories with real brand names
  - 50,000 Invoices (multi-product) with seasonal, income, region biases

Run:
    python data/generate_dataset.py
Outputs:
    data/users.csv
    data/products.csv
    data/transactions.csv
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta
import os

# ─── Reproducibility ────────────────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ─── Constants ───────────────────────────────────────────────────────────────
NUM_USERS        = 10_000
NUM_PRODUCTS     = 500
NUM_INVOICES     = 50_000
START_DATE       = datetime(2022, 1, 1)
END_DATE         = datetime(2024, 12, 31)

# ─── Product Catalog ─────────────────────────────────────────────────────────
# Each entry: (name, category, min_price, max_price)
PRODUCT_CATALOG = {
    "Electronics": [
        ("Apple iPhone 14 128GB", 79999, 89999),
        ("Apple iPhone 13 128GB", 59999, 69999),
        ("Samsung Galaxy S23", 74999, 84999),
        ("Samsung Galaxy A54", 37999, 42999),
        ("OnePlus 11 5G", 56999, 61999),
        ("OnePlus Nord CE 3", 24999, 28999),
        ("Sony WH-1000XM5 Headphones", 26990, 29990),
        ("Sony WF-1000XM4 Earbuds", 17990, 19990),
        ("Dell Inspiron 15 Laptop", 54990, 62990),
        ("Dell XPS 13 Laptop", 98990, 119990),
        ("HP Pavilion 15 Laptop", 48990, 57990),
        ("HP LaserJet Pro Printer", 14990, 18990),
        ("LG 55-inch 4K Smart TV", 52990, 59990),
        ("LG 43-inch Full HD TV", 29990, 34990),
        ("Samsung 65-inch QLED TV", 89990, 109990),
        ("boAt Airdopes 141 TWS", 1299, 1799),
        ("boAt Rockerz 255 Pro", 1499, 1999),
        ("Realme Buds Air 3", 2999, 3499),
        ("JBL Flip 6 Speaker", 8999, 10999),
        ("Bose QuietComfort 45", 24999, 27999),
        ("Apple Watch Series 8", 41900, 45900),
        ("Fitbit Versa 4", 19999, 22999),
        ("Canon EOS 1500D Camera", 33990, 38990),
        ("GoPro Hero 11", 36490, 41990),
        ("Mi 43-inch Android TV", 22999, 26999),
        ("Xiaomi 12 Pro", 62999, 69999),
        ("Oppo Reno 8", 28999, 33999),
        ("Vivo V25 Pro", 34999, 39999),
        ("Asus ROG Phone 6", 69999, 79999),
        ("Logitech MX Master 3 Mouse", 8995, 10995),
        ("Keychron K2 Keyboard", 7499, 8999),
        ("SanDisk 1TB SSD", 7999, 9499),
        ("Seagate 2TB HDD", 4999, 5999),
        ("TP-Link Wi-Fi Router", 3499, 4999),
        ("D-Link Smart Router", 2999, 3999),
        ("Anker 65W GaN Charger", 2499, 2999),
        ("Mi 20000mAh Power Bank", 1799, 2299),
        ("Redmi Note 12 Pro", 22999, 26999),
        ("iQOO Neo 7", 29999, 33999),
        ("Noise ColorFit Pro 4", 3499, 3999),
    ],
    "Grocery": [
        ("Amul Taaza Milk 1L", 60, 70),
        ("Amul Butter 500g", 240, 260),
        ("Amul Gold Milk 1L", 68, 75),
        ("Tata Salt 1kg", 24, 28),
        ("Tata Tea Premium 500g", 200, 220),
        ("Aashirvaad Atta 5kg", 265, 285),
        ("Aashirvaad Atta 10kg", 510, 540),
        ("Fortune Sunflower Oil 5L", 620, 680),
        ("Saffola Gold Oil 5L", 780, 850),
        ("Maggi 2-Minute Noodles 12-pack", 145, 160),
        ("Maggi Masala Noodles 70g", 14, 16),
        ("Parle-G Biscuits 800g", 85, 100),
        ("Britannia Good Day 1kg", 115, 130),
        ("Nestle KitKat 12-pack", 180, 200),
        ("Cadbury Dairy Milk 160g", 90, 100),
        ("Haldiram's Bhujia 1kg", 280, 320),
        ("Too Yumm Veggie Sticks", 120, 140),
        ("Lays Classic Chips 26g", 20, 25),
        ("Pringles Original 110g", 100, 115),
        ("Bournvita 500g", 265, 285),
        ("Horlicks 500g", 280, 300),
        ("Complan Chocolate 500g", 320, 350),
        ("Tropicana Orange Juice 1L", 135, 150),
        ("Real Fruit Juice 1L", 120, 135),
        ("Paperboat Aam Panna 200ml", 30, 35),
        ("Dettol Soap 3-pack", 95, 110),
        ("Lifebuoy Soap 4-pack", 80, 95),
        ("Surf Excel 2kg", 350, 380),
        ("Ariel Matic 2kg", 395, 425),
        ("Vim Dishwash Liquid 750ml", 145, 165),
        ("Colgate Total 200g", 110, 125),
        ("Oral-B Toothpaste 200g", 120, 135),
        ("Head & Shoulders 400ml", 290, 320),
        ("Dove Shampoo 400ml", 270, 300),
        ("Pantene 400ml Shampoo", 260, 295),
        ("Rin Detergent Bar 250g", 25, 30),
        ("Ujala Fabric Whitener 250ml", 45, 55),
        ("Himalaya Face Wash 100ml", 110, 125),
        ("Nivea Cream 200ml", 190, 215),
        ("Vaseline Lotion 400ml", 195, 220),
    ],
    "Fashion": [
        ("Nike Air Max 270 Shoes", 9999, 12999),
        ("Nike Revolution 6 Running Shoes", 4995, 5995),
        ("Adidas Ultraboost 22 Shoes", 14999, 17999),
        ("Adidas Running T-shirt", 1499, 1999),
        ("Puma Sports Jacket", 3499, 4499),
        ("Puma Training Shorts", 1299, 1699),
        ("Levi's 511 Slim Fit Jeans", 3299, 3999),
        ("Levi's 501 Original Jeans", 3999, 4799),
        ("H&M Casual Linen Shirt", 999, 1499),
        ("H&M Slim Fit Chinos", 1799, 2299),
        ("Allen Solly Formal Shirt", 1799, 2299),
        ("Allen Solly Trousers", 1999, 2499),
        ("Van Heusen Formal Shirt", 1899, 2399),
        ("Arrow Formal Trouser", 2299, 2799),
        ("Peter England Shirt", 1599, 2099),
        ("Zara Floral Dress", 2990, 3990),
        ("Zara Bomber Jacket", 3990, 5490),
        ("Mango Wrap Dress", 2990, 3990),
        ("Fabindia Kurta Set", 2499, 3499),
        ("W Women Kurta", 1499, 1999),
        ("Biba Ethnic Suit", 2199, 2999),
        ("Skechers Go Walk 6", 4999, 5999),
        ("Woodland Casual Shoes", 3799, 4799),
        ("Red Tape Oxford Shoes", 2799, 3499),
        ("Wildcraft Backpack 40L", 2499, 2999),
        ("Skybags Trolley Bag", 3499, 4499),
        ("American Tourister Backpack", 2999, 3799),
        ("Fossil Gen 5 Watch", 14995, 17995),
        ("Titan Edge Watch", 7995, 10995),
        ("Casio G-Shock Watch", 5995, 7995),
        ("Ray-Ban Aviator Sunglasses", 5990, 7990),
        ("Fastrack Polarized Sunglasses", 1999, 2499),
        ("Pepe Jeans Casual Shirt", 1699, 2199),
        ("Spykar Slim Fit Jeans", 2299, 2799),
        ("UCB Polo T-shirt", 1499, 1899),
        ("Tommy Hilfiger Polo", 2999, 3799),
        ("Calvin Klein Jeans", 4999, 5999),
        ("Levis Graphic Tee", 1799, 2199),
        ("Reebok Classic Sneakers", 4999, 5999),
        ("Under Armour T-shirt", 1999, 2499),
    ],
    "Healthcare": [
        ("Himalaya Ashwagandha Tablets 60ct", 299, 349),
        ("Himalaya Neem Face Wash 150ml", 165, 185),
        ("Dabur Chyawanprash 1kg", 369, 409),
        ("Dabur Honey 1kg", 395, 445),
        ("Dabur Amla Hair Oil 200ml", 130, 150),
        ("MuscleBlaze Whey Protein 1kg", 2499, 2799),
        ("MuscleBlaze Creatine 250g", 599, 699),
        ("Optimum Nutrition Gold Whey 2.27kg", 5999, 6799),
        ("HealthKart HK Vitals Omega 3", 799, 899),
        ("TrueBasics Multivitamin", 1199, 1399),
        ("Dettol Hand Sanitizer 500ml", 199, 229),
        ("Lifebuoy Hand Sanitizer 500ml", 179, 209),
        ("Omron Digital Thermometer", 599, 699),
        ("Dr. Trust Blood Pressure Monitor", 2499, 2999),
        ("Omron Blood Pressure Monitor", 2999, 3499),
        ("Accu-Chek Glucometer Kit", 2499, 2999),
        ("Durex Condoms 10-pack", 299, 349),
        ("Mankind Manforce Condoms 10-pack", 199, 239),
        ("Whisper Sanitary Pads 30ct", 219, 249),
        ("Stayfree Dry Max 30ct", 199, 229),
        ("Volini Pain Relief Gel 50g", 199, 229),
        ("Moov Pain Relief Cream 100g", 179, 209),
        ("Revital H Capsules 60ct", 799, 899),
        ("Centrum Men Multivitamin 30ct", 599, 699),
        ("Neurobion Forte 60ct", 299, 349),
        ("Pudinhara Liquid 30ml", 149, 179),
        ("Hajmola Tablets 120ct", 129, 149),
        ("ENO Fruit Salt 100g", 129, 149),
        ("Vicks VapoRub 50ml", 149, 169),
        ("Strepsils Lozenges 36ct", 179, 199),
        ("Betadine Antiseptic 100ml", 139, 159),
        ("Band-Aid 30ct", 149, 169),
        ("Cotton Bandage Roll 5m", 79, 99),
        ("Patanjali Cow Ghee 1L", 699, 799),
        ("Baidyanath Shilajit Capsules 20ct", 449, 499),
        ("Dr. Morepen Pulse Oximeter", 999, 1199),
        ("Welspun Yoga Mat", 799, 999),
        ("Cosco Dumbbell Set 10kg", 1299, 1599),
        ("Nivia Medicine Ball 2kg", 699, 799),
        ("Everlast Boxing Gloves", 1299, 1499),
    ],
    "Home & Kitchen": [
        ("Prestige Deluxe Plus Pressure Cooker 5L", 2299, 2699),
        ("Hawkins Contura 5L Pressure Cooker", 2799, 3199),
        ("Philips HL7756 Mixer Grinder 750W", 3499, 3999),
        ("Bajaj Rex Mixer Grinder 500W", 2199, 2599),
        ("Pigeon by Stovekraft Mixer Grinder", 2499, 2899),
        ("IKEA LINNMON Study Table", 5999, 6999),
        ("IKEA KALLAX Shelf Unit", 8999, 10999),
        ("Urban Ladder Engineered Wood Table", 9999, 12999),
        ("Nilkamal Plastic Chair Set of 4", 3499, 3999),
        ("Godrej Interio Almirah 3-door", 18999, 22999),
        ("Milton Thermosteel Flask 1L", 1099, 1299),
        ("Milton Electra Casserole Set", 1499, 1799),
        ("Cello Water Bottle 1L Set of 3", 599, 699),
        ("Borosil Vision Glass Set of 6", 599, 699),
        ("La Opala Diva Dinner Set 27pc", 2499, 2999),
        ("Prestige Omega Deluxe Non-stick Pan", 1299, 1599),
        ("Teflon TTF Non-stick Kadai", 1199, 1499),
        ("WonderChef Granite Cookware Set", 3499, 4299),
        ("Stovekraft Pigeon Induction Cooktop", 2499, 2999),
        ("Usha IC3616 Induction Cooktop", 1999, 2499),
        ("Morphy Richards Juicer Mixer", 3299, 3799),
        ("Preethi Zodiac Mixer Grinder", 5499, 6499),
        ("Kent Grand Plus RO Purifier", 14999, 17999),
        ("Aquaguard Marvel RO Purifier", 13999, 16499),
        ("Havells Instanio Water Heater 1L", 3299, 3799),
        ("Bajaj Majesty Water Heater 15L", 6499, 7499),
        ("Orient Aeroslim Fan 1200mm", 3299, 3799),
        ("Havells Efficiencia Ceiling Fan", 2999, 3499),
        ("Usha Striker Wall Fan", 2299, 2799),
        ("Crompton Anti-Dust Ceiling Fan", 2499, 2999),
        ("Lifelong 5-in-1 Air Fryer", 4999, 5999),
        ("Instant Pot Duo 5.7L", 8999, 10999),
        ("Butterfly Rapid Electric Kettle 1.5L", 1299, 1599),
        ("Kent Electric Kettle 1.5L", 1499, 1799),
        ("Bajaj ATX 7 Toaster", 2499, 2999),
        ("Philips Daily Collection Toaster", 2799, 3299),
        ("Black+Decker Iron 2000W", 2499, 2999),
        ("Philips Dry Iron 1100W", 1299, 1599),
        ("Eureka Forbes Vaccum Cleaner", 8999, 10999),
        ("Dyson V8 Cordless Vaccum", 34999, 39999),
    ],
}

# ─── Indian Geography ─────────────────────────────────────────────────────────
REGION_STATES = {
    "North": ["Uttar Pradesh", "Punjab", "Haryana", "Delhi", "Uttarakhand", "Himachal Pradesh", "Rajasthan"],
    "South": ["Tamil Nadu", "Karnataka", "Kerala", "Andhra Pradesh", "Telangana"],
    "East":  ["West Bengal", "Odisha", "Bihar", "Assam", "Jharkhand"],
    "West":  ["Maharashtra", "Gujarat", "Goa", "Madhya Pradesh", "Chhattisgarh"],
}

STATE_CITIES = {
    "Uttar Pradesh":    ["Lucknow", "Kanpur", "Varanasi", "Agra", "Meerut"],
    "Punjab":           ["Amritsar", "Ludhiana", "Chandigarh", "Jalandhar"],
    "Haryana":          ["Gurgaon", "Faridabad", "Rohtak", "Panipat"],
    "Delhi":            ["New Delhi", "Dwarka", "Rohini", "Janakpuri"],
    "Uttarakhand":      ["Dehradun", "Haridwar", "Nainital", "Rishikesh"],
    "Himachal Pradesh": ["Shimla", "Manali", "Dharamshala"],
    "Rajasthan":        ["Jaipur", "Jodhpur", "Udaipur", "Ajmer"],
    "Tamil Nadu":       ["Chennai", "Coimbatore", "Madurai", "Salem"],
    "Karnataka":        ["Bengaluru", "Mysuru", "Mangaluru", "Hubli"],
    "Kerala":           ["Kochi", "Thiruvananthapuram", "Kozhikode", "Thrissur"],
    "Andhra Pradesh":   ["Visakhapatnam", "Vijayawada", "Guntur"],
    "Telangana":        ["Hyderabad", "Warangal", "Nizamabad"],
    "West Bengal":      ["Kolkata", "Howrah", "Durgapur", "Siliguri"],
    "Odisha":           ["Bhubaneswar", "Cuttack", "Rourkela"],
    "Bihar":            ["Patna", "Gaya", "Bhagalpur"],
    "Assam":            ["Guwahati", "Dibrugarh", "Silchar"],
    "Jharkhand":        ["Ranchi", "Jamshedpur", "Dhanbad"],
    "Maharashtra":      ["Mumbai", "Pune", "Nagpur", "Nashik", "Aurangabad"],
    "Gujarat":          ["Ahmedabad", "Surat", "Vadodara", "Rajkot"],
    "Goa":              ["Panaji", "Margao", "Vasco da Gama"],
    "Madhya Pradesh":   ["Bhopal", "Indore", "Gwalior", "Jabalpur"],
    "Chhattisgarh":     ["Raipur", "Bhilai", "Bilaspur"],
}

# Region → preferred categories (weighted)
REGION_CATEGORY_BIAS = {
    "North":  {"Electronics": 0.25, "Grocery": 0.30, "Fashion": 0.25, "Healthcare": 0.10, "Home & Kitchen": 0.10},
    "South":  {"Electronics": 0.30, "Grocery": 0.25, "Fashion": 0.15, "Healthcare": 0.15, "Home & Kitchen": 0.15},
    "East":   {"Electronics": 0.15, "Grocery": 0.35, "Fashion": 0.20, "Healthcare": 0.15, "Home & Kitchen": 0.15},
    "West":   {"Electronics": 0.25, "Grocery": 0.25, "Fashion": 0.20, "Healthcare": 0.10, "Home & Kitchen": 0.20},
}

# Income level → spend multiplier
INCOME_SPEND = {"Low": 1.0, "Medium": 2.0, "High": 4.0}

# Seasonal bias by month: which categories get a lift
SEASONAL_BIAS = {
    1:  {"Electronics": 1.2, "Grocery": 1.1},           # Jan: post-New Year deals
    2:  {"Fashion": 1.3, "Healthcare": 1.1},             # Feb: Valentine's
    3:  {"Fashion": 1.2, "Home & Kitchen": 1.1},         # Mar: Holi
    4:  {"Grocery": 1.1, "Home & Kitchen": 1.1},         # Apr: summer prep
    5:  {"Healthcare": 1.2, "Electronics": 1.1},         # May: summer heat
    6:  {"Grocery": 1.1, "Home & Kitchen": 1.0},         # Jun: normal
    7:  {"Grocery": 1.1, "Fashion": 1.1},                # Jul: Monsoon fashion
    8:  {"Electronics": 1.1, "Fashion": 1.2},            # Aug: Independence Day sales
    9:  {"Home & Kitchen": 1.1, "Grocery": 1.1},         # Sep: Navratri prep
    10: {"Electronics": 1.5, "Fashion": 1.3, "Home & Kitchen": 1.3},  # Oct: Diwali
    11: {"Electronics": 1.4, "Fashion": 1.2, "Grocery": 1.2},        # Nov: post-Diwali/BF
    12: {"Electronics": 1.3, "Fashion": 1.3, "Grocery": 1.2},        # Dec: Christmas/NY
}


def generate_products() -> pd.DataFrame:
    """
    Build product master from catalog.
    Each category gets proportional share of 500 products.
    Prices are realistic per category with small random variation.
    """
    records = []
    pid = 1
    per_cat = NUM_PRODUCTS // len(PRODUCT_CATALOG)  # 100 per category

    for category, items in PRODUCT_CATALOG.items():
        # Cycle through items to reach per_cat count
        for i in range(per_cat):
            name, min_p, max_p = items[i % len(items)]
            # Add slight price variation for repeated items
            variation = 1.0 + (i // len(items)) * 0.05
            price = round(random.uniform(min_p, max_p) * variation, 2)
            records.append({
                "product_id":   f"P{pid:04d}",
                "product_name": name if i < len(items) else f"{name} (Variant {i//len(items)+1})",
                "category":     category,
                "price":        price,
                "brand":        name.split()[0],  # First word as brand
            })
            pid += 1

    df = pd.DataFrame(records)
    print(f"[Products] Generated {len(df)} products across {df['category'].nunique()} categories")
    return df


def generate_users() -> pd.DataFrame:
    """
    Create 10,000 users with realistic Indian demographics.
    Each user has a preferred category influenced by income level.
    """
    records = []
    income_levels  = ["Low", "Medium", "High"]
    income_weights = [0.35, 0.45, 0.20]  # Realistic distribution
    categories     = list(PRODUCT_CATALOG.keys())

    for uid in range(1, NUM_USERS + 1):
        region = random.choice(list(REGION_STATES.keys()))
        state  = random.choice(REGION_STATES[region])
        city   = random.choice(STATE_CITIES[state])
        income = random.choices(income_levels, weights=income_weights)[0]

        # High income users lean toward Electronics/Fashion
        if income == "High":
            cat_weights = [0.35, 0.15, 0.25, 0.10, 0.15]
        elif income == "Medium":
            cat_weights = [0.25, 0.30, 0.20, 0.12, 0.13]
        else:
            cat_weights = [0.10, 0.45, 0.15, 0.15, 0.15]

        pref_cat = random.choices(categories, weights=cat_weights)[0]

        # Signup: users joined over last 3 years
        signup = START_DATE + timedelta(days=random.randint(0, 1000))

        records.append({
            "user_id":            f"U{uid:05d}",
            "region":             region,
            "state":              state,
            "city":               city,
            "income_level":       income,
            "preferred_category": pref_cat,
            "signup_date":        signup.strftime("%Y-%m-%d"),
            "age":                random.randint(18, 65),
            "gender":             random.choice(["M", "F", "Other"]),
        })

    df = pd.DataFrame(records)
    print(f"[Users] Generated {len(df)} users | Regions: {df['region'].value_counts().to_dict()}")
    return df


def generate_transactions(users_df: pd.DataFrame, products_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate 50,000 invoices. Each invoice has 1-5 line items.
    Purchase probabilities are biased by:
      - Season/month
      - User income level (quantity)
      - User region (category)
      - User preferred category
    """
    records = []
    transaction_id = 1

    # Pre-build category→products lookup for speed
    cat_products = {cat: products_df[products_df["category"] == cat] for cat in products_df["category"].unique()}
    payment_types = ["Credit Card", "Debit Card", "UPI", "Net Banking", "Cash on Delivery"]
    payment_weights = [0.25, 0.20, 0.35, 0.10, 0.10]

    user_list = users_df.to_dict("records")

    for inv_id in range(1, NUM_INVOICES + 1):
        user = random.choice(user_list)

        # Random purchase date
        days_range = (END_DATE - START_DATE).days
        purchase_dt = START_DATE + timedelta(days=random.randint(0, days_range))
        month = purchase_dt.month

        # Items per invoice: income influences basket size
        max_items = {"Low": 2, "Medium": 3, "High": 5}[user["income_level"]]
        num_items = random.randint(1, max_items)

        # Pick categories for this invoice (region + seasonal bias)
        season = SEASONAL_BIAS.get(month, {})
        region_bias = REGION_CATEGORY_BIAS[user["region"]]

        for _ in range(num_items):
            # Combined category probability
            cats = list(region_bias.keys())
            weights = []
            for c in cats:
                w = region_bias[c]
                # Apply seasonal boost
                if c in season:
                    w *= season[c]
                # Extra boost for preferred category
                if c == user["preferred_category"]:
                    w *= 1.5
                weights.append(w)

            total_w = sum(weights)
            weights = [w / total_w for w in weights]
            chosen_cat = random.choices(cats, weights=weights)[0]

            # Pick a product from that category
            prod_pool = cat_products[chosen_cat]
            product = prod_pool.sample(1).iloc[0]

            # Quantity: income-based
            qty_max = {"Low": 1, "Medium": 2, "High": 4}[user["income_level"]]
            quantity = random.randint(1, qty_max)

            # Small price variation (discount / surge)
            price_variation = random.uniform(0.95, 1.05)
            unit_price = round(product["price"] * price_variation, 2)
            total_price = round(unit_price * quantity, 2)

            records.append({
                "transaction_id":  f"T{transaction_id:07d}",
                "invoice_id":      f"INV{inv_id:06d}",
                "user_id":         user["user_id"],
                "product_id":      product["product_id"],
                "product_name":    product["product_name"],
                "category":        product["category"],
                "quantity":        quantity,
                "unit_price":      unit_price,
                "total_price":     total_price,
                "purchase_date":   purchase_dt.strftime("%Y-%m-%d"),
                "purchase_month":  month,
                "payment_type":    random.choices(payment_types, weights=payment_weights)[0],
            })
            transaction_id += 1

    df = pd.DataFrame(records)
    print(f"[Transactions] Generated {len(df)} transaction lines from {NUM_INVOICES} invoices")
    print(f"  Category distribution:\n{df['category'].value_counts()}")
    return df


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    print("=" * 60)
    print("  Hybrid Recommender — Dataset Generator")
    print("=" * 60)

    products_df = generate_products()
    users_df    = generate_users()
    txn_df      = generate_transactions(users_df, products_df)

    products_df.to_csv("data/products.csv", index=False)
    users_df.to_csv("data/users.csv",       index=False)
    txn_df.to_csv("data/transactions.csv",  index=False)

    print("\n[✓] Saved:")
    print("    data/products.csv")
    print("    data/users.csv")
    print("    data/transactions.csv")
    print(f"\nTotal transaction rows: {len(txn_df):,}")
    print(f"Avg basket size: {len(txn_df)/NUM_INVOICES:.2f} items/invoice")
