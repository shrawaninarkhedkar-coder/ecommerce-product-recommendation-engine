"""Synthetic e-commerce catalog and interaction event generator."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from recsys.config import EVENTS_CSV, ITEMS_CSV, RANDOM_SEED, ensure_dirs

CATALOG_BLUEPRINTS = {
    "Electronics": {
        "brands": ["VoltTech", "NovaCore", "ApexGear", "Lumix"],
        "templates": [
            ("Wireless Ergonomic Mouse", 34.99, "wireless mouse ergonomic usb-c bluetooth office productivity"),
            ("Mechanical Gaming Keyboard", 89.99, "mechanical keyboard rgb tactile switches gaming desk"),
            ("USB-C 8-in-1 Hub Adapter", 44.50, "usb-c hub hdmi ethernet laptop dock travel"),
            ("27-inch 4K IPS Monitor", 329.00, "4k monitor ips display usb-c office creator"),
            ("1080p Streaming Webcam", 59.00, "webcam hd streaming microphone video call"),
            ("20000mAh Fast Power Bank", 39.99, "power bank portable charger usb-c fast travel"),
            ("NVMe 1TB External SSD", 109.00, "external ssd storage nvme fast backup laptop"),
            ("Laptop Aluminum Stand", 29.99, "laptop stand ergonomic aluminum desk cooling"),
        ],
    },
    "Audio": {
        "brands": ["SonicWave", "AuraSound", "BassLab", "EchoPro"],
        "templates": [
            ("Active Noise Cancelling Headphones", 179.00, "anc headphones wireless bluetooth travel music"),
            ("True Wireless Sport Earbuds", 79.99, "earbuds wireless waterproof sport running"),
            ("Compact Bluetooth Speaker", 54.00, "bluetooth speaker portable waterproof outdoor music"),
            ("USB Condenser Studio Mic", 95.00, "microphone studio podcast usb streaming audio"),
            ("Soundbar 2.1 Home Theater", 199.00, "soundbar subwoofer tv home theater audio"),
            ("Hi-Fi DAC Headphone Amp", 129.00, "dac amplifier audiophile studio headphones"),
        ],
    },
    "Home & Kitchen": {
        "brands": ["BrewCraft", "HearthCo", "PureHome", "ChefLine"],
        "templates": [
            ("Barista Espresso Machine", 289.00, "espresso machine coffee maker barista kitchen"),
            ("Conical Burr Coffee Grinder", 74.99, "coffee grinder burr espresso pour over"),
            ("Single Origin Espresso Beans", 19.99, "coffee beans roast espresso morning kitchen"),
            ("Digital Air Fryer 5L", 99.00, "air fryer healthy cooking digital kitchen"),
            ("Ceramic Nonstick Skillet Set", 68.00, "skillet pan cookware ceramic kitchen"),
            ("HEPA Smart Air Purifier", 149.00, "air purifier hepa filter smart home bedroom"),
            ("Insulated Pour Over Kettle", 49.50, "kettle gooseneck coffee tea stainless"),
        ],
    },
    "Fitness": {
        "brands": ["PulseFit", "IronPeak", "FlexCore", "ZenMotion"],
        "templates": [
            ("Smart GPS Fitness Watch", 169.00, "fitness watch gps heart rate running tracker"),
            ("Non-Slip Eco Yoga Mat", 38.00, "yoga mat pilates stretching home workout"),
            ("Adjustable Dumbbell Pair", 145.00, "dumbbells strength training home gym weights"),
            ("Resistance Bands Pro Set", 24.99, "resistance bands workout mobility strength"),
            ("Percussion Massage Gun", 89.00, "massage gun recovery muscle fitness sport"),
            ("Insulated Steel Water Bottle", 26.00, "water bottle hydration gym running trail"),
        ],
    },
    "Footwear": {
        "brands": ["StrideX", "TrailBound", "UrbanStep", "AeroSole"],
        "templates": [
            ("Cloud Cushion Running Shoes", 119.00, "running shoes marathon cushioned breathable sport"),
            ("Waterproof Trail Sneakers", 134.00, "trail shoes waterproof hiking outdoor grip"),
            ("Minimalist Canvas Sneakers", 64.00, "casual sneakers canvas everyday streetwear"),
            ("Breathable Merino Running Socks", 18.99, "running socks merino cushioned athletic"),
            ("Recovery Arch Support Slides", 42.00, "slides sandals recovery comfort gym"),
        ],
    },
    "Fashion": {
        "brands": ["NorthThread", "CanvasClub", "MetroWear", "KnitCraft"],
        "templates": [
            ("Merino Wool Crewneck Sweater", 84.00, "sweater merino wool winter warm menswear"),
            ("Water-Resistant Commuter Jacket", 139.00, "jacket commuter waterproof windbreaker travel"),
            ("Stretch Chino Everyday Pants", 58.00, "chinos pants stretch casual office"),
            ("Organic Cotton Graphic Tee", 28.00, "t-shirt cotton casual everyday breathable"),
            ("Minimalist Travel Backpack 24L", 92.00, "backpack laptop travel commuter waterproof"),
        ],
    },
    "Beauty": {
        "brands": ["GlowLab", "Botanica", "DermaPure", "SilkMist"],
        "templates": [
            ("Hyaluronic Hydrating Serum", 32.00, "skincare serum hyaluronic hydrating face glow"),
            ("Daily SPF 50 Mineral Sunscreen", 24.00, "sunscreen spf skincare daily protection"),
            ("Vitamin C Brightening Cream", 36.00, "moisturizer vitamin c skincare face"),
            ("Gentle Foaming Facial Cleanser", 19.50, "cleanser skincare sensitive face wash"),
            ("Botanical Repair Hair Oil", 29.00, "hair oil repair shine botanical care"),
        ],
    },
    "Books": {
        "brands": ["TechPress", "PageTurner", "InsightPub", "CraftBooks"],
        "templates": [
            ("Designing Recommender Systems", 48.00, "machine learning recommender systems engineering book"),
            ("Practical Data Engineering", 44.00, "data pipelines analytics python book"),
            ("Minimalist Product Design", 34.00, "ux design product craft book"),
            ("Deep Work & Focus Playbook", 22.00, "productivity focus habits business book"),
            ("Artisanal Coffee Brewing Guide", 27.00, "coffee brewing barista recipes book"),
        ],
    },
}

# Cross-category affinity pairs for realistic cross-sell behavior
CROSS_CATEGORY_AFFINITIES = {
    "Electronics": ["Audio", "Books"],
    "Audio": ["Electronics", "Fitness"],
    "Home & Kitchen": ["Books", "Beauty"],
    "Fitness": ["Footwear", "Audio"],
    "Footwear": ["Fitness", "Fashion"],
    "Fashion": ["Footwear", "Beauty"],
    "Beauty": ["Fashion", "Home & Kitchen"],
    "Books": ["Home & Kitchen", "Electronics"],
}


def generate_catalog(n_variants_per_template: int = 5, seed: int = RANDOM_SEED) -> pd.DataFrame:
    """Create a realistic multi-category e-commerce product catalog."""
    rng = np.random.default_rng(seed)
    rows = []
    idx = 1

    variants = ["Essential", "Pro", "Lite", "Studio", "2026 Edition"]
    for category, spec in CATALOG_BLUEPRINTS.items():
        brands = spec["brands"]
        for base_title, base_price, base_tags in spec["templates"]:
            for v in range(n_variants_per_template):
                brand = brands[(idx + v) % len(brands)]
                edition = variants[v % len(variants)]
                price_mult = 0.85 + 0.12 * v + float(rng.uniform(-0.04, 0.04))
                price = round(max(9.99, base_price * price_mult), 2)
                title = f"{brand} {base_title} ({edition})"
                desc_text = (
                    f"{title} in {category}. Crafted by {brand} for durability and everyday performance. "
                    f"Features: {base_tags.replace(' ', ', ')}."
                )
                rows.append(
                    {
                        "item_id": f"ITEM_{idx:04d}",
                        "title": title,
                        "category": category,
                        "brand": brand,
                        "price": price,
                        "desc_text": desc_text,
                        "tags": f"{base_tags} {category.lower()} {brand.lower()} {edition.lower()}",
                    }
                )
                idx += 1

    return pd.DataFrame(rows)


def generate_events(
    items_df: pd.DataFrame,
    n_users: int = 320,
    n_days: int = 30,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate realistic session-based user interaction logs over `n_days`."""
    rng = np.random.default_rng(seed)
    categories = sorted(items_df["category"].unique().tolist())

    cat_items = {
        cat: items_df[items_df["category"] == cat]["item_id"].tolist()
        for cat in categories
    }
    item_price = dict(zip(items_df["item_id"], items_df["price"]))

    # Hold out ~8% of items as newer/cold-start items appearing only in the late window
    all_item_ids = items_df["item_id"].tolist()
    cold_items = set(rng.choice(all_item_ids, size=max(10, int(0.08 * len(all_item_ids))), replace=False))
    warm_cat_items = {
        cat: [iid for iid in iids if iid not in cold_items] or iids
        for cat, iids in cat_items.items()
    }

    # Popularity weights within each category (power-law skew)
    cat_weights = {}
    for cat, iids in warm_cat_items.items():
        ranks = np.arange(1, len(iids) + 1, dtype=float)
        w = 1.0 / np.power(ranks, 0.75)
        cat_weights[cat] = w / w.sum()

    end_time = datetime(2026, 12, 28, 20, 0, 0)
    start_time = end_time - timedelta(days=n_days)

    events = []
    # Leave last 15 users as sparse/cold-start (appearing only near the end)
    for u_idx in range(1, n_users + 1):
        user_id = f"U_{u_idx:04d}"
        primary_cat = categories[int(rng.integers(0, len(categories)))]
        secondary_cats = CROSS_CATEGORY_AFFINITIES.get(primary_cat, [primary_cat])
        price_pref = float(rng.uniform(35.0, 220.0))

        is_cold_user = u_idx > (n_users - 15)
        n_sessions = int(rng.integers(1, 3)) if is_cold_user else int(rng.integers(5, 16))

        for _ in range(n_sessions):
            if is_cold_user:
                day_offset = float(rng.uniform(n_days * 0.85, n_days - 0.05))
            else:
                day_offset = float(rng.uniform(0.0, n_days - 0.02))

            session_ts = start_time + timedelta(days=day_offset)
            session_len = int(rng.integers(2, 7))

            # Pick items in this session from primary + cross-sell categories
            for step in range(session_len):
                use_primary = rng.random() < 0.72
                chosen_cat = primary_cat if use_primary else str(rng.choice(secondary_cats))
                pool = cat_items[chosen_cat] if day_offset > n_days * 0.8 else warm_cat_items[chosen_cat]

                if pool is warm_cat_items[chosen_cat]:
                    probs = cat_weights[chosen_cat]
                    iid = str(rng.choice(pool, p=probs))
                else:
                    iid = str(rng.choice(pool))

                ts = session_ts + timedelta(minutes=step * int(rng.integers(1, 8)))
                events.append((user_id, iid, "view", ts))

                # Probability of cart/purchase depends on primary category match & price proximity
                price_ratio = abs(item_price[iid] - price_pref) / max(price_pref, 1.0)
                cart_prob = 0.28 if use_primary else 0.14
                if price_ratio < 0.5:
                    cart_prob += 0.08

                if rng.random() < cart_prob:
                    cart_ts = ts + timedelta(minutes=int(rng.integers(1, 5)))
                    events.append((user_id, iid, "cart", cart_ts))

                    if rng.random() < 0.52:
                        purch_ts = cart_ts + timedelta(minutes=int(rng.integers(1, 10)))
                        events.append((user_id, iid, "purchase", purch_ts))

    df = pd.DataFrame(events, columns=["user_id", "item_id", "event", "ts"])
    df["ts"] = pd.to_datetime(df["ts"])
    df.sort_values("ts", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def generate_and_save_sample_data(
    items_path: Path = ITEMS_CSV,
    events_path: Path = EVENTS_CSV,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate and persist sample items.csv and events.csv."""
    ensure_dirs()
    items_df = generate_catalog(seed=seed)
    events_df = generate_events(items_df, seed=seed)
    items_df.to_csv(items_path, index=False)
    events_df.to_csv(events_path, index=False)
    return items_df, events_df
