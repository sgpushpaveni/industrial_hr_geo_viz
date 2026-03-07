"""
nlp_categorizer.py
------------------
NLP-based module to group NIC industry names into broad business categories
(e.g., Retail, Agriculture, Manufacturing, IT, Construction …).
Follows PEP-8 coding standards.
"""

import re
from typing import Dict, List

import pandas as pd

# ---------------------------------------------------------------------------
# Keyword-to-category mapping (order matters: first match wins)
# ---------------------------------------------------------------------------
CATEGORY_RULES: List[Dict] = [
    {
        "category": "Agriculture & Forestry",
        "keywords": [
            "crop", "cereal", "paddy", "rice", "wheat", "vegetable", "fruit",
            "livestock", "poultry", "animal husbandry", "fishing", "forestry",
            "hunting", "aquaculture", "dairy", "apiculture", "silkworm",
        ],
    },
    {
        "category": "Mining & Quarrying",
        "keywords": ["mining", "quarrying", "coal", "petroleum extraction", "crude oil", "ore"],
    },
    {
        "category": "Food & Beverage Manufacturing",
        "keywords": [
            "food", "beverage", "tobacco", "sugar", "bakery", "confectionery",
            "grain mill", "tea", "coffee", "edible oil", "meat processing",
        ],
    },
    {
        "category": "Textile & Apparel",
        "keywords": [
            "textile", "weaving", "spinning", "knitting", "apparel", "garment",
            "leather", "footwear", "dyeing", "yarn", "silk", "jute", "cotton",
        ],
    },
    {
        "category": "Wood, Paper & Printing",
        "keywords": [
            "wood", "paper", "printing", "publishing", "furniture", "plywood",
            "sawmill", "bamboo", "cane",
        ],
    },
    {
        "category": "Chemicals & Pharmaceuticals",
        "keywords": [
            "chemical", "pharmaceutical", "paint", "soap", "detergent",
            "fertilizer", "pesticide", "rubber", "plastic", "petroleum refin",
        ],
    },
    {
        "category": "Construction & Infrastructure",
        "keywords": [
            "construction", "building", "cement", "brick", "glass", "ceramic",
            "stone", "civil engineering", "road", "bridge",
        ],
    },
    {
        "category": "Metal & Machinery Manufacturing",
        "keywords": [
            "metal", "machinery", "equipment", "steel", "iron", "foundry",
            "fabrication", "welding", "tools", "instrument", "motor vehicle",
            "automobile", "ship", "aircraft", "bicycle",
        ],
    },
    {
        "category": "Electricity, Gas & Water",
        "keywords": ["electricity", "gas", "water supply", "steam", "sewage", "waste"],
    },
    {
        "category": "Wholesale & Retail Trade",
        "keywords": [
            "retail", "wholesale", "trade", "shop", "dealer", "commission agent",
            "repair", "sale of", "selling",
        ],
    },
    {
        "category": "Transport & Logistics",
        "keywords": [
            "transport", "freight", "warehouse", "cargo", "railway", "road transport",
            "water transport", "air transport", "postal", "courier", "storage",
        ],
    },
    {
        "category": "Hospitality & Tourism",
        "keywords": [
            "hotel", "restaurant", "accommodation", "catering", "tourism",
            "food service",
        ],
    },
    {
        "category": "IT & Telecommunications",
        "keywords": [
            "information technology", "software", "computer", "telecommunication",
            "broadcasting", "media", "publishing of books",
        ],
    },
    {
        "category": "Finance & Real Estate",
        "keywords": [
            "banking", "insurance", "financial", "real estate", "renting",
            "investment", "stock exchange",
        ],
    },
    {
        "category": "Education & Research",
        "keywords": [
            "education", "school", "college", "university", "research",
            "scientific", "laboratory",
        ],
    },
    {
        "category": "Health & Social Services",
        "keywords": [
            "health", "hospital", "medical", "nursing", "social work",
            "veterinary",
        ],
    },
    {
        "category": "Public Administration & Defense",
        "keywords": [
            "public administration", "defence", "compulsory social security",
            "government",
        ],
    },
    {
        "category": "Other Services",
        "keywords": [
            "other", "personal", "household", "repair of", "laundry",
            "beauty", "hairdressing",
        ],
    },
]


def categorize_industry(nic_name: str) -> str:
    """
    Map an NIC industry name string to a broad business category using
    keyword matching (case-insensitive).

    Parameters
    ----------
    nic_name : str
        The NIC Name field value from the census dataset.

    Returns
    -------
    str
        Broad business category label.
    """
    if not isinstance(nic_name, str):
        return "Uncategorized"
    text = nic_name.lower()
    for rule in CATEGORY_RULES:
        for kw in rule["keywords"]:
            if re.search(r"\b" + re.escape(kw) + r"\b", text):
                return rule["category"]
    return "Other Services"


def add_industry_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add an 'industry_category' column to the dataframe using NLP categorization.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe with 'nic_name' column.

    Returns
    -------
    pd.DataFrame
        Dataframe with new 'industry_category' column.
    """
    df = df.copy()
    df["industry_category"] = df["nic_name"].apply(categorize_industry)
    cat_counts = df["industry_category"].value_counts()
    print("[nlp_categorizer] Category distribution:")
    print(cat_counts.to_string())
    return df
