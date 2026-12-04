import pandas as pd
from rapidfuzz import fuzz

# Load scraped dataset
INPUT_FILE = "mubasher_articles_clean.csv"
OUTPUT_FILE = "mubasher_articles_thesis_ready.csv"

df = pd.read_csv(INPUT_FILE)
print(f"Initial raw articles loaded: {len(df)}")

# ---------------------------------------------------------
# 1. POINT-IN-TIME INDEX MEMBERSHIP FILTER
# Define dates when tickers were officially in EGX30 (Example ranges)
# ---------------------------------------------------------
# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Example active windows (Adjust/expand according to your thesis scope)
# Ticker: (Start_Date, End_Date)
EGX30_MEMBERSHIP = {
    "COMI": ("2021-01-01", "2026-12-31"),
    "HRHO": ("2021-01-01", "2026-12-31"),
    "TMGH": ("2021-01-01", "2026-12-31"),
    "SWDY": ("2021-01-01", "2026-12-31"),
    "ETEL": ("2021-01-01", "2026-12-31"),
}

def is_in_egx30(row):
    ticker = row["ticker"]
    pub_date = row["date"]
    
    if ticker in EGX30_MEMBERSHIP:
        start_date, end_date = EGX30_MEMBERSHIP[ticker]
        return pd.to_datetime(start_date) <= pub_date <= pd.to_datetime(end_date)
    return False

# Filter by index membership
df = df[df.apply(is_in_egx30, axis=1)].reset_index(drop=True)
print(f"Articles after Point-in-Time EGX30 filtering: {len(df)}")

# ---------------------------------------------------------
# 2. FUZZY DEDUPLICATION (Syndicated News Removal)
# Drops articles for the same ticker with >85% similar titles
# ---------------------------------------------------------
def remove_fuzzy_duplicates(dataframe, similarity_threshold=85):
    keep_indices = []
    
    # Process ticker by ticker to save compute time
    for ticker, group in dataframe.groupby("ticker"):
        titles = group["title"].tolist()
        indices = group.index.tolist()
        
        dropped = set()
        for i in range(len(titles)):
            if i in dropped:
                continue
            keep_indices.append(indices[i])
            
            for j in range(i + 1, len(titles)):
                if j in dropped:
                    continue
                # Calculate Levenshtein token similarity
                sim = fuzz.token_set_ratio(titles[i], titles[j])
                if sim >= similarity_threshold:
                    dropped.add(j)
                    
    return dataframe.loc[keep_indices].sort_values("date").reset_index(drop=True)

df_clean = remove_fuzzy_duplicates(df, similarity_threshold=85)
print(f"Final clean articles after fuzzy deduplication: {len(df_clean)}")

# Save final dataset
df_clean.to_csv(OUTPUT_FILE, index=False)
print(f"Saved thesis-ready dataset -> {OUTPUT_FILE}")import pandas as pd
from rapidfuzz import fuzz

# Load scraped dataset
INPUT_FILE = "mubasher_articles_clean.csv"
OUTPUT_FILE = "mubasher_articles_thesis_ready.csv"

df = pd.read_csv(INPUT_FILE)
print(f"Initial raw articles loaded: {len(df)}")

# ---------------------------------------------------------
# 1. POINT-IN-TIME INDEX MEMBERSHIP FILTER
# Define dates when tickers were officially in EGX30 (Example ranges)
# ---------------------------------------------------------
# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Example active windows (Adjust/expand according to your thesis scope)
# Ticker: (Start_Date, End_Date)
EGX30_MEMBERSHIP = {
    "COMI": ("2021-01-01", "2026-12-31"),
    "HRHO": ("2021-01-01", "2026-12-31"),
    "TMGH": ("2021-01-01", "2026-12-31"),
    "SWDY": ("2021-01-01", "2026-12-31"),
    "ETEL": ("2021-01-01", "2026-12-31"),
}

def is_in_egx30(row):
    ticker = row["ticker"]
    pub_date = row["date"]
    
    if ticker in EGX30_MEMBERSHIP:
        start_date, end_date = EGX30_MEMBERSHIP[ticker]
        return pd.to_datetime(start_date) <= pub_date <= pd.to_datetime(end_date)
    return False

# Filter by index membership
df = df[df.apply(is_in_egx30, axis=1)].reset_index(drop=True)
print(f"Articles after Point-in-Time EGX30 filtering: {len(df)}")

# ---------------------------------------------------------
# 2. FUZZY DEDUPLICATION (Syndicated News Removal)
# Drops articles for the same ticker with >85% similar titles
# ---------------------------------------------------------
def remove_fuzzy_duplicates(dataframe, similarity_threshold=85):
    keep_indices = []
    
    # Process ticker by ticker to save compute time
    for ticker, group in dataframe.groupby("ticker"):
        titles = group["title"].tolist()
        indices = group.index.tolist()
        
        dropped = set()
        for i in range(len(titles)):
            if i in dropped:
                continue
            keep_indices.append(indices[i])
            
            for j in range(i + 1, len(titles)):
                if j in dropped:
                    continue
                # Calculate Levenshtein token similarity
                sim = fuzz.token_set_ratio(titles[i], titles[j])
                if sim >= similarity_threshold:
                    dropped.add(j)
                    
    return dataframe.loc[keep_indices].sort_values("date").reset_index(drop=True)

df_clean = remove_fuzzy_duplicates(df, similarity_threshold=85)
print(f"Final clean articles after fuzzy deduplication: {len(df_clean)}")

# Save final dataset
df_clean.to_csv(OUTPUT_FILE, index=False)
print(f"Saved thesis-ready dataset -> {OUTPUT_FILE}")pip install tenacity
python scraper.py
ls -l mubasher_articles_clean.csv
nano clean_pipeline.py

