
import pandas as pd
import numpy as np

# 1. LOAD raw dataset
raw_df = pd.read_csv("C:\PRA Bi project\social_media_engagement.csv.csv")

print("Initial Data Shape:", raw_df.shape)
print(raw_df.info())
# 2.1 Handle missing values for categorical
cat_cols = raw_df.select_dtypes(include="object").columns
raw_df[cat_cols] = raw_df[cat_cols].fillna("Unknown")

# 2.2 Handle missing numerical values
num_cols = raw_df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    raw_df[col] = raw_df[col].fillna(raw_df[col].median())

# 2.3 Convert timestamp if exists
if "date" in raw_df.columns:
    raw_df['date'] = pd.to_datetime(raw_df['date'], errors='coerce')

# 2.4 Remove duplicate rows
raw_df = raw_df.drop_duplicates()

# 2.5 Outlier treatment (IQR) on a main numeric engagement metric (e.g., likes)
if "likes" in raw_df.columns:
    Q1 = raw_df['likes'].quantile(0.25)
    Q3 = raw_df['likes'].quantile(0.75)
    IQR = Q3 - Q1
    raw_df = raw_df[(raw_df['likes'] >= Q1 - 1.5 * IQR) &
                    (raw_df['likes'] <= Q3 + 1.5 * IQR)]

# 3. FEATURE ENGINEERING

# Example: Total engagement
if {"likes", "retweets", "comments"}.issubset(set(raw_df.columns)):
    raw_df['total_engagement'] = raw_df['likes'] + raw_df['retweets'] + raw_df['comments']

# Derive day, month, year
if "date" in raw_df.columns:
    raw_df['day'] = raw_df['date'].dt.day
    raw_df['month'] = raw_df['date'].dt.month
    raw_df['year'] = raw_df['date'].dt.year

# 4. SAVE clean dataset
clean_filename = "clean_social_engagement_data.csv"
raw_df.to_csv(clean_filename, index=False)

print("ETL Completed. Clean data saved to:", clean_filename)
print("Final Data Shape:", raw_df.shape)

