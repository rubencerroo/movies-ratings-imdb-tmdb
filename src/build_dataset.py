"""Build the joined IMDb + TMDB dataset of the 10,000 most popular TMDB films.

Usage:
    python src/build_dataset.py

Input  (see README for download instructions):
    raw/imdb/merged_movies_data_*.csv          IMDb Movies by Year 1920-2026 (one file per year)
    raw/tmdb/TMDB_10000_Popular_Movies.csv     TMDB 10,000 most popular movies
Output:
    data/movies_imdb_tmdb.csv                  final clean dataset (one row per film)
    data/cleaning_report.txt                   how many rows each step removed
"""
import glob
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw"
OUT = ROOT / "data"

# IMDb columns kept (generous on purpose: the team can still decide what to use).
IMDB_COLS = [
    "imdb_id", "title", "original_title", "release_year", "release_date", "release_decade",
    "release_month", "runtime_minutes", "is_adult", "certificate",
    "imdb_rating", "imdb_votes", "metascore", "top_rated_rank", "rating_histogram",
    "user_reviews_count", "critic_reviews_count",
    "budget_amount", "budget_currency", "gross_worldwide_amount", "gross_worldwide_currency",
    "gross_us_canada_amount", "gross_us_canada_currency",
    "award_wins", "award_nominations", "prestigious_award_name", "prestigious_award_wins",
    "genres", "countries_of_origin", "languages", "production_companies", "directors",
    "genre_count", "country_count", "language_count",
]
TMDB_COLS = [
    "TMDb_Id", "IMDb_Id", "Title", "Genres", "Release_Date", "Release_Status",
    "Original_Language", "Runtime", "Popularity", "Rating_average", "Rating_Count",
    "Production_Companies", "Country_of_Origin", "Budget", "Revenue", "Collection",
]
# JSON-array columns in IMDb that are turned into "A | B | C" strings (same format as TMDB).
JSON_LIST_COLS = ["genres", "countries_of_origin", "languages", "production_companies", "directors"]

# TMDB and IMDb name some countries differently; we use IMDb's names for both.
COUNTRY_FIX = {
    "United States of America": "United States",
    "Korea, Republic of": "South Korea",
    "Macedonia": "North Macedonia",
    "Syrian Arab Republic": "Syria",
    "Hong Kong SAR China": "Hong Kong",
    "Czechia": "Czech Republic",
    "Türkiye": "Turkey",
}

report = []


def log(step, before, after):
    line = f"{step:<62} {before:>7} -> {after:>7}  (removed {before - after})"
    report.append(line)
    print(line)


def json_to_pipe(value):
    if pd.isna(value) or value == "":
        return pd.NA
    try:
        items = json.loads(value)
    except (TypeError, ValueError):
        return value
    items = [str(x).strip() for x in items if str(x).strip() and str(x) != "None"]
    return " | ".join(items) if items else pd.NA


def fix_countries(value):
    if pd.isna(value):
        return pd.NA
    return " | ".join(COUNTRY_FIX.get(c.strip(), c.strip()) for c in value.split("|"))


# ---------------------------------------------------------------- 1. load
files = sorted(glob.glob(str(RAW / "imdb" / "merged_movies_data_*.csv")))
imdb = pd.concat((pd.read_csv(f, usecols=IMDB_COLS, low_memory=False) for f in files),
                 ignore_index=True)
tmdb = pd.read_csv(RAW / "tmdb" / "TMDB_10000_Popular_Movies.csv", usecols=TMDB_COLS)
report.append(f"IMDb files read: {len(files)}  |  IMDb rows: {len(imdb)}  |  TMDB rows: {len(tmdb)}")
report.append("")

# ---------------------------------------------------------------- 2. clean TMDB
n = len(tmdb)
tmdb = tmdb.dropna(subset=["IMDb_Id"])
log("TMDB: drop films without IMDb id", n, len(tmdb)); n = len(tmdb)

tmdb["IMDb_Id"] = tmdb["IMDb_Id"].str.strip()
tmdb = tmdb[tmdb["IMDb_Id"].str.fullmatch(r"tt\d+")]
log("TMDB: drop malformed IMDb ids", n, len(tmdb)); n = len(tmdb)

tmdb = tmdb.sort_values("Popularity", ascending=False)
tmdb = tmdb.drop_duplicates(subset="TMDb_Id").drop_duplicates(subset="IMDb_Id")
log("TMDB: drop duplicated films (same TMDB or IMDb id)", n, len(tmdb)); n = len(tmdb)

tmdb = tmdb[tmdb["Release_Status"] == "Released"]
log("TMDB: drop films not released yet", n, len(tmdb)); n = len(tmdb)

tmdb = tmdb[(tmdb["Rating_Count"] > 0) & tmdb["Rating_average"].between(0.5, 10)]
log("TMDB: drop films without votes / rating out of 0.5-10", n, len(tmdb)); n = len(tmdb)

# With fewer than 10 votes one person decides the average (e.g. 10.0 from a single vote).
MIN_TMDB_VOTES = 10
tmdb = tmdb[tmdb["Rating_Count"] >= MIN_TMDB_VOTES]
log(f"TMDB: drop films with fewer than {MIN_TMDB_VOTES} votes (unreliable)", n, len(tmdb)); n = len(tmdb)

# ---------------------------------------------------------------- 3. clean IMDb
m = len(imdb)
imdb = imdb.drop_duplicates(subset="imdb_id", keep="last")
log("IMDb: drop duplicated ids", m, len(imdb)); m = len(imdb)

imdb = imdb[imdb["imdb_rating"].between(1, 10) & (imdb["imdb_votes"] > 0)]
log("IMDb: drop films without rating / rating out of 1-10", m, len(imdb)); m = len(imdb)
report.append("")

# ---------------------------------------------------------------- 4. join
df = tmdb.merge(imdb, left_on="IMDb_Id", right_on="imdb_id", how="inner", validate="one_to_one")
log("JOIN: keep only films present in BOTH datasets", n, len(df)); k = len(df)

# The year in both sources must agree (±1 because of festival vs. commercial release).
df["tmdb_year"] = pd.to_datetime(df["Release_Date"], errors="coerce").dt.year
year_gap = (df["tmdb_year"] - df["release_year"]).abs()
df = df[year_gap.le(1)]
log("JOIN: drop films whose year differs >1 between sources", k, len(df)); k = len(df)

# ---------------------------------------------------------------- 5. transform
for col in JSON_LIST_COLS:
    df[col] = df[col].map(json_to_pipe)
df["tmdb_countries"] = df["Country_of_Origin"].map(fix_countries)
df["main_country"] = df["countries_of_origin"].str.split(" | ", regex=False).str[0]
df["main_country"] = df["main_country"].fillna(df["tmdb_countries"].str.split(" | ", regex=False).str[0])
df["main_genre_imdb"] = df["genres"].str.split(" | ", regex=False).str[0]
df["rating_diff"] = (df["imdb_rating"] - df["Rating_average"]).round(2)

df = df.rename(columns={
    "Title": "tmdb_title", "title": "imdb_title", "original_title": "original_title",
    "TMDb_Id": "tmdb_id", "Genres": "tmdb_genres", "Release_Date": "tmdb_release_date",
    "Original_Language": "original_language", "Runtime": "tmdb_runtime_minutes",
    "Popularity": "tmdb_popularity", "Rating_average": "tmdb_rating", "Rating_Count": "tmdb_votes",
    "Production_Companies": "tmdb_production_companies", "Budget": "tmdb_budget_usd",
    "Revenue": "tmdb_revenue_usd", "Collection": "tmdb_collection",
    "genres": "imdb_genres", "countries_of_origin": "imdb_countries", "languages": "imdb_languages",
    "production_companies": "imdb_production_companies", "release_date": "imdb_release_date",
    "runtime_minutes": "imdb_runtime_minutes", "certificate": "imdb_certificate",
})
# TMDB uses 0 for unknown budget/revenue -> empty.
for col in ["tmdb_budget_usd", "tmdb_revenue_usd"]:
    df[col] = df[col].where(df[col] > 0)

order = [
    "imdb_id", "tmdb_id", "imdb_title", "tmdb_title", "original_title", "original_language",
    "release_year", "release_decade", "release_month", "imdb_release_date", "tmdb_release_date",
    "imdb_rating", "tmdb_rating", "rating_diff", "imdb_votes", "tmdb_votes", "tmdb_popularity",
    "metascore", "top_rated_rank", "rating_histogram", "user_reviews_count", "critic_reviews_count",
    "main_genre_imdb", "imdb_genres", "tmdb_genres", "genre_count",
    "main_country", "imdb_countries", "tmdb_countries", "country_count", "imdb_languages",
    "language_count", "imdb_runtime_minutes", "tmdb_runtime_minutes", "is_adult", "imdb_certificate",
    "budget_amount", "budget_currency", "gross_worldwide_amount", "gross_worldwide_currency",
    "gross_us_canada_amount", "gross_us_canada_currency", "tmdb_budget_usd", "tmdb_revenue_usd",
    "award_wins", "award_nominations", "prestigious_award_name", "prestigious_award_wins",
    "directors", "imdb_production_companies", "tmdb_production_companies", "tmdb_collection",
]
df = df[order].sort_values("tmdb_popularity", ascending=False).reset_index(drop=True)

# ---------------------------------------------------------------- 6. save
OUT.mkdir(exist_ok=True)
df.to_csv(OUT / "movies_imdb_tmdb.csv", index=False, encoding="utf-8")
report += ["", f"FINAL DATASET: {len(df)} films x {df.shape[1]} columns",
           "", "Missing values per column (only columns with gaps):",
           df.isna().sum()[lambda s: s > 0].to_string()]
(OUT / "cleaning_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
print(f"\nSaved {len(df)} rows x {df.shape[1]} columns -> data/movies_imdb_tmdb.csv")
