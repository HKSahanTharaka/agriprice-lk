
import pandas as pd

df = pd.read_csv("data/processed/vegetable_prices.csv")

print("DATASET SHAPE")
print(df.shape)

print("\nFIRST 10 RECORDS")
print(df.head(10))

print("\nCOLUMN INFORMATION")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE OBSERVATIONS")
print(
    df.duplicated(
        subset=["period", "vegetable"]
    ).sum()
)

print("\nRECORDS PER VEGETABLE")
print(df["vegetable"].value_counts())

print("\nREPORTING PERIODS")
print(df["period"].nunique())

print("\nDATE RANGE")
print(df["period"].min())
print(df["period"].max())

print("\nPRICE STATISTICS")
print(df["price_lkr_per_kg"].describe())

print("\nNON-POSITIVE PRICES")
print(df[df["price_lkr_per_kg"] <= 0])

print("\nCOLLECTION ISSUES")
issues = pd.read_csv(
    "data/processed/collection_issues.csv"
)
print(issues.head(10))
print("Total issues:", len(issues))
