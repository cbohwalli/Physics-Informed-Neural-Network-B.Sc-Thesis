import pandas as pd

df = pd.read_csv("data/raw/measures_v2.csv")

print("\nMissing values:\n", df.isnull().sum()[df.isnull().sum() > 0])
print("\nData types:\n", df.dtypes)
print("\nDuplicate rows:", df.duplicated().sum())
print("\nSummary stats:\n", df.describe())