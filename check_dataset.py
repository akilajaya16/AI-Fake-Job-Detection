
import pandas as pd

df = pd.read_csv("Dataset/fake_job_postings.csv")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nFake and Genuine Job Count:")
print(df["fraudulent"].value_counts())

print("\nDataset Columns:")
print(df.columns.tolist())
