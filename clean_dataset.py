
import pandas as pd

df = pd.read_csv("Dataset/fake_job_postings.csv")

# Combine important text columns
df["text"] = (
    df["title"].fillna("") + " " +
    df["company_profile"].fillna("") + " " +
    df["description"].fillna("") + " " +
    df["requirements"].fillna("")
)

# Remove empty text rows and duplicates
df = df.drop_duplicates()
df = df[df["text"].str.strip() != ""]

# Keep required columns
df = df[["text", "fraudulent"]]

df.to_csv("Dataset/cleaned_jobs.csv", index=False)

print("Data Cleaning Completed!")
print("Clean Dataset Shape:", df.shape)
print(df["fraudulent"].value_counts())
