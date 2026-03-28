from datasets import load_dataset
import pandas as pd

# Load dataset
dataset = load_dataset("amazon_polarity")

# Take ONLY 5000 samples (IMPORTANT)
df = pd.DataFrame(dataset['train']).sample(5000, random_state=42)

# Rename columns
df.rename(columns={'content': 'review', 'label': 'sentiment'}, inplace=True)

# Convert labels
df['sentiment'] = df['sentiment'].map({0: 'negative', 1: 'positive'})

# Save CSV
df.to_csv('reviews.csv', index=False)

print("Dataset saved successfully (5000 rows)")