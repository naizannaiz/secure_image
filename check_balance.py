import pandas as pd
from collections import Counter

df = pd.read_csv('dataset.csv')
counts = Counter(df['best_map'])
print("Class distribution:")
for k, v in counts.items():
    print(f"{k}: {v}")
