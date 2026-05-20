import pandas as pd

df = pd.read_csv('dataset.csv')
min_score = df['best_score'].min()
max_score = df['best_score'].max()
total_range = max_score - min_score

with open('range_output.txt', 'w', encoding='utf-8') as f:
    f.write(f"Overall Score Analysis:\n")
    f.write(f"Minimum Best Score: {min_score:.4f}\n")
    f.write(f"Maximum Best Score: {max_score:.4f}\n")
    f.write(f"Total Range: {total_range:.4f}\n\n")
    f.write(f"Score Analysis per Map:\n")
    for map_name in df['best_map'].unique():
        map_df = df[df['best_map'] == map_name]
        m_min = map_df['best_score'].min()
        m_max = map_df['best_score'].max()
        f.write(f"{map_name}: min={m_min:.4f}, max={m_max:.4f}, range={m_max-m_min:.4f}\n")
