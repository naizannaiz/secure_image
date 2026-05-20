import pandas as pd

def analyze_scores():
    try:
        df = pd.read_csv('dataset.csv')
    except Exception as e:
        print(f"Error reading dataset.csv: {e}")
        return

    if 'best_score' not in df.columns:
        print("Error: 'best_score' column not found in dataset.csv.")
        return

    min_score = df['best_score'].min()
    max_score = df['best_score'].max()
    score_range = max_score - min_score

    print(f"Overall Score Analysis:")
    print(f"Minimum Best Score: {min_score:.4f}")
    print(f"Maximum Best Score: {max_score:.4f}")
    print(f"Total Range: {score_range:.4f}")

    print("\nScore Analysis per Map:")
    for map_name in df['best_map'].unique():
        map_df = df[df['best_map'] == map_name]
        m_min = map_df['best_score'].min()
        m_max = map_df['best_score'].max()
        print(f"{map_name}: min={m_min:.4f}, max={m_max:.4f}, range={m_max-m_min:.4f}")

if __name__ == "__main__":
    analyze_scores()
