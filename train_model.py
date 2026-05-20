import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

def train():
    # 1. Load data
    if not os.path.exists('dataset.csv'):
        print("Error: dataset.csv not found.")
        return

    df = pd.read_csv('dataset.csv')
    
    # 2. Preprocessing
    # Features: entropy, mean, std, skewness, kurtosis
    # Target: best_map
    X = df[['entropy', 'mean', 'std', 'skewness', 'kurtosis']]
    y = df['best_map']

    # Encode categorical target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 3. Split data
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
        )
    except ValueError:
        print("Warning: Could not use stratified split due to small class sizes. Using random split.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=0.2, random_state=42
        )

    # 4. Balancing with SMOTE
    # k_neighbors=1 because 'Gauss' has only 2 samples
    print("Applying SMOTE for dataset balancing...")
    smote = SMOTE(random_state=42, k_neighbors=1)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    
    # 5. Hyperparameter Tuning with GridSearchCV (5-fold CV)
    print("Tuning Random Forest with GridSearchCV (5-fold CV)...")
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'class_weight': ['balanced', 'balanced_subsample', None]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=1, scoring='f1_weighted')
    grid_search.fit(X_train_res, y_train_res)
    
    best_clf = grid_search.best_estimator_
    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best Cross-Validation Score (F1-Weighted): {grid_search.best_score_:.4f}")

    # 6. Evaluation
    y_pred = best_clf.predict(X_test)
    
    report = classification_report(y_test, y_pred, labels=np.arange(len(le.classes_)), target_names=le.classes_)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\nFinal Classification Report (on test set):")
    print(report)
    
    print("\nConfusion Matrix:")
    print(cm)

    # Save metrics to file
    with open('training_metrics.txt', 'w') as f:
        f.write(f"Best Parameters: {grid_search.best_params_}\n")
        f.write(f"Best CV Score (F1-Weighted): {grid_search.best_score_:.4f}\n")
        f.write("\nClassification Report:\n")
        f.write(report)
        f.write("\nConfusion Matrix:\n")
        f.write(np.array2string(cm))

    # 7. Save Model and Encoder
    joblib.dump(best_clf, 'best_map_model.pkl')
    joblib.dump(le, 'label_encoder.pkl')
    print("\nTuned model saved as 'best_map_model.pkl' and encoder as 'label_encoder.pkl'")

if __name__ == "__main__":
    train()
