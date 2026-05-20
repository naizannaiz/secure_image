import joblib
import numpy as np

def predict_best_map(entropy, mean, std, skewness, kurtosis):
    # 1. Load the model and encoder
    try:
        model = joblib.load('best_map_model.pkl')
        encoder = joblib.load('label_encoder.pkl')
    except FileNotFoundError:
        print("Error: Model or encoder files not found. Please run train_model.py first.")
        return

    # 2. Prepare the feature vector
    features = np.array([[entropy, mean, std, skewness, kurtosis]])

    # 3. Make prediction
    prediction_encoded = model.predict(features)
    
    # 4. Decode the label
    best_map = encoder.inverse_transform(prediction_encoded)[0]
    
    return best_map

if __name__ == "__main__":
    print("--- Model Inference Check ---")
    
    # Example values (you can change these to test different results)
    # Let's take Sun.bmp features from dataset.csv: 6.8825, 71.7455, 45.7742, 0.4155, 2.1214
    test_entropy = 6.8825
    test_mean = 71.7455
    test_std = 45.7742
    test_skew = 0.4155
    test_kurt = 2.1214
    
    result = predict_best_map(test_entropy, test_mean, test_std, test_skew, test_kurt)
    
    print(f"Features: Entropy={test_entropy}, Mean={test_mean}, Std={test_std}, Skew={test_skew}, Kurt={test_kurt}")
    print(f"Predicted Best Map: {result}")
