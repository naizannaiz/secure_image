import cv2
import numpy as np
import joblib
import os
import sys
from tkinter import filedialog, Tk

# --- Feature Extraction Logic ---
def fast_shannon_entropy(img):
    hist = np.bincount(img.ravel(), minlength=256)
    p = hist[hist > 0] / img.size
    return -np.sum(p * np.log2(p))

def fast_stats(img):
    flat = img.ravel().astype(np.float32)
    mean = np.mean(flat)
    std = np.std(flat)
    if std == 0:
        return mean, 0.0, 0.0, 0.0
    diff = flat - mean
    s3 = std**3
    s4 = std**4
    skew_val = np.mean(diff**3) / s3 if s3 > 0 else 0
    kurt_val = np.mean(diff**4) / s4 if s4 > 0 else 0
    return mean, std, skew_val, kurt_val

def predict_image(image_path):
    # 1. Load Model and Encoder
    if not (os.path.exists('best_map_model.pkl') and os.path.exists('label_encoder.pkl')):
        print("Error: Model files not found. Please train the model first.")
        return

    model = joblib.load('best_map_model.pkl')
    encoder = joblib.load('label_encoder.pkl')

    # 2. Read and Preprocess Image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image at {image_path}")
        return

    if img.shape[0] != img.shape[1]:
        min_dim = min(img.shape)
        img = img[:min_dim, :min_dim]

    # 3. Extract Features (Logic: Model is trained on post-encryption features)
    # Since the goal is identifying the best map, we show the features of the image 
    # to the model. NOTE: If the image is unencrypted, the model (trained on encrypted ones)
    # might give unexpected results.
    ent = fast_shannon_entropy(img)
    mean_val, std_val, skew_val, kurt_val = fast_stats(img)
    
    features = np.array([[ent, mean_val, std_val, skew_val, kurt_val]])

    # 4. Predict
    prediction_encoded = model.predict(features)
    predicted_map = encoder.inverse_transform(prediction_encoded)[0]

    print(f"\n--- Analysis Results for {os.path.basename(image_path)} ---")
    print(f"Current Entropy:   {ent:.4f}")
    print(f"Current Std Dev:   {std_val:.4f}")
    print(f"Current Skewness:  {skew_val:.4f}")
    print(f"----------------------------------------")
    print(f"MODEL PREDICTION:  {predicted_map}")
    print(f"----------------------------------------")
    print("Note: The model is trained on POST-ENCRYPTION features.")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_image(sys.argv[1])
    else:
        print("Please select an image file...")
        root = Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Select Image for Prediction",
            filetypes=[("Image Files", "*.bmp *.png *.jpg *.jpeg *.pgm *.ppm"), ("All Files", "*.*")]
        )
        if file_path:
            predict_image(file_path)
        root.destroy()
