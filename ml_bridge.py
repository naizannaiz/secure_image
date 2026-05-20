import cv2
import numpy as np
import joblib
import os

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

def get_prediction(image_path, project_root=None):
    """
    Called by MATLAB to get the best chaotic map prediction for an image.
    """
    try:
        # Resolve the directory containing the model files
        if project_root:
            script_dir = project_root
        else:
            try:
                script_dir = os.path.dirname(os.path.abspath(__file__))
            except NameError:
                # If __file__ is not defined (e.g. in some MATLAB/spyder contexts)
                # Fall back to current directory
                script_dir = os.getcwd()
        
        model_path = os.path.join(script_dir, 'best_map_model.pkl')
        encoder_path = os.path.join(script_dir, 'label_encoder.pkl')
        
        if not (os.path.exists(model_path) and os.path.exists(encoder_path)):
            return f"Error: Model files not found at {script_dir}"

        model = joblib.load(model_path)
        encoder = joblib.load(encoder_path)

        # Read and preprocess
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return f"Error: Could not read image at {image_path}"

        if img.shape[0] != img.shape[1]:
            min_dim = min(img.shape)
            img = img[:min_dim, :min_dim]

        # Extract features
        ent = fast_shannon_entropy(img)
        mean_val, std_val, skew_val, kurt_val = fast_stats(img)
        
        # Use pandas DataFrame with feature names to suppress sklearn warnings
        import pandas as pd
        feature_names = ["entropy", "mean", "std", "skewness", "kurtosis"]
        features = pd.DataFrame([[ent, mean_val, std_val, skew_val, kurt_val]], columns=feature_names)

        # Predict
        prediction_encoded = model.predict(features)
        predicted_map = encoder.inverse_transform(prediction_encoded)[0]
        
        return str(predicted_map)
    except Exception as e:
        return f"Error: {str(e)}"

# Logic for MATLAB's pyrunfile
if 'image_path' in locals():
    # project_root can be passed from MATLAB
    root_val = locals().get('project_root', None)
    prediction = get_prediction(image_path, root_val)

if __name__ == "__main__":
    # Test call
    import sys
    if len(sys.argv) > 1:
        print(get_prediction(sys.argv[1]))
