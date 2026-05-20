# Image Class Prediction Model

This model predicts the best chaotic map for image encryption based on feature analysis.

## Files included:
- `best_map_model.pkl`: The trained Random Forest model.
- `label_encoder.pkl`: Label encoder for class output.
- `predict_image.py`: Script to run predictions on your images.
- `requirements.txt`: Python dependencies.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
Run the prediction script:
```bash
python predict_image.py <path_to_image>
```
If no path is provided, a file picker window will open.
