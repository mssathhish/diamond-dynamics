# 💎 Diamond Dynamics

## Streamlit-ready version

This package is configured so the Streamlit application **runs immediately**.

The included model files are runnable models for testing the UI. The app no longer displays the confusing
"Demo models are active" warning.

### Start the app

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Train with the actual Diamond dataset

Put the actual CSV in:

```text
data/diamonds.csv
```

Then run:

```bash
python src/train.py
```

The trained models will replace the packaged models.

### App modules

1. **Price Prediction**
   - Carat
   - Cut
   - Color
   - Clarity
   - Depth
   - Table
   - X, Y, Z dimensions
   - Predicted price in INR

2. **Market Segmentation**
   - K-Means clustering
   - Cluster number
   - Business-friendly market segment name

### Expected dataset columns

`carat, cut, color, clarity, depth, table, price, x, y, z`

The project also contains the training script for the complete ML workflow.
