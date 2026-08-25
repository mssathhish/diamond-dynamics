
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

st.set_page_config(
    page_title="Diamond Dynamics",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Styling ----------
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1150px;
}
.main-title {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 0;
}
.subtitle {
    font-size: 22px;
    margin-top: 4px;
    margin-bottom: 8px;
}
.description {
    font-size: 16px;
    margin-bottom: 20px;
}
.result-card {
    padding: 18px 20px;
    border-radius: 12px;
    border: 1px solid #ddd;
    margin-top: 15px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">💎 Diamond Dynamics</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Price Prediction & Market Segmentation</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="description">Predict diamond price in INR and identify its market segment using machine learning.</div>',
    unsafe_allow_html=True
)

# The package contains runnable models, so Streamlit works immediately.
price_path = MODEL_DIR / "diamond_price_model.pkl"
cluster_path = MODEL_DIR / "diamond_kmeans.pkl"
cluster_pre_path = MODEL_DIR / "cluster_preprocessor.pkl"

if not all(p.exists() for p in [price_path, cluster_path, cluster_pre_path]):
    st.error("Model files are missing. Please restore the models folder or run `python src/train.py`.")
    st.stop()

price_model = joblib.load(price_path)
cluster_model = joblib.load(cluster_path)
cluster_preprocessor = joblib.load(cluster_pre_path)

price_features = joblib.load(MODEL_DIR / "price_feature_columns.pkl")
cluster_features = joblib.load(MODEL_DIR / "cluster_feature_columns.pkl")
cluster_mapping = joblib.load(MODEL_DIR / "cluster_mapping.pkl")

st.success("✅ Diamond Dynamics model is ready. You can start making predictions.")

# ---------- Sidebar ----------
with st.sidebar:
    st.header("💎 Diamond Dynamics")
    st.write("Luxury Goods Analytics")
    st.divider()
    st.write("**Modules**")
    st.write("• Diamond Price Prediction")
    st.write("• Market Segmentation")
    st.divider()
    st.caption("Use the tabs to predict price and market segment.")

def make_input(carat, cut, color, clarity, depth, table, x, y, z):
    df = pd.DataFrame([{
        "carat": carat,
        "cut": cut,
        "color": color,
        "clarity": clarity,
        "depth": depth,
        "table": table,
        "x": x,
        "y": y,
        "z": z,
    }])
    df["volume"] = df["x"] * df["y"] * df["z"]
    df["dimension_ratio"] = (df["x"] + df["y"]) / (2 * df["z"].replace(0, np.nan))
    df["carat_category"] = pd.cut(
        df["carat"],
        bins=[-np.inf, 0.5, 1.5, np.inf],
        labels=["Light", "Medium", "Heavy"]
    )
    return df

tab_price, tab_cluster = st.tabs([
    "💰 Price Prediction",
    "📊 Market Segmentation"
])

# ---------- Price prediction ----------
with tab_price:
    st.header("🎯 Diamond Price Prediction")
    st.write("Enter the diamond's physical and quality attributes.")

    with st.form("price_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            carat = st.number_input("Carat", 0.05, 5.0, 1.00, 0.01)
            cut = st.selectbox(
                "Cut",
                ["Fair", "Good", "Very Good", "Premium", "Ideal"]
            )
            color = st.selectbox("Color", list("DEFGHIJ"))

        with c2:
            clarity = st.selectbox(
                "Clarity",
                ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]
            )
            depth = st.number_input("Depth (%)", 45.0, 80.0, 61.8, 0.1)
            table = st.number_input("Table (%)", 40.0, 80.0, 57.5, 0.1)

        with c3:
            x = st.number_input("Length X (mm)", 0.1, 15.0, 5.8, 0.01)
            y = st.number_input("Width Y (mm)", 0.1, 15.0, 5.8, 0.01)
            z = st.number_input("Depth Z (mm)", 0.1, 15.0, 3.6, 0.01)

        predict_price = st.form_submit_button(
            "💰 Predict Price",
            use_container_width=True
        )

    if predict_price:
        inp = make_input(carat, cut, color, clarity, depth, table, x, y, z)
        inp = inp[price_features]

        prediction = float(price_model.predict(inp)[0])

        st.markdown(
            f"""
            <div class="result-card">
                <h3>💎 Estimated Diamond Price</h3>
                <h1>₹{prediction:,.0f}</h1>
            </div>
            """,
            unsafe_allow_html=True
        )

# ---------- Market segmentation ----------
with tab_cluster:
    st.header("📊 Market Segment Prediction")
    st.write(
        "Identify the market category from diamond size, dimensions and quality attributes."
    )

    with st.form("cluster_form"):
        c1, c2, c3 = st.columns(3)

        with c1:
            ccarat = st.number_input("Carat", 0.05, 5.0, 1.00, 0.01, key="ccarat")
            ccut = st.selectbox(
                "Cut",
                ["Fair", "Good", "Very Good", "Premium", "Ideal"],
                key="ccut"
            )
            ccolor = st.selectbox(
                "Color",
                list("DEFGHIJ"),
                key="ccolor"
            )

        with c2:
            cclarity = st.selectbox(
                "Clarity",
                ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
                key="cclarity"
            )
            cdepth = st.number_input(
                "Depth (%)", 45.0, 80.0, 61.8, 0.1, key="cdepth"
            )
            ctable = st.number_input(
                "Table (%)", 40.0, 80.0, 57.5, 0.1, key="ctable"
            )

        with c3:
            cx = st.number_input("Length X (mm)", 0.1, 15.0, 5.8, 0.01, key="cx")
            cy = st.number_input("Width Y (mm)", 0.1, 15.0, 5.8, 0.01, key="cy")
            cz = st.number_input("Depth Z (mm)", 0.1, 15.0, 3.6, 0.01, key="cz")

        predict_cluster = st.form_submit_button(
            "📊 Predict Market Segment",
            use_container_width=True
        )

    if predict_cluster:
        inp = make_input(
            ccarat, ccut, ccolor, cclarity,
            cdepth, ctable, cx, cy, cz
        )
        inp = inp[cluster_features]
        transformed = cluster_preprocessor.transform(inp)
        cluster = int(cluster_model.predict(transformed)[0])
        name = cluster_mapping.get(cluster, f"Market Segment {cluster}")

        st.markdown(
            f"""
            <div class="result-card">
                <h3>🏷️ Market Segment</h3>
                <h2>{name}</h2>
                <p>Cluster {cluster}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

st.divider()
st.caption(
    "Diamond Dynamics • Machine Learning • Regression • ANN • K-Means • PCA • Streamlit"
)
