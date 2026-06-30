import streamlit as st
import numpy as np
import pickle

with open("cluster_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved["model"]
scaler = saved["scaler"]
cluster_names = saved["cluster_names"]

st.set_page_config(page_title="Product Cluster Finder",
                   page_icon="🛍️", layout="centered")

st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(135deg, #1a1a2e, #16213e, #0f3460);
    }
    h1 {
        color: #38ef7d !important;
        text-align: center;
        font-size: 2.8rem !important;
        font-weight: 900 !important;
        text-shadow: 2px 2px 10px rgba(56,239,125,0.5);
    }
    p { color: #a8dadc !important; text-align: center; }
    div.stButton > button {
        background: linear-gradient(90deg, #11998e, #38ef7d);
        color: white !important;
        font-size: 1.3rem !important;
        font-weight: 900 !important;
        border-radius: 50px !important;
        padding: 15px 40px !important;
        border: none !important;
        width: 100% !important;
        margin-top: 20px !important;
        box-shadow: 0px 5px 20px rgba(56,239,125,0.5) !important;
    }
    div.stButton > button:hover {
        transform: scale(1.05) !important;
    }
    .stNumberInput label {
        color: #38ef7d !important;
        font-weight: bold !important;
        font-size: 1rem !important;
    }
    hr { border-color: #38ef7d !important; border-width: 2px !important; }
    </style>
""", unsafe_allow_html=True)

st.markdown("<h1>🛍️ Product Cluster Finder</h1>", unsafe_allow_html=True)
st.markdown("<p>Discover which customer segment a product belongs to using K-Means Clustering</p>",
            unsafe_allow_html=True)
st.divider()

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("""<div style="background:rgba(56,239,125,0.2);
    border-radius:15px; padding:15px; text-align:center;
    border:1px solid #38ef7d">
    <h3 style="color:#38ef7d;margin:0">🤖</h3>
    <p style="color:white;margin:0;font-size:0.9rem">K-Means Clustering</p>
    </div>""", unsafe_allow_html=True)
with col2:
    st.markdown("""<div style="background:rgba(245,166,35,0.2);
    border-radius:15px; padding:15px; text-align:center;
    border:1px solid #f5a623">
    <h3 style="color:#f5a623;margin:0">📦</h3>
    <p style="color:white;margin:0;font-size:0.9rem">Product Segmentation</p>
    </div>""", unsafe_allow_html=True)
with col3:
    st.markdown("""<div style="background:rgba(233,69,96,0.2);
    border-radius:15px; padding:15px; text-align:center;
    border:1px solid #e94560">
    <h3 style="color:#e94560;margin:0">🎯</h3>
    <p style="color:white;margin:0;font-size:0.9rem">4 Cluster Groups</p>
    </div>""", unsafe_allow_html=True)

st.divider()
st.markdown("<h3 style='color:#38ef7d;text-align:center'>Enter Product Details</h3>",
            unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    avg_price = st.number_input("💰 Average Price ($)", min_value=0.0,
                                max_value=500.0, value=5.0, step=0.5)
    total_quantity = st.number_input("📦 Total Quantity Sold", min_value=0,
                                     max_value=10000, value=100, step=10)
with col2:
    total_revenue = st.number_input("💵 Total Revenue ($)", min_value=0.0,
                                    max_value=50000.0, value=500.0, step=50.0)
    order_frequency = st.number_input("🔄 Order Frequency", min_value=0,
                                      max_value=500, value=20, step=5)

st.divider()

if st.button("🔍 Find Product Cluster"):

    features = np.array([[avg_price, total_quantity, total_revenue, order_frequency]])
    features_scaled = scaler.transform(features)

    cluster = model.predict(features_scaled)[0]
    cluster_name = cluster_names.get(cluster, f"Cluster {cluster}")

    st.markdown(f"""
        <div style="background:linear-gradient(90deg,#11998e,#38ef7d);
        border-radius:20px; padding:30px; text-align:center; margin:20px 0">
        <h1 style="color:white;margin:0">🏷️ Cluster Result</h1>
        <h1 style="color:white;margin:0;font-size:2.2rem">
        {cluster_name}</h1>
        <p style="color:white;margin:0;font-size:1.1rem">
        Cluster Group: {cluster}</p>
        </div>
    """, unsafe_allow_html=True)

st.divider()
st.markdown("""<div style="text-align:center">
<p style="color:#a8dadc">Built with ❤️ by
<span style="color:#38ef7d;font-weight:bold">Muhammad Irfan</span>
using Streamlit & Scikit-learn</p>
</div>""", unsafe_allow_html=True)
