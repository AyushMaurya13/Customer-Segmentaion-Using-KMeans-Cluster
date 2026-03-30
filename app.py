import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

st.set_page_config(page_title="Mall Customer Segmentation", layout="wide")

@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df

@st.cache_resource
def train_model(df: pd.DataFrame, k: int = 5, random_state: int = 0):
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]].values
    model = KMeans(n_clusters=k, init="k-means++", random_state=random_state, n_init="auto")
    labels = model.fit_predict(X)
    return model, X, labels

def plot_clusters(X, labels, centers, new_point=None):
    fig, ax = plt.subplots(figsize=(8, 8))

    # plot clusters
    for c in np.unique(labels):
        ax.scatter(X[labels == c, 0], X[labels == c, 1], s=35, label=f"Cluster {c}")

    # centroids
    ax.scatter(centers[:, 0], centers[:, 1], s=180, c="cyan", edgecolor="black", label="Centroids")

    # new point
    if new_point is not None:
        ax.scatter([new_point[0]], [new_point[1]], s=200, c="black", marker="X", label="Your input")

    ax.set_title("Customer Groups (KMeans)")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return fig

st.title("Mall Customer Segmentation (KMeans)")
st.write("Model: **KMeans clustering** using **Annual Income** and **Spending Score** (k=5).")

# --- Load data
data_path = st.sidebar.text_input("CSV path", "Mall_Customers.csv")
k = st.sidebar.number_input("Number of clusters (k)", min_value=2, max_value=10, value=5, step=1)
random_state = st.sidebar.number_input("Random state", min_value=0, max_value=9999, value=0, step=1)

try:
    df = load_data(data_path)
except Exception as e:
    st.error(f"Could not load CSV: {e}")
    st.stop()

st.subheader("Dataset preview")
st.dataframe(df.head(), use_container_width=True)

required_cols = {"Annual Income (k$)", "Spending Score (1-100)"}
if not required_cols.issubset(df.columns):
    st.error(f"CSV must contain columns: {sorted(required_cols)}")
    st.stop()

# --- Train model
model, X, labels = train_model(df, k=int(k), random_state=int(random_state))

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Cluster centers")
    centers_df = pd.DataFrame(
        model.cluster_centers_,
        columns=["Annual Income (k$)", "Spending Score (1-100)"]
    )
    centers_df.index = [f"Cluster {i}" for i in range(len(centers_df))]
    st.dataframe(centers_df, use_container_width=True)

with col2:
    st.subheader("Cluster counts")
    counts = pd.Series(labels).value_counts().sort_index()
    counts.index = [f"Cluster {i}" for i in counts.index]
    st.bar_chart(counts)

st.divider()
st.subheader("Predict customer segment (cluster)")

income = st.number_input("Annual Income (k$)", min_value=0.0, max_value=1000.0, value=60.0, step=1.0)
score = st.slider("Spending Score (1-100)", min_value=1, max_value=100, value=50)

new_x = np.array([[income, score]], dtype=float)
pred_cluster = int(model.predict(new_x)[0])

st.success(f"Predicted Segment: **Cluster {pred_cluster}**")

# --- Plot
st.subheader("Clusters visualization")
fig = plot_clusters(X, labels, model.cluster_centers_, new_point=(income, score))
st.pyplot(fig, clear_figure=True)