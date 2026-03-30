# Mall Customer Segmentation (KMeans) — Streamlit App

A simple **customer segmentation** project using **KMeans clustering** on the popular *Mall_Customers.csv* dataset.  
The Streamlit app lets you:

- Load the dataset (local CSV path)
- Train a KMeans model (choose **k** and **random_state**)
- Visualize clusters + centroids
- Predict the **customer segment (cluster id)** for a new input (**Annual Income** + **Spending Score**)

---

## Project Structure

```text
.
├── app.py                       # Streamlit web app
├── Customer_segmentaton.ipynb    # Notebook (EDA + elbow method + training)
└── Mall_Customers.csv            # Dataset (required to run by default)
```

> Note: The app expects the dataset to contain the columns:
- `Annual Income (k$)`
- `Spending Score (1-100)`

---

## Model Details

- Algorithm: **KMeans**
- Features used:
  - `Annual Income (k$)`
  - `Spending Score (1-100)`
- Default clusters: **k = 5**
- Initialization: `k-means++`
- Prediction: `model.predict([[income, score]])` returns the **cluster label** (0..k-1)

---

## Requirements

### Python
- Python **3.9+** recommended (3.10/3.11 also works)

### Libraries
- `streamlit`
- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`

---

## Installation

### 1) Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2) (Optional but recommended) Create a virtual environment

**Windows (PowerShell):**
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

If you don’t have `requirements.txt` yet, you can install directly:
```bash
pip install streamlit pandas numpy matplotlib scikit-learn
```

---

## Run the Streamlit App

Make sure `Mall_Customers.csv` is in the same folder (or provide another path in the sidebar).

```bash
streamlit run app.py
```

Then open the URL shown in your terminal (usually `http://localhost:8501`).

---

## How to Use the App

### Sidebar Options
- **CSV path**: default is `Mall_Customers.csv`
- **Number of clusters (k)**: choose 2–10
- **Random state**: set any integer for reproducible clustering

### Main Page
- Dataset preview (first 5 rows)
- Cluster centers table
- Cluster counts chart
- Prediction form:
  - Annual Income (k$)
  - Spending Score (1–100)
- Cluster visualization plot:
  - points colored by cluster
  - centroids
  - your input marked with an `X`

---

## Notes / Limitations

- **KMeans labels are not “true classes”**: cluster numbers (e.g., Cluster 0, 1, 2...) can change depending on random state or `k`.
- This is **segmentation (unsupervised learning)**, not a supervised “prediction” model.
- The app trains KMeans **every time** based on the current dataset + chosen parameters (cached for speed using Streamlit caching).

---

## Dataset

This project uses the common **Mall Customers** dataset.

Expected columns (minimum required):
- `Annual Income (k$)`
- `Spending Score (1-100)`

Other columns like `CustomerID`, `Gender`, `Age` can exist but are not used by the model in this app.

---

## Notebook (Customer_segmentaton.ipynb)

The notebook includes:
- Loading and inspecting the dataset
- Checking missing values
- Selecting features (Income + Spending Score)
- Elbow method (WCSS) to decide `k`
- Training KMeans with `k = 5`
- Cluster assignment output

---

## Deployment (Optional)

You can deploy this Streamlit app on:
- **Streamlit Community Cloud**
- **Render**
- **Hugging Face Spaces**
- **Railway**

Typical deployment requirements:
- `app.py`
- `requirements.txt`
- dataset access (either included or uploaded / fetched from URL)

---

## Troubleshooting

### “CSV must contain columns …”
Your CSV must include:
- `Annual Income (k$)`
- `Spending Score (1-100)`

Check the column names carefully (including spaces and parentheses).

### scikit-learn `n_init`
Your `app.py` uses:
```python
n_init="auto"
```
This works with newer scikit-learn versions. If you face issues on older versions, change it to:
```python
n_init=10
```

---

## Author

- GitHub: `AyushMaurya13`

---

## License

Add a license if you plan to share publicly (MIT is common for simple projects).
