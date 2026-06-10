# 🎯 Customer Segmentation Tool

An interactive web application built with **Streamlit** that segments customers into meaningful groups using **K-Means Clustering** and **Machine Learning**.

---

## 📌 What This Project Does

This tool allows businesses to upload their customer data and automatically group customers into segments based on their behavior and spending patterns — helping businesses target the right customers with the right strategy.

---

## 🚀 Features

- 📂 **Multiple Data Input Options**
  - Upload your own CSV file
  - Generate sample data (50–500 customers)
  - Manually add individual customers

- 📊 **Exploratory Data Analysis (EDA)**
  - Distribution plots
  - Scatter plots
  - Feature correlation heatmap
  - Summary statistics

- 🤖 **K-Means Customer Segmentation**
  - Configurable number of clusters (2–8)
  - Custom feature selection
  - Silhouette Score evaluation
  - PCA-based 2D cluster visualization

- 📋 **Results & Export**
  - Segment insights with auto-labeling (High-Value, Regular, Budget-Conscious)
  - Download segmented data as CSV

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Streamlit | Web app framework |
| Pandas & NumPy | Data manipulation |
| Scikit-learn | K-Means, PCA, StandardScaler |
| Plotly | Interactive visualizations |
| Seaborn & Matplotlib | Additional plotting |

---

## 📁 Input Data Format

If uploading a CSV, it must include these columns:

| Column | Description |
|--------|-------------|
| `customer_id` | Unique customer identifier |
| `age` | Customer age |
| `annual_spending` | Total yearly spending ($) |
| `frequency_of_purchase` | Number of purchases per year |
| `avg_order_value` | Average value per order ($) |
| `customer_lifetime_months` | How long they've been a customer |
| `last_purchase_days` | Days since last purchase |

---

## ⚙️ How to Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/your-username/customer-segmentation-tool.git
cd customer-segmentation-tool

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

---

## 📦 Requirements

```
streamlit
pandas
numpy
plotly
scikit-learn
seaborn
matplotlib
```

---

## 📸 App Pages

1. **Data Input** — Upload, generate, or manually enter customer data
2. **Data Analysis** — Visual EDA with charts and correlation matrix
3. **Customer Segmentation** — Run K-Means and visualize clusters
4. **Results** — View segment insights and export CSV

---

## 💡 How It Works

1. Customer features are **standardized** using `StandardScaler`
2. **K-Means clustering** groups customers based on behavioral similarity
3. **PCA (Principal Component Analysis)** reduces dimensions for 2D visualization
4. **Silhouette Score** measures how well-separated the clusters are
5. Clusters are auto-labeled based on average spending patterns

---

## 📊 Customer Segments Identified

| Segment | Description |
|---------|-------------|
| 💎 High-Value | High spending, frequent buyers |
| ⭐ Regular | Moderate spending, steady buyers |
| 🌱 Budget-Conscious | Low spending, growth potential |
