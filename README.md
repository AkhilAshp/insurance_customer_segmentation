# Insurance Customer Segmentation Project

This project performs customer segmentation analysis on insurance customer data using various clustering techniques like KMeans and DBSCAN.

## Project Structure

```
insurance_customer/
│
├── data/               # Raw and processed data
├── notebooks/          # Jupyter notebooks for analysis
├── src/               # Source code
├── models/            # Saved model files
├── reports/          # Generated analysis reports
├── visualizations/   # Generated figures and plots
└── requirements.txt  # Project dependencies
```

## Setup

1. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Place the insurance dataset in the `data` folder
2. Run the notebooks in the following order:
   - 01_data_exploration.ipynb
   - 02_preprocessing.ipynb
   - 03_clustering_analysis.ipynb
   - 04_customer_insights.ipynb

## Analysis Pipeline

1. Data Preprocessing
   - Feature scaling
   - Categorical encoding
   - Dimensionality reduction

2. Clustering Analysis
   - KMeans clustering
   - DBSCAN clustering
   - Model evaluation using silhouette scores

3. Customer Insights
   - Cluster interpretation
   - Business recommendations