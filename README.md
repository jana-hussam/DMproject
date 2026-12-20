# Retail Analytics Dashboard - Customer Behavior & Market Basket Analysis

Streamlit dashboard for the Data Mining project (outlier detection,
clustering and association rules on the UCI Online Retail dataset).

## Run

```
pip install -r requirements.txt
streamlit run app.py
```

Keep the hidden `.streamlit/config.toml` file next to `app.py`: it sets the
dark theme the design is built for.

## Folder structure

```
DMproject/
├── app.py
├── requirements.txt
├── README.md
├── .streamlit/config.toml
└── data/purchase_data.csv
```

## Data

Put the cleaned file produced by the notebook at `data/purchase_data.csv`,
or choose **Upload CSV** in the sidebar. An uploaded CSV must contain the
original Online Retail columns: InvoiceNo, StockCode, Description, Quantity,
InvoiceDate, UnitPrice, CustomerID, Country. The app cleans it with the same
steps as the notebook.

Original dataset: https://archive.ics.uci.edu/dataset/352/online-retail
Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5BW33 (CC BY 4.0)

## Pages

| Page | What it does |
|---|---|
| Overview | KPIs, revenue trend with rolling mean and control limits, orders by weekday and hour, top products, price-vs-volume bubbles, world map, market share pie, treemap, animated monthly country race, Lorenz curve, RFM distributions, histogram, Q-Q plot, box plots |
| Customer Segments | K-Means or Hierarchical clustering on RFM. Parameters: k, scaling, log-Monetary, linkage. Shows SSE, Silhouette, Davies-Bouldin, 3D view, bubble plot, radar, heatmap, sizes, elbow or dendrogram |
| Outlier Radar | Z-Score, Standard Deviation or IQR on Recency, Frequency or Monetary. Shows score plot with threshold, scatter, box plot, method comparison, outlier table |
| Market Basket | Apriori with country, top-N products, min support, min confidence, min lift and max length. Shows rules (support, confidence, lift), top rules, bubble chart, network graph, frequent itemsets |
| Model Comparison | Bar charts comparing outlier methods, K-Means vs Hierarchical and the effect of scaling |

Every result table can be downloaded as CSV.
