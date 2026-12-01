# ML Capstone Project — Customer Transactions Analysis

## Project overview
This project applies the complete machine-learning workflow to a deliberately messy e-commerce dataset. It covers data inspection, data cleaning, exploratory analysis, preprocessing, three model types, evaluation, visualisation, and documentation.

### Required machine-learning tasks
1. **Regression — Linear Regression:** estimate the capped transaction unit price (`unit_price_capped`).
2. **Classification — Decision Tree:** predict whether a transaction is Completed or Not Completed. The submitted instructor-adjusted setting is `max_depth=5`.
3. **Clustering — K-Means:** group customers using profile and aggregated transaction-behaviour features. The selected number of clusters is K=4.

## Dataset and source
The project uses the two original CSV files from the [Messy E-commerce Dataset on Kaggle](https://www.kaggle.com/datasets/saidnizam/messy-e-commerce-dataset/data?hl=ar-EG):
- `data/customers.csv` — 1,010 rows × 9 columns.
- `data/transactions.csv` — 8,199 rows × 10 columns.

The original files are preserved unchanged. The tables are joined by `customer_id`.

## Repository structure
```text
ML-Capstone-Project/
├── data/
│   ├── customers.csv
│   ├── transactions.csv
│   ├── cleaned_transactions.csv
│   └── customer_clusters.csv
├── notebooks/
│   └── ML_Capstone_Project.ipynb
├── results/
│   ├── model_metrics.csv
│   ├── eda_distributions.png
│   ├── regression_actual_vs_predicted.png
│   ├── classification_confusion_matrix.png
│   ├── elbow_method.png
│   └── customer_clusters.png
├── README.md
└── project_report.pdf
```

## Data-quality issues found and treatment
The initial inspection identified:
- 10 exact duplicate customer records.
- 56 missing age values.
- 54 missing state values.
- 426 missing discount values.
- 4,916 missing review-text values.
- 697 transactions dated before the associated customer's signup date.
- 100 unit-price outliers identified using the IQR rule.

Treatment:
- Removed exact duplicate customer rows.
- Converted phone numbers to text and excluded direct identifiers from model features.
- Imputed age using the median (42) and state using the mode (Banten).
- Imputed missing discounts using the median (25); replaced missing review text with `No review`.
- Parsed dates and removed 697 pre-signup transactions because they violate the customer timeline.
- Capped unit-price outliers at the IQR bounds (0 to 726,500).
- Preserved the original raw CSV files and saved the cleaned analysis data separately.

After cleaning, 7,502 transaction rows remain for transaction-level modelling. Customer clustering uses 1,000 unique customers.

## Model results
All values below are from the notebook execution included in this package.

| Task | Metric | Result |
|---|---|---:|
| Linear Regression | MSE | 19,931,948,554.31 |
| Linear Regression | RMSE | 141,180.55 |
| Linear Regression | R² | 0.0325 |
| Decision Tree (`max_depth=5`) | Accuracy | 0.8461 |
| Decision Tree | Precision (Completed) | 0.8510 |
| Decision Tree | Recall (Completed) | 0.9930 |
| Decision Tree | Recall (Not Completed) | 0.0089 |
| Majority-class baseline | Accuracy | 0.8508 |
| K-Means | K | 4 |
| K-Means | Silhouette Score | 0.1430 |

### Important interpretation
The classification confusion matrix uses rows = actual `[Not Completed, Completed]` and columns = predicted `[Not Completed, Completed]`:

```text
[[   2, 222],
 [   9, 1268]]
```

Although the Decision Tree accuracy is 84.61%, its recall for Not Completed transactions is only 0.89%. The majority-class baseline reaches 85.08%, so the classifier does **not** demonstrate strong predictive performance. This limitation is reported transparently rather than hiding it behind accuracy.

The Regression R² of 0.0325 indicates that the selected predictors explain only a small share of unit-price variation. The K-Means Silhouette Score of 0.1430 indicates overlapping clusters. The project demonstrates the required workflow and data-cleaning process; the metrics should not be described as high-performing models.

**Regression feature note:** `transaction_status` is included in the notebook's regression predictors. Since status may only be known after a transaction, this limits interpretation for real-time price estimation. The classification target itself is excluded from classification predictors.

## How to run
### Google Colab
1. Open the notebook using the Colab link below.
2. If prompted, upload `customers.csv` and `transactions.csv` from the `data/` folder.
3. Run all cells from top to bottom.
4. Confirm that the `data/` and `results/` outputs are created.

### Local
Install the libraries:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
```
From the project root, launch Jupyter and open `notebooks/ML_Capstone_Project.ipynb`.

## Submission links
- **Google Colab notebook:** https://colab.research.google.com/drive/1nEwJd3nYxjPEmps8ctKvX-6g--mdGIGX?usp=sharing
- **GitHub repository:** https://github.com/whydhlmy58-dot/ML-Capstone-Project-Final
- **Dataset source:** https://www.kaggle.com/datasets/saidnizam/messy-e-commerce-dataset/data?hl=ar-EG

Before submission, set Colab access to **Anyone with the link — Viewer** (or explicitly grant the grading team access), then test the link in a private/incognito browser window. The local package cannot verify Google's sharing permissions.
