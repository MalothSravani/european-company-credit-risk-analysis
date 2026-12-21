# European Company Credit Risk Analysis

An end-to-end data analytics and machine learning project that explores the financial health of European companies, identifies high-risk businesses, and presents insights through an interactive Streamlit dashboard.

## Project Overview

Understanding corporate financial risk is important for financial institutions when evaluating businesses and making informed credit-related decisions.

This project analyzes financial data from European companies covering **2015–2020**. It explores financial indicators, examines historical credit-risk ratings, identifies patterns across countries and sectors, and develops a machine learning classification model to distinguish between low-risk and high-risk company records.

An interactive Streamlit dashboard makes the analysis accessible through visualizations, country-level comparisons, company-level exploration, and model evaluation metrics.

## Objectives

- Analyze financial performance across European companies.
- Explore credit-risk rating distributions and trends.
- Identify countries and business segments with higher concentrations of risk.
- Examine relationships between financial indicators.
- Develop a machine learning model to classify company records into low-risk and high-risk categories.
- Evaluate model performance using classification and ranking metrics.
- Build an interactive dashboard for exploring the results.

## Dataset

The project uses European company financial data covering six financial years, from 2015 to 2020.

**Dataset overview**

| Attribute | Details |
|---|---|
| Geographic coverage | European companies |
| Time period | 2015–2020 |
| Total records | 121,253 |
| Number of source sheets | 6 |
| Financial indicators | Turnover, EBIT, PLTax, leverage, ROE, total assets |
| Additional attributes | Country, region, company name, NACE code, sector |
| Credit-risk indicator | MScore ratings |

### Key Financial Indicators

- **Turnover:** Used to examine company revenue trends.
- **EBIT:** Used to assess operating performance.
- **PLTax:** Financial indicator provided in the source dataset.
- **Leverage:** Used to examine the relationship between debt and financial structure.
- **ROE:** Used to examine returns relative to equity.
- **Total Assets:** Used to explore company asset size.

## Risk Classification

The dataset contains MScore ratings. For this project, these ratings are grouped into two categories:

| Risk category | MScore ratings | Encoded value |
|---|---|---:|
| Low Risk | AAA, AA, A, BBB, BB, B | 0 |
| High Risk | CCC, CC, C, D | 1 |

The classification target is derived from the MScore rating.

**Important:** This is a rating-derived risk classification, not an observed loan-default label or a calibrated probability of default.

## Exploratory Data Analysis

The exploratory analysis focuses on:

- Distribution of credit-risk ratings.
- Overall low-risk and high-risk company records.
- Country-wise high-risk proportions.
- Financial performance across source groups.
- Comparison of financial indicators across risk categories.
- Correlation analysis of financial variables.
- Historical trends in financial indicators and MScore ratings.

## Machine Learning Approach

A Random Forest Classifier was developed to identify high-risk company records using financial indicators.

### Model Features

The model uses the following 2019 financial indicators:

- Turnover.2019
- EBIT.2019
- PLTax.2019
- Leverage.2019
- ROE.2019
- TAsset.2019

The previous-year MScore rating is excluded from this financial-only model.

### Data Preparation

- Missing numerical values are handled using median imputation.
- The imputer is fitted using training data.
- Data is divided by source-sheet groups for model development and evaluation.
- A classification threshold is selected using validation performance.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Number of estimators | 200 |
| Maximum depth | 15 |
| Minimum samples per leaf | 5 |
| Class weight | Balanced |
| Random state | 42 |
| Classification threshold | 0.35 |

## Model Performance

The following results were obtained on the final evaluation partition:

| Metric | Result |
|---|---:|
| Accuracy | 86.1% |
| High-risk Precision | 53.2% |
| High-risk Recall | 51.6% |
| High-risk F1-score | 52.4% |
| ROC-AUC | 82.4% |
| PR-AUC | 55.5% |
| Balanced Accuracy | 71.8% |

### Confusion Matrix

| | Predicted Low Risk | Predicted High Risk |
|---|---:|---:|
| Actual Low Risk | 16,671 | 1,429 |
| Actual High Risk | 1,527 | 1,627 |

### Interpretation

The model achieves an accuracy of approximately 86.1%. However, accuracy alone does not adequately describe its ability to identify high-risk records.

The high-risk recall of 51.6% indicates that the model identifies approximately half of the actual high-risk records in the evaluation partition.

This highlights the importance of examining precision, recall, F1-score, ROC-AUC, and PR-AUC rather than relying only on accuracy.

**Evaluation note:** The final partition was used in earlier exploratory experiments before the formal validation workflow. Therefore, these results should not be interpreted as performance on a completely untouched independent test set.

## Interactive Dashboard

The project includes a Streamlit dashboard designed to make the analysis easier to explore.

### Dashboard Features

1. **Key Performance Indicators**
   - Total company records.
   - Low-risk and high-risk distribution.
   - Overall risk proportions.

2. **Credit Risk Analysis**
   - MScore rating distribution.
   - Low-risk versus high-risk comparison.

3. **Geographical Analysis**
   - Country-wise high-risk proportions.
   - Country-level company distribution.

4. **Financial Analysis**
   - Financial indicator comparisons.
   - Boxplots across risk categories.
   - Financial correlation heatmap.

5. **Executive Insights**
   - Overall high-risk share.
   - Country with the highest high-risk share.
   - Country with the largest number of records.
   - Most common MScore rating.

6. **Company Explorer**
   - Search and filter company records.
   - Explore financial indicators.
   - Inspect historical financial trends from 2015 to 2020.
   - View historical MScore ratings.
   - Download filtered company records as CSV.

7. **Model Evaluation**
   - Classification metrics.
   - Confusion matrix.
   - Model performance interpretation.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Data Visualization | Plotly, Matplotlib |
| Dashboard | Streamlit |
| Development Environment | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Project Structure

```text
credit-risk-analysis/
│
├── data/
│   └── processed/
│       └── credit_risk_combined.csv
│
├── datasets/
│
├── notebooks/
│
├── reports/
│   └── final_test_predictions.csv
│
├── src/
│
├── scripts/
│
├── presentation/
│
├── dashboard.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
```

### 2. Navigate to the project directory

```bash
cd credit-risk-analysis
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit dashboard

```bash
streamlit run dashboard.py
```

The dashboard will open in your browser, usually at:

```text
http://localhost:8501
```

## Future Improvements

- Evaluate additional machine learning algorithms such as Logistic Regression, XGBoost, and Gradient Boosting.
- Improve high-risk recall while maintaining an appropriate precision-recall balance.
- Perform more robust validation using company-level grouping where reliable entity identifiers are available.
- Investigate explainability techniques such as SHAP.
- Explore temporal validation using different financial years.
- Improve the dashboard with additional financial-risk indicators.
- Deploy the dashboard publicly using Streamlit Community Cloud.

## Limitations

- The target variable is derived from MScore ratings rather than actual observed defaults.
- The model's predictions should not be treated as calibrated default probabilities.
- Company names are not globally unique identifiers, so company-level generalization is not established.
- The reported final evaluation partition was previously explored and is not a completely untouched test set.
- Feature importance indicates model reliance, not causal relationships.

## Disclaimer

This project is developed for educational, analytical, and demonstration purposes. Its classifications are based on the available dataset and the chosen MScore mapping. The model is not intended to replace professional credit assessment, financial due diligence, or institutional risk-management processes.

## Author

**Maloth Sravani**

GitHub: [https://github.com/MalothSravani](https://github.com/)
Live Demo: https://european-company-credit-risk-analysis-w5dffytfdwfzp4xhrhpaib.streamlit.app/



---

*Built with Python, Machine Learning, and Streamlit.*
