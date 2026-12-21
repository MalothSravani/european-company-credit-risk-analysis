
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Credit Risk Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 European Company Credit Risk Analysis")

st.markdown(
    "An interactive dashboard to explore company financial "
    "indicators, historical trends and MScore-based credit risk."
)

ROOT = Path(__file__).resolve().parent

DATA_PATH = (
    ROOT / "data" / "processed" / "credit_risk_combined.csv"
)

PREDICTIONS_PATH = (
    ROOT / "reports" / "final_test_predictions.csv"
)


# ==================================================
# 2. LOAD DATA
# ==================================================

@st.cache_data
def load_data(path):
    return pd.read_csv(path)


if not DATA_PATH.exists():
    st.error(f"Dataset not found: {DATA_PATH}")
    st.info(
        "Run python scripts/prepare_data.py "
        "from your project root."
    )
    st.stop()

df = load_data(DATA_PATH)


# ==================================================
# 3. CREATE RISK FLAG FROM MSCORE
# ==================================================

if "MScore.2020" not in df.columns:
    st.error("MScore.2020 column is missing.")
    st.stop()

risk_mapping = {
    "AAA": 0,
    "AA": 0,
    "A": 0,
    "BBB": 0,
    "BB": 0,
    "B": 0,
    "CCC": 1,
    "CC": 1,
    "C": 1,
    "D": 1
}

df["Risk_Flag"] = (
    df["MScore.2020"]
    .astype("string")
    .str.strip()
    .str.upper()
    .map(risk_mapping)
)

if df["Risk_Flag"].isna().any():
    st.error(
        "Some MScore ratings are missing or unmapped. "
        "Please check the MScore.2020 column."
    )
    st.stop()

df["Risk_Flag"] = df["Risk_Flag"].astype(int)


# ==================================================
# 4. SIDEBAR FILTERS
# ==================================================

st.sidebar.header("Dashboard Filters")

filtered_df = df.copy()

if "Country" in filtered_df.columns:

    countries = sorted(
        filtered_df["Country"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_countries = st.sidebar.multiselect(
        "Select Country",
        countries,
        default=countries
    )

    filtered_df = filtered_df[
        filtered_df["Country"].astype(str).isin(
            selected_countries
        )
    ]


if "_source_sheet" in filtered_df.columns:

    sheets = sorted(
        filtered_df["_source_sheet"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_sheets = st.sidebar.multiselect(
        "Select Source Sheet",
        sheets,
        default=sheets
    )

    filtered_df = filtered_df[
        filtered_df["_source_sheet"].astype(str).isin(
            selected_sheets
        )
    ]


if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()


# ==================================================
# 5. KEY PERFORMANCE INDICATORS
# ==================================================

st.subheader("Key Performance Indicators")

total_records = len(filtered_df)

high_risk_count = int(
    (filtered_df["Risk_Flag"] == 1).sum()
)

low_risk_count = int(
    (filtered_df["Risk_Flag"] == 0).sum()
)

high_risk_percentage = (
    high_risk_count / total_records * 100
)

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Total Records",
    f"{total_records:,}"
)

col2.metric(
    "Low-Risk Records",
    f"{low_risk_count:,}"
)

col3.metric(
    "High-Risk Records",
    f"{high_risk_count:,}"
)

col4.metric(
    "High-Risk Share",
    f"{high_risk_percentage:.2f}%"
)

st.divider()


# ==================================================
# 6. RISK DISTRIBUTION
# ==================================================

st.subheader("Risk Distribution")

risk_counts = (
    filtered_df["Risk_Flag"]
    .map({
        0: "Low Risk",
        1: "High Risk"
    })
    .value_counts()
    .reindex(
        ["Low Risk", "High Risk"],
        fill_value=0
    )
    .rename_axis("Risk Category")
    .reset_index(name="Count")
)

col1, col2 = st.columns(2)

with col1:

    fig = px.pie(
        risk_counts,
        names="Risk Category",
        values="Count",
        title="Low Risk vs High Risk",
        hole=0.4
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


with col2:

    rating_order = [
        "AAA", "AA", "A", "BBB", "BB",
        "B", "CCC", "CC", "C", "D"
    ]

    mscore_counts = (
        filtered_df["MScore.2020"]
        .value_counts()
        .reindex(rating_order, fill_value=0)
        .rename_axis("MScore Rating")
        .reset_index(name="Count")
    )

    fig = px.bar(
        mscore_counts,
        x="MScore Rating",
        y="Count",
        title="MScore Rating Distribution",
        text="Count"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

st.divider()


# ==================================================
# 7. COUNTRY-WISE RISK ANALYSIS
# ==================================================

st.subheader("Country-wise High-Risk Analysis")

if "Country" in filtered_df.columns:

    country_risk = (
        filtered_df.groupby("Country")["Risk_Flag"]
        .agg(
            Total_Records="count",
            High_Risk_Records="sum",
            High_Risk_Share="mean"
        )
        .reset_index()
    )

    country_risk["High_Risk_Share"] *= 100

    country_risk = country_risk.sort_values(
        "High_Risk_Share",
        ascending=False
    )

    fig = px.bar(
        country_risk.head(20),
        x="Country",
        y="High_Risk_Share",
        title="Top 20 Countries by High-Risk Share",
        hover_data=[
            "Total_Records",
            "High_Risk_Records"
        ],
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        country_risk,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Country column is unavailable.")

st.divider()


# ==================================================
# 8. SOURCE SHEET ANALYSIS
# ==================================================

st.subheader("Risk Distribution Across Source Sheets")

if "_source_sheet" in filtered_df.columns:

    sheet_risk = (
        filtered_df.groupby("_source_sheet")["Risk_Flag"]
        .agg(
            Total_Records="count",
            High_Risk_Records="sum",
            High_Risk_Share="mean"
        )
        .reset_index()
    )

    sheet_risk["High_Risk_Share"] *= 100

    fig = px.bar(
        sheet_risk,
        x="_source_sheet",
        y="High_Risk_Share",
        title="High-Risk Share by Source Sheet",
        text_auto=".2f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        sheet_risk,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Source sheet column is unavailable.")

st.divider()


# ==================================================
# 9. FINANCIAL INDICATOR ANALYSIS
# ==================================================

st.subheader("Financial Indicator Analysis")

financial_features = [
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019"
]

available_features = [
    col for col in financial_features
    if col in filtered_df.columns
]

if available_features:

    selected_feature = st.selectbox(
        "Choose Financial Indicator",
        available_features
    )

    plot_df = filtered_df[
        [selected_feature, "Risk_Flag"]
    ].copy()

    plot_df[selected_feature] = pd.to_numeric(
        plot_df[selected_feature],
        errors="coerce"
    )

    plot_df = plot_df.dropna()

    if not plot_df.empty:

        lower = plot_df[selected_feature].quantile(0.01)
        upper = plot_df[selected_feature].quantile(0.99)

        # Clipping is only for visualization.
        # Original dataset values remain unchanged.

        plot_df = plot_df[
            plot_df[selected_feature].between(
                lower,
                upper
            )
        ]

        plot_df["Risk Category"] = (
            plot_df["Risk_Flag"]
            .map({
                0: "Low Risk",
                1: "High Risk"
            })
        )

        fig = px.box(
            plot_df,
            x="Risk Category",
            y=selected_feature,
            color="Risk Category",
            title=f"{selected_feature} by Risk Category"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    else:
        st.warning(
            "No valid numeric values are available "
            "for this financial indicator."
        )

else:
    st.warning(
        "No financial indicator columns were found."
    )


# ==================================================
# 10. FINANCIAL CORRELATION HEATMAP
# ==================================================

st.subheader("Financial Indicator Correlation Heatmap")

correlation_features = [
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019"
]

available_correlation_features = [
    col for col in correlation_features
    if col in filtered_df.columns
]

if len(available_correlation_features) >= 2:

    correlation_df = filtered_df[
        available_correlation_features
    ].apply(
        pd.to_numeric,
        errors="coerce"
    )

    correlation_matrix = correlation_df.corr(
        method="pearson"
    )

    fig = px.imshow(
        correlation_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Between Financial Indicators",
        aspect="auto"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Correlation ranges from -1 to +1. "
        "Positive values indicate positive linear association, "
        "while negative values indicate negative linear association. "
        "Correlation does not imply causation."
    )

else:

    st.info(
        "At least two financial indicators are required "
        "to calculate correlations."
    )

st.divider()


# ==================================================
# 11. EXECUTIVE INSIGHTS
# ==================================================

st.subheader("Executive Insights")

st.markdown(
    "Key observations generated from the selected dataset."
)

overall_risk = (
    filtered_df["Risk_Flag"].mean() * 100
)

col1, col2 = st.columns(2)

col1.metric(
    "Overall High-Risk Share",
    f"{overall_risk:.2f}%"
)

if "Country" in filtered_df.columns:

    country_insights = (
        filtered_df.groupby("Country")["Risk_Flag"]
        .agg(["count", "sum", "mean"])
        .reset_index()
    )

    country_insights["mean"] *= 100

    if not country_insights.empty:

        highest_risk_country = country_insights.loc[
            country_insights["mean"].idxmax()
        ]

        largest_country = country_insights.loc[
            country_insights["count"].idxmax()
        ]

        col2.metric(
            "Highest High-Risk Share",
            str(highest_risk_country["Country"]),
            f"{highest_risk_country['mean']:.2f}%"
        )

        st.info(
            f"{highest_risk_country['Country']} has the highest "
            f"observed high-risk share "
            f"({highest_risk_country['mean']:.2f}%) "
            "among the selected countries."
        )

        st.info(
            f"{largest_country['Country']} has the largest number "
            f"of records ({int(largest_country['count']):,}) "
            "in the current selection."
        )


most_common_rating = (
    filtered_df["MScore.2020"].mode()
)

if not most_common_rating.empty:

    st.write(
        f"**Most common MScore rating:** "
        f"{most_common_rating.iloc[0]}"
    )


# Financial comparison

st.markdown("### Financial Indicator Comparison")

comparison_features = [
    feature for feature in financial_features
    if feature in filtered_df.columns
]

comparison_data = []

for feature in comparison_features:

    values = pd.to_numeric(
        filtered_df[feature],
        errors="coerce"
    )

    temp = pd.DataFrame({
        "Risk Category": filtered_df["Risk_Flag"],
        "Value": values
    }).dropna()

    low_median = temp.loc[
        temp["Risk Category"] == 0,
        "Value"
    ].median()

    high_median = temp.loc[
        temp["Risk Category"] == 1,
        "Value"
    ].median()

    comparison_data.append({
        "Financial Indicator": feature,
        "Low-Risk Median": low_median,
        "High-Risk Median": high_median
    })

comparison_df = pd.DataFrame(comparison_data)

if not comparison_df.empty:

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

st.caption(
    "Median comparisons are descriptive and do not establish "
    "that a financial indicator causes credit risk."
)

st.divider()


# ==================================================
# 12. COMPANY EXPLORER
# ==================================================

st.subheader("Company Explorer")

st.markdown(
    "Search, filter and inspect individual company records."
)

explorer_df = filtered_df.copy()


# Company name search

search_text = st.text_input(
    "Search Company Name",
    placeholder="Enter company name..."
)

if search_text:

    explorer_df = explorer_df[
        explorer_df["Company name"]
        .astype(str)
        .str.contains(
            search_text,
            case=False,
            na=False
        )
    ]


# Country filter

if "Country" in explorer_df.columns:

    available_countries = sorted(
        explorer_df["Country"]
        .dropna()
        .astype(str)
        .unique()
    )

    selected_country = st.selectbox(
        "Filter by Country",
        ["All Countries"] + available_countries,
        key="explorer_country"
    )

    if selected_country != "All Countries":

        explorer_df = explorer_df[
            explorer_df["Country"].astype(str)
            == selected_country
        ]


# Risk category filter

selected_risk = st.selectbox(
    "Filter by Risk Category",
    ["All Categories", "Low Risk", "High Risk"],
    key="explorer_risk"
)

if selected_risk == "Low Risk":

    explorer_df = explorer_df[
        explorer_df["Risk_Flag"] == 0
    ]

elif selected_risk == "High Risk":

    explorer_df = explorer_df[
        explorer_df["Risk_Flag"] == 1
    ]


# Display matching records

st.write(
    f"**Matching records:** {len(explorer_df):,}"
)

display_columns = [
    "Company name",
    "Country",
    "Region",
    "Sector 1",
    "Sector 2",
    "NACE code",
    "MScore.2020",
    "Risk_Flag",
    "Turnover.2019",
    "EBIT.2019",
    "PLTax.2019",
    "Leverage.2019",
    "ROE.2019",
    "TAsset.2019"
]

display_columns = [
    col for col in display_columns
    if col in explorer_df.columns
]

if not explorer_df.empty:

    explorer_display = explorer_df[
        display_columns
    ].copy()

    explorer_display["Risk Category"] = (
        explorer_display["Risk_Flag"]
        .map({
            0: "Low Risk",
            1: "High Risk"
        })
    )

    st.dataframe(
        explorer_display,
        use_container_width=True,
        hide_index=True
    )

    # ==================================================
    # NEW FEATURE: DOWNLOAD FILTERED COMPANY RECORDS
    # ==================================================

    csv_data = explorer_display.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="📥 Download Company Records (CSV)",
        data=csv_data,
        file_name="credit_risk_company_records.csv",
        mime="text/csv",
        key="download_company_records"
    )

else:

    st.warning(
        "No company records match your search and filters."
    )


# Individual company details

if not explorer_df.empty:

    st.markdown("### Individual Company Details")

    record_options = explorer_df.index.tolist()

    def format_record(idx):

        record = explorer_df.loc[idx]

        return (
            f"{record['Company name']} | "
            f"{record['Country']} | "
            f"{record['Region']} | "
            f"Record {idx}"
        )

    selected_record = st.selectbox(
        "Select a Company Record",
        record_options,
        format_func=format_record,
        key="company_record"
    )

    record = explorer_df.loc[selected_record]

    # Company information

    st.markdown("#### Company Information")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Company",
        str(record["Company name"])
    )

    col2.metric(
        "Country",
        str(record["Country"])
    )

    col3.metric(
        "MScore Rating",
        str(record["MScore.2020"])
    )

    risk_category = (
        "High Risk"
        if record["Risk_Flag"] == 1
        else "Low Risk"
    )

    st.markdown(
        f"**Risk Classification:** {risk_category}"
    )


    # Industry information

    st.markdown("#### Industry Information")

    col1, col2, col3 = st.columns(3)

    col1.write(
        f"**Region:** {record['Region']}"
    )

    col2.write(
        f"**Sector 1:** {record['Sector 1']}"
    )

    col3.write(
        f"**Sector 2:** {record['Sector 2']}"
    )

    st.write(
        f"**NACE Code:** {record['NACE code']}"
    )


    # Financial indicators for 2019

    st.markdown("#### Financial Indicators (2019)")

    financial_columns = [
        "Turnover.2019",
        "EBIT.2019",
        "PLTax.2019",
        "Leverage.2019",
        "ROE.2019",
        "TAsset.2019"
    ]

    metric_cols = st.columns(3)

    for i, col in enumerate(financial_columns):

        if col in record.index:

            value = pd.to_numeric(
                pd.Series([record[col]]),
                errors="coerce"
            ).iloc[0]

            display_value = (
                f"{value:,.2f}"
                if pd.notna(value)
                else "N/A"
            )

            metric_cols[i % 3].metric(
                col,
                display_value
            )


    # Historical financial trends

    st.markdown("#### Historical Financial Trends (2015–2020)")

    trend_features = [
        "Turnover",
        "EBIT",
        "PLTax",
        "Leverage",
        "ROE",
        "TAsset"
    ]

    available_trends = [
        feature for feature in trend_features
        if any(
            f"{feature}.{year}" in record.index
            for year in range(2015, 2021)
        )
    ]

    if available_trends:

        selected_trend = st.selectbox(
            "Choose Financial Indicator for Historical Trend",
            available_trends,
            key="historical_trend"
        )

        trend_data = []

        for year in range(2015, 2021):

            column_name = f"{selected_trend}.{year}"

            if column_name in record.index:

                value = pd.to_numeric(
                    pd.Series([record[column_name]]),
                    errors="coerce"
                ).iloc[0]

                if pd.notna(value):

                    trend_data.append({
                        "Year": year,
                        "Value": value
                    })

        trend_df = pd.DataFrame(trend_data)

        if not trend_df.empty:

            fig = px.line(
                trend_df,
                x="Year",
                y="Value",
                markers=True,
                title=f"{selected_trend} Trend (2015–2020)"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info(
                "No historical values are available "
                "for this financial indicator."
            )


    # Historical MScore ratings

    st.markdown("#### Historical MScore Ratings (2015–2020)")

    historical_mscore_columns = [
        f"MScore.{year}"
        for year in range(2015, 2021)
        if f"MScore.{year}" in record.index
    ]

    if historical_mscore_columns:

        historical_data = pd.DataFrame({
            "Year": [
                int(col.split(".")[1])
                for col in historical_mscore_columns
            ],
            "MScore Rating": [
                record[col]
                for col in historical_mscore_columns
            ]
        })

        st.dataframe(
            historical_data,
            use_container_width=True,
            hide_index=True
        )

else:

    st.info(
        "Search for a company to inspect its financial details."
    )

st.divider()


# ==================================================
# 13. MACHINE LEARNING MODEL EVALUATION
# ==================================================

st.subheader("Machine Learning Model Evaluation")

if PREDICTIONS_PATH.exists():

    predictions = pd.read_csv(PREDICTIONS_PATH)

    st.caption(
        "Evaluation metrics are calculated using saved "
        "held-out prediction results. Dashboard filters do not "
        "change these metrics."
    )

    required_columns = [
        "Actual",
        "Predicted",
        "High_Risk_Probability"
    ]

    missing = [
        col for col in required_columns
        if col not in predictions.columns
    ]

    if missing:

        st.error(
            f"Missing prediction columns: {missing}"
        )

    else:

        y_true = predictions["Actual"]
        y_pred = predictions["Predicted"]
        y_probability = predictions["High_Risk_Probability"]

        valid = (
            y_true.notna()
            & y_pred.notna()
            & y_probability.notna()
        )

        y_true = y_true[valid].astype(int)
        y_pred = y_pred[valid].astype(int)
        y_probability = y_probability[valid].astype(float)

        if len(y_true) == 0:

            st.warning(
                "No valid prediction records found."
            )

        else:

            accuracy = accuracy_score(
                y_true,
                y_pred
            )

            precision = precision_score(
                y_true,
                y_pred,
                zero_division=0
            )

            recall = recall_score(
                y_true,
                y_pred,
                zero_division=0
            )

            f1 = f1_score(
                y_true,
                y_pred,
                zero_division=0
            )

            if y_true.nunique() == 2:

                roc_auc = roc_auc_score(
                    y_true,
                    y_probability
                )

                pr_auc = average_precision_score(
                    y_true,
                    y_probability
                )

            else:

                roc_auc = None
                pr_auc = None


            # Model metrics

            st.markdown("### Model Performance Metrics")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Accuracy",
                f"{accuracy:.3f}"
            )

            col2.metric(
                "High-Risk Precision",
                f"{precision:.3f}"
            )

            col3.metric(
                "High-Risk Recall",
                f"{recall:.3f}"
            )

            col4, col5, col6 = st.columns(3)

            col4.metric(
                "F1 Score",
                f"{f1:.3f}"
            )

            col5.metric(
                "ROC-AUC",
                f"{roc_auc:.3f}" if roc_auc is not None else "N/A"
            )

            col6.metric(
                "PR-AUC",
                f"{pr_auc:.3f}" if pr_auc is not None else "N/A"
            )


            # Confusion matrix

            st.divider()

            st.markdown("### Confusion Matrix")

            cm = confusion_matrix(
                y_true,
                y_pred,
                labels=[0, 1]
            )

            fig = px.imshow(
                cm,
                text_auto=True,
                labels={
                    "x": "Predicted Risk",
                    "y": "Actual Risk",
                    "color": "Number of Records"
                },
                x=["Low Risk", "High Risk"],
                y=["Low Risk", "High Risk"],
                title="Actual vs Predicted Risk"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


            # Performance interpretation

            st.markdown("### Performance Interpretation")

            st.write(
                f"- The model correctly classified "
                f"{accuracy * 100:.2f}% of records."
            )

            st.write(
                f"- High-risk precision: "
                f"{precision * 100:.2f}%."
            )

            st.write(
                f"- High-risk recall: "
                f"{recall * 100:.2f}%."
            )

            st.write(
                f"- High-risk F1-score: {f1:.3f}."
            )

            st.caption(
                "Precision measures how many predicted high-risk "
                "records were actually high risk. Recall measures "
                "how many actual high-risk records the model found."
            )

else:

    st.info(
        "Model evaluation predictions were not found. "
        "Place final_test_predictions.csv inside the reports folder."
    )

st.divider()


# ==================================================
# 14. PROJECT DISCLAIMER
# ==================================================

st.subheader("Important Project Note")

st.warning(
    """
    This project defines high risk using the 2020 MScore rating.

    Low Risk:
    AAA, AA, A, BBB, BB, B

    High Risk:
    CCC, CC, C, D

    This is a rating-derived risk classification. It is not a
    verified loan-default prediction and does not represent a
    calibrated probability of default.

    Company names are not guaranteed to be unique identifiers.
    Individual records are distinguished using their available
    country, region and source-record context.
    """
)

st.caption(
    "European Company Credit Risk Analysis | "
    "Interactive Data Analytics Dashboard"
)
