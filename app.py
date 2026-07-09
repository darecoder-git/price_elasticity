from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

try:
    from src.model import FEATURES, prepare_features, train_demand_model
    from src.elasticity import estimate_elasticity, find_optimal_price
except ImportError:  # pragma: no cover - fallback for direct script execution
    from .src.model import FEATURES, prepare_features, train_demand_model
    from .src.elasticity import estimate_elasticity, find_optimal_price

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "synthetic_sales.csv"


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    prepared_df = prepare_features(df)
    if prepared_df.empty:
        raise ValueError("No usable rows remained after feature engineering.")
    return prepared_df


@st.cache_resource
def build_model(df):
    return train_demand_model(df)


def main():
    st.set_page_config(page_title="Price Elasticity Simulator", layout="wide")
    st.title("📊 ML-Based Price Elasticity Simulator")
    st.caption("Explore how pricing and promotions influence demand and estimate a revenue-maximizing price.")

    try:
        df = load_data()
    except Exception as exc:
        st.error(f"Unable to load the training data: {exc}")
        st.info("Make sure the dataset exists at data/synthetic_sales.csv and contains date, product_id, price, units_sold, and promotion columns.")
        return

    try:
        model = build_model(df)
    except Exception as exc:
        st.error(f"Unable to train the demand model: {exc}")
        return

    st.sidebar.header("Scenario Controls")
    st.sidebar.metric("Products", df["product_id"].nunique())
    st.sidebar.metric("Historical Rows", len(df))
    st.sidebar.caption("Adjust the price below to see how demand and revenue shift.")

    product_id = st.sidebar.selectbox("Select Product", sorted(df["product_id"].unique()))
    product_df = df[df["product_id"] == product_id]
    if product_df.empty:
        st.error("No data available for the selected product.")
        return

    latest = product_df.iloc[-1]
    min_price = max(float(product_df["price"].min()), 1.0)
    max_price = max(float(product_df["price"].max() * 1.5), min_price + 1.0)
    price = st.sidebar.slider("Set Price", min_price, max_price, float(latest["price"]), step=0.5)
    promotion = st.sidebar.checkbox("Promotion Active", bool(int(latest["promotion"])))

    scenario = latest.copy()
    scenario["price"] = price
    scenario["promotion"] = int(promotion)

    predicted_demand = max(float(model.predict(scenario[FEATURES].values.reshape(1, -1))[0]), 0.0)
    revenue = price * predicted_demand
    elasticity, _, _ = estimate_elasticity(model, scenario, FEATURES)
    opt_price, _, opt_revenue, _, _, _ = find_optimal_price(model, scenario, FEATURES)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Predicted Demand", f"{predicted_demand:.0f}")
    col2.metric("Expected Revenue", f"${revenue:,.2f}")
    col3.metric("Elasticity", f"{elasticity:.2f}")
    col4.metric("Recommended Price", f"${opt_price:.2f}")

    curve_prices = np.linspace(max(price * 0.7, 1.0), max(price * 1.3, 2.0), 25)
    curve_demands = []
    for p in curve_prices:
        temp = scenario.copy()
        temp["price"] = p
        demand = max(float(model.predict(temp[FEATURES].values.reshape(1, -1))[0]), 0.0)
        curve_demands.append(demand)

    curve_df = pd.DataFrame({"Price": curve_prices, "Demand": curve_demands})

    import plotly.express as px

    st.subheader("📈 Demand vs Price")
    fig = px.line(
        curve_df,
        x="Price",
        y="Demand",
        markers=True,
        labels={"Price": "Price ($)", "Demand": "Units Sold"},
    )
    fig.add_vline(
        x=opt_price,
        line_width=3,
        line_dash="dash",
        line_color="red",
        annotation_text="Recommended Price",
        annotation_position="top",
    )
    fig.update_layout(height=450, hovermode="x unified", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)
    st.success(
        f"💡 Revenue-maximizing price ≈ **${opt_price:.2f}** | "
        f"Expected Revenue ≈ **${opt_revenue:,.2f}**"
    )


if __name__ == "__main__":
    main()
