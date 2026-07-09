import pandas as pd
import numpy as np




def generate_synthetic_data(
    n_products=10,
    n_days=365,
    seed=42
):
    np.random.seed(seed)
    data = []

    dates = pd.date_range("2023-01-01", periods=n_days)

    for product_id in range(n_products):
        base_demand = np.random.uniform(80, 200)
        base_price = np.random.uniform(10, 30)

        # True elasticity (hidden from model)
        elasticity = np.random.uniform(-2.5, -0.3)

        for date in dates:
            promo = np.random.binomial(1, 0.1)
            seasonal = 1 + 0.2 * np.sin(2 * np.pi * date.dayofyear / 365)

            price = base_price * (1 - 0.2 * promo)
            noise = np.random.normal(0, 5)

            demand = (
                base_demand
                * (price / base_price) ** elasticity
                * seasonal
                + noise
            )

            data.append([
                date,
                product_id,
                round(price, 2),
                max(demand, 0),
                promo
            ])

    df = pd.DataFrame(
        data,
        columns=[
            "date",
            "product_id",
            "price",
            "units_sold",
            "promotion"
        ]
    )

    return df


if __name__ == "__main__":
    df = generate_synthetic_data()
    df.to_csv("synthetic_sales.csv", index=False)
    print("Synthetic data generated: synthetic_sales.csv")
