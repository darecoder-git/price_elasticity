def estimate_elasticity(model,row,features,price_delta=0.05):

    base_price = row["price"]

    base_demand = model.predict(row[features].values.reshape(1, -1))[0]

    perturbed = row.copy()
    perturbed["price"] = base_price * (1 + price_delta)

    new_demand = model.predict(
        perturbed[features].values.reshape(1, -1)
    )[0]

    elasticity = (
        (new_demand - base_demand) / base_demand
    ) / price_delta

    return elasticity, base_demand, new_demand



import numpy as np

def find_optimal_price(
    model,
    row,
    features,
    price_min_factor=0.7,
    price_max_factor=1.4,
    steps=40,
):
    base_price = row["price"]

    prices = np.linspace(
        base_price * price_min_factor,
        base_price * price_max_factor,
        steps,
    )

    demands = []
    revenues = []

    for p in prices:
        temp = row.copy()
        temp["price"] = p

        demand = model.predict(
            temp[features].values.reshape(1, -1)
        )[0]

        revenue = demand * p

        demands.append(demand)
        revenues.append(revenue)

    best_idx = np.argmax(revenues)

    return (
        prices[best_idx],
        demands[best_idx],
        revenues[best_idx],
        prices,
        demands,
        revenues,
    )
