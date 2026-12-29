"""Separate reproduction of the supplied Week 3 walkthrough examples."""
import numpy as np
from sklearn.neighbors import KNeighborsRegressor


def main():
    print("WEEK 3 WALKTHROUGH")
    print("==================")

    # Supplied linear cost rule: cost = 40 + 3 * distance.
    for distance, actual in [(10, 75), (30, 120)]:
        predicted = 40 + 3 * distance
        print(
            f"distance={distance}, predicted={predicted}, "
            f"actual={actual}, absolute_error={abs(actual - predicted)}"
        )

    # Polynomial terms for a=2, b=3 through degree 2.
    a, b = 2.0, 3.0
    print("Polynomial terms [a, b, a^2, ab, b^2]:",
          [a, b, a ** 2, a * b, b ** 2])

    # Two equidistant neighbors around query 6 produce the recorded mean 25.
    # The exact original training array was not included in the retrieved Week 3
    # README, so this is a transparent minimal reconstruction of that example.
    X = np.array([[4.0], [8.0]])
    y = np.array([20.0, 30.0])
    knn = KNeighborsRegressor(n_neighbors=2).fit(X, y)
    print(f"KNN prediction for query 6: {knn.predict([[6.0]])[0]:.1f}")

    probabilities = np.array([0.2, 0.4, 0.55, 0.8])
    for threshold in (0.5, 0.6):
        print(
            f"threshold={threshold}: labels="
            f"{(probabilities >= threshold).astype(int).tolist()}"
        )


if __name__ == "__main__":
    main()
