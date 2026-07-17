import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error


def load_data(path="../data/raw/experiments.csv"):
    """
    Load synthetic reactor dataset.
    """

    data = pd.read_csv(path)

    X = data.drop(
        columns=[
            "Conversion_CSTR",
            "Conversion_PFR",
            "k_rate_constant"
        ]
    )

    y_cstr = data["Conversion_CSTR"]
    y_pfr = data["Conversion_PFR"]

    return X, y_cstr, y_pfr


def split_data(X, y_cstr, y_pfr):

    return train_test_split(
        X,
        y_cstr,
        y_pfr,
        test_size=0.30,
        random_state=42
    )


def train_linear_regression(X_train, X_test,
                            y_cstr_train, y_cstr_test,
                            y_pfr_train, y_pfr_test):

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    cstr_model = LinearRegression()
    pfr_model = LinearRegression()

    cstr_model.fit(X_train_scaled, y_cstr_train)
    pfr_model.fit(X_train_scaled, y_pfr_train)

    pred_cstr = cstr_model.predict(X_test_scaled)
    pred_pfr = pfr_model.predict(X_test_scaled)

    print("Linear Regression Results")
    print("-------------------------")
    print(
        f"CSTR RMSE : {root_mean_squared_error(y_cstr_test, pred_cstr):.4f}"
    )
    print(
        f"PFR RMSE  : {root_mean_squared_error(y_pfr_test, pred_pfr):.4f}"
    )

    return scaler, cstr_model, pfr_model


def train_random_forest(
    X_train,
    X_test,
    y_train,
    y_test
):

    parameter_grid = {
        "n_estimators": [100,150,200,250,300,350,400,450],
        "max_depth": [None,1,3,5,7,9],
        "min_samples_leaf": [1,3,5]
    }

    search = GridSearchCV(
        RandomForestRegressor(random_state=42),
        parameter_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=2
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)

    rmse = root_mean_squared_error(
        y_test,
        predictions
    )

    r2 = best_model.score(
        X_test,
        y_test
    )

    print("\nRandom Forest Results")
    print("-------------------------")
    print("Best Parameters:", search.best_params_)
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")

    return best_model


if __name__ == "__main__":

    X, y_cstr, y_pfr = load_data()

    (
        X_train,
        X_test,
        y_cstr_train,
        y_cstr_test,
        y_pfr_train,
        y_pfr_test
    ) = split_data(X, y_cstr, y_pfr)

    train_linear_regression(
        X_train,
        X_test,
        y_cstr_train,
        y_cstr_test,
        y_pfr_train,
        y_pfr_test
    )

    rf_model_cstr = train_random_forest(
        X_train,
        X_test,
        y_cstr_train,
        y_cstr_test
    )