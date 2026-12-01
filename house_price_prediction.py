
# ==========================================================
# CALIFORNIA HOUSING PRICE PREDICTION
# OLS, RIDGE AND LASSO REGRESSION
# ==========================================================

import os
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==========================================================
# 1. FIND AND LOAD DATASET
# ==========================================================

print("=" * 60)
print("CALIFORNIA HOUSING PRICE PREDICTION PROJECT")
print("=" * 60)

folder_path = Path(__file__).resolve().parent

possible_files = [
    folder_path / "housing.csv",
    folder_path / "housing csv.txt",
    folder_path / "housing.csv.txt",
    folder_path / "housing csv.csv"
]

dataset_path = None

for file in possible_files:
    if file.exists():
        dataset_path = file
        break

# Search folder for any housing file if exact names are not found
if dataset_path is None:
    for file in folder_path.iterdir():
        if file.is_file() and "housing" in file.name.lower():
            dataset_path = file
            break

if dataset_path is None:
    print("\nERROR: Dataset file not found!")
    print("Place your housing dataset in this project folder.")
    print("\nFiles currently available in folder:")
    for file in folder_path.iterdir():
        print(file.name)
    raise FileNotFoundError("Housing dataset not found.")

print("\nDataset file found:", dataset_path.name)

df = pd.read_csv(dataset_path)

print("\nDataset loaded successfully!")

# ==========================================================
# 2. DATASET INFORMATION
# ==========================================================

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ==========================================================
# 3. HOUSE PRICE DISTRIBUTION
# ==========================================================

plt.figure(figsize=(8, 5))

sns.histplot(
    df["median_house_value"],
    bins=40,
    kde=True
)

plt.title("Distribution of Median House Values")
plt.xlabel("Median House Value")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ==========================================================
# 4. CORRELATION HEATMAP
# ==========================================================

numeric_data = df.select_dtypes(include=np.number)

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_data.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

# ==========================================================
# 5. FEATURE ENGINEERING
# ==========================================================

df["rooms_per_household"] = (
    df["total_rooms"] /
    df["households"].replace(0, np.nan)
)

df["bedrooms_per_room"] = (
    df["total_bedrooms"] /
    df["total_rooms"].replace(0, np.nan)
)

df["population_per_household"] = (
    df["population"] /
    df["households"].replace(0, np.nan)
)

# Interaction features

df["income_rooms_interaction"] = (
    df["median_income"] *
    df["rooms_per_household"]
)

df["income_age_interaction"] = (
    df["median_income"] *
    df["housing_median_age"]
)

print("\nFeature Engineering Completed!")

print("\nNew Features:")
print(df[[
    "rooms_per_household",
    "bedrooms_per_room",
    "population_per_household",
    "income_rooms_interaction",
    "income_age_interaction"
]].head())

# ==========================================================
# 6. FEATURES AND TARGET
# ==========================================================

X = df.drop("median_house_value", axis=1)

y = df["median_house_value"]

# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==========================================================
# 7. DATA PREPROCESSING
# ==========================================================

numeric_features = X_train.select_dtypes(
    include=np.number
).columns.tolist()

categorical_features = X_train.select_dtypes(
    exclude=np.number
).columns.tolist()

# Numerical pipeline

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical pipeline

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])

print("\nPreprocessing Completed!")

# ==========================================================
# 8. OLS LINEAR REGRESSION
# ==========================================================

print("\nTraining OLS Linear Regression...")

ols_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LinearRegression())
])

ols_model.fit(X_train, y_train)

ols_predictions = ols_model.predict(X_test)

print("OLS Training Completed!")

# ==========================================================
# 9. RIDGE REGRESSION WITH GRIDSEARCHCV
# ==========================================================

print("\nTraining Ridge Regression...")

ridge_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Ridge())
])

ridge_parameters = {
    "model__alpha": [0.01, 0.1, 1, 10, 100]
}

ridge_grid = GridSearchCV(
    ridge_pipeline,
    ridge_parameters,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

ridge_grid.fit(X_train, y_train)

ridge_model = ridge_grid.best_estimator_

ridge_predictions = ridge_model.predict(X_test)

print("Best Ridge Parameters:")
print(ridge_grid.best_params_)

print("Ridge Training Completed!")

# ==========================================================
# 10. LASSO REGRESSION WITH GRIDSEARCHCV
# ==========================================================

print("\nTraining Lasso Regression...")

lasso_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", Lasso(max_iter=20000))
])

lasso_parameters = {
    "model__alpha": [0.001, 0.01, 0.1, 1, 10]
}

lasso_grid = GridSearchCV(
    lasso_pipeline,
    lasso_parameters,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1
)

lasso_grid.fit(X_train, y_train)

lasso_model = lasso_grid.best_estimator_

lasso_predictions = lasso_model.predict(X_test)

print("Best Lasso Parameters:")
print(lasso_grid.best_params_)

print("Lasso Training Completed!")

# ==========================================================
# 11. MODEL EVALUATION
# ==========================================================

def evaluate_model(name, actual, predicted):

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(
        actual, predicted
    )

    r2 = r2_score(
        actual, predicted
    )

    return {
        "Model": name,
        "RMSE": rmse,
        "MAE": mae,
        "R2 Score": r2
    }


results = []

results.append(
    evaluate_model(
        "OLS Linear Regression",
        y_test,
        ols_predictions
    )
)

results.append(
    evaluate_model(
        "Ridge Regression",
        y_test,
        ridge_predictions
    )
)

results.append(
    evaluate_model(
        "Lasso Regression",
        y_test,
        lasso_predictions
    )
)

results_df = pd.DataFrame(results)

print("\n" + "=" * 60)
print("MODEL PERFORMANCE COMPARISON")
print("=" * 60)

print(results_df.round(3).to_string(index=False))

# ==========================================================
# 12. BEST MODEL
# ==========================================================

best_index = results_df["RMSE"].idxmin()

best_model_name = results_df.loc[
    best_index, "Model"
]

print("\nBest Model:", best_model_name)

print("Lowest RMSE:", results_df.loc[
    best_index, "RMSE"
])

print("Best MAE:", results_df.loc[
    best_index, "MAE"
])

print("Best R2 Score:", results_df.loc[
    best_index, "R2 Score"
])

# ==========================================================
# 13. MODEL COMPARISON GRAPH
# ==========================================================

plt.figure(figsize=(9, 5))

sns.barplot(
    data=results_df,
    x="Model",
    y="RMSE"
)

plt.title("RMSE Comparison of Regression Models")
plt.ylabel("RMSE - Lower is Better")
plt.xticks(rotation=15)

plt.tight_layout()
plt.show()

# ==========================================================
# 14. ACTUAL VS PREDICTED GRAPH
# ==========================================================

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    ridge_predictions,
    alpha=0.4
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)

plt.xlabel("Actual House Values")
plt.ylabel("Predicted House Values")

plt.title("Actual vs Predicted House Values")

plt.tight_layout()
plt.show()

# ==========================================================
# 15. RESIDUAL DISTRIBUTION GRAPH
# ==========================================================

residuals = y_test - ridge_predictions

plt.figure(figsize=(8, 5))

sns.histplot(
    residuals,
    bins=40,
    kde=True
)

plt.axvline(
    0,
    color="red",
    linestyle="--"
)

plt.title("Residual Distribution")
plt.xlabel("Residual Error")
plt.ylabel("Frequency")

plt.tight_layout()
plt.show()

# ==========================================================
# 16. SAMPLE HOUSE PRICE PREDICTION
# ==========================================================

sample_house = X_test.iloc[[0]]

predicted_price = ridge_model.predict(
    sample_house
)[0]

actual_price = y_test.iloc[0]

print("\n" + "=" * 60)
print("SAMPLE HOUSE PRICE PREDICTION")
print("=" * 60)

print("Actual House Price:", round(actual_price, 2))

print("Predicted House Price:", round(predicted_price, 2))

# ==========================================================
# 17. FINAL PROJECT STATUS
# ==========================================================

print("\n" + "=" * 60)
print("PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nCompleted Tasks:")
print("1. Dataset Loading")
print("2. Data Analysis")
print("3. Missing Value Imputation")
print("4. Correlation Heatmap")
print("5. Feature Engineering")
print("6. Interaction Features")
print("7. Data Standardization")
print("8. Categorical Encoding")
print("9. OLS Regression")
print("10. Ridge Regression")
print("11. Lasso Regression")
print("12. GridSearchCV")
print("13. RMSE Evaluation")
print("14. MAE Evaluation")
print("15. R2 Score Evaluation")
print("16. Actual vs Predicted Graph")
print("17. Residual Distribution")
print("18. Sample House Price Prediction")
