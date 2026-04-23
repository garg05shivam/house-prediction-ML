import json
import os
import warnings
from typing import Dict, List, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

TARGET_COL = "SalePrice"
RANDOM_STATE = 42


def ensure_directories() -> Dict[str, str]:
    """Create project output directories."""
    base_output = "outputs"
    figures_dir = os.path.join(base_output, "figures")
    models_dir = os.path.join(base_output, "models")
    reports_dir = os.path.join(base_output, "reports")

    for path in [base_output, figures_dir, models_dir, reports_dir]:
        os.makedirs(path, exist_ok=True)

    return {
        "base": base_output,
        "figures": figures_dir,
        "models": models_dir,
        "reports": reports_dir,
    }


def load_data(csv_path: str) -> pd.DataFrame:
    """Load dataset and print basic info."""
    df = pd.read_csv(csv_path)

    print("=" * 80)
    print("1) DATA LOADING AND BASIC INFORMATION")
    print("=" * 80)
    print(f"Dataset shape: {df.shape}")
    print(f"Number of columns: {len(df.columns)}")
    print("\nColumns:")
    print(df.columns.tolist())
    print("\nData types:")
    print(df.dtypes)

    return df


def run_eda(df: pd.DataFrame, output_dirs: Dict[str, str]) -> None:
    """Perform exploratory data analysis and save plots."""
    print("\n" + "=" * 80)
    print("2) EXPLORATORY DATA ANALYSIS")
    print("=" * 80)

    print("\nSummary statistics (numeric):")
    print(df.describe().T)

    print("\nSummary statistics (all columns):")
    print(df.describe(include="all").T.head(20))

    key_features = ["SalePrice", "GrLivArea", "OverallQual", "GarageCars", "TotalBsmtSF"]
    available_features = [col for col in key_features if col in df.columns]

    if available_features:
        fig, axes = plt.subplots(nrows=2, ncols=3, figsize=(16, 10))
        axes = axes.flatten()

        for i, feature in enumerate(available_features):
            sns.histplot(df[feature].dropna(), kde=True, ax=axes[i], color="#2a9d8f")
            axes[i].set_title(f"Distribution of {feature}")

        for j in range(len(available_features), len(axes)):
            axes[j].axis("off")

        plt.tight_layout()
        dist_path = os.path.join(output_dirs["figures"], "distribution_plots.png")
        plt.savefig(dist_path, dpi=200)
        plt.close()
        print(f"Saved distribution plots: {dist_path}")

    numeric_df = df.select_dtypes(include=[np.number])
    corr_matrix = numeric_df.corr()

    if TARGET_COL in corr_matrix.columns:
        top_corr_features = (
            corr_matrix[TARGET_COL]
            .abs()
            .sort_values(ascending=False)
            .head(20)
            .index
            .tolist()
        )
        heatmap_data = corr_matrix.loc[top_corr_features, top_corr_features]
    else:
        heatmap_data = corr_matrix.iloc[:20, :20]

    plt.figure(figsize=(14, 10))
    sns.heatmap(heatmap_data, annot=False, cmap="coolwarm", square=True)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = os.path.join(output_dirs["figures"], "correlation_heatmap.png")
    plt.savefig(heatmap_path, dpi=200)
    plt.close()
    print(f"Saved correlation heatmap: {heatmap_path}")


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create new meaningful features."""
    df_fe = df.copy()

    for col in ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]:
        if col not in df_fe.columns:
            df_fe[col] = 0
    df_fe["TotalSF"] = df_fe["TotalBsmtSF"] + df_fe["1stFlrSF"] + df_fe["2ndFlrSF"]

    if "YrSold" in df_fe.columns and "YearBuilt" in df_fe.columns:
        df_fe["HouseAge"] = df_fe["YrSold"] - df_fe["YearBuilt"]

    if "YrSold" in df_fe.columns and "YearRemodAdd" in df_fe.columns:
        df_fe["RemodAge"] = df_fe["YrSold"] - df_fe["YearRemodAdd"]

    full_bath_cols = [col for col in ["FullBath", "BsmtFullBath"] if col in df_fe.columns]
    half_bath_cols = [col for col in ["HalfBath", "BsmtHalfBath"] if col in df_fe.columns]
    if full_bath_cols or half_bath_cols:
        full_sum = df_fe[full_bath_cols].sum(axis=1) if full_bath_cols else 0
        half_sum = df_fe[half_bath_cols].sum(axis=1) if half_bath_cols else 0
        df_fe["TotalBath"] = full_sum + 0.5 * half_sum

    return df_fe


def drop_highly_correlated_numeric_features(
    X: pd.DataFrame, threshold: float = 0.95
) -> Tuple[pd.DataFrame, List[str]]:
    """Remove highly correlated numeric features."""
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    corr_matrix = X[numeric_cols].corr().abs()
    upper_triangle = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = [column for column in upper_triangle.columns if any(upper_triangle[column] > threshold)]
    X_reduced = X.drop(columns=to_drop, errors="ignore")

    return X_reduced, to_drop


def create_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Create preprocessing pipeline for numeric and categorical features."""
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    return preprocessor


def build_log_target_pipeline(X: pd.DataFrame, regressor) -> TransformedTargetRegressor:
    """Build model pipeline with log1p target transformation."""
    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X)),
            ("model", regressor),
        ]
    )
    return TransformedTargetRegressor(
        regressor=base_pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def evaluate_on_holdout(model, X_test: pd.DataFrame, y_test: pd.Series) -> Tuple[float, float]:
    """Evaluate model on holdout split in original target scale."""
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    return rmse, r2


def evaluate_with_cross_validation(model, X_train: pd.DataFrame, y_train: pd.Series) -> Dict[str, float]:
    """Compute robust CV metrics."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)

    return {
        "CV_RMSE_Mean": float(-scores["test_rmse"].mean()),
        "CV_RMSE_STD": float(scores["test_rmse"].std()),
        "CV_R2_Mean": float(scores["test_r2"].mean()),
        "CV_R2_STD": float(scores["test_r2"].std()),
    }


def fit_model_with_optional_tuning(
    model_name: str,
    estimator,
    param_distributions: Dict[str, List] | None,
    X_train: pd.DataFrame,
    y_train: pd.Series,
):
    """Fit model directly or run randomized search first."""
    if param_distributions:
        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=10,
            cv=3,
            scoring="neg_root_mean_squared_error",
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbose=1,
        )
        search.fit(X_train, y_train)
        print(f"\nBest params for {model_name}:")
        print(search.best_params_)
        return search.best_estimator_, search.best_params_

    estimator.fit(X_train, y_train)
    return estimator, None


def train_and_evaluate_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dirs: Dict[str, str],
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Train models with log target, tune where useful, and compare performance."""
    print("\n" + "=" * 80)
    print("6-9) MODEL TRAINING, LOG-TARGET TRANSFORMATION, EVALUATION, COMPARISON")
    print("=" * 80)

    model_specs = {
        "Linear Regression (Log Target)": {
            "estimator": build_log_target_pipeline(X_train, LinearRegression()),
            "params": None,
        },
        "Random Forest (Log Target, Tuned)": {
            "estimator": build_log_target_pipeline(
                X_train,
                RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            ),
            "params": {
                "regressor__model__n_estimators": [200, 400, 600],
                "regressor__model__max_depth": [None, 10, 20, 30],
                "regressor__model__min_samples_split": [2, 5, 10],
                "regressor__model__min_samples_leaf": [1, 2, 4],
                "regressor__model__max_features": ["sqrt", "log2", None],
            },
        },
        "Gradient Boosting (Log Target, Tuned)": {
            "estimator": build_log_target_pipeline(
                X_train,
                GradientBoostingRegressor(random_state=RANDOM_STATE),
            ),
            "params": {
                "regressor__model__n_estimators": [200, 300, 500],
                "regressor__model__learning_rate": [0.03, 0.05, 0.1],
                "regressor__model__max_depth": [2, 3, 4],
                "regressor__model__subsample": [0.7, 0.85, 1.0],
                "regressor__model__min_samples_leaf": [1, 2, 4],
            },
        },
    }

    results = []
    fitted_models: Dict[str, object] = {}

    for model_name, spec in model_specs.items():
        print(f"\nTraining: {model_name}")
        fitted_model, _ = fit_model_with_optional_tuning(
            model_name=model_name,
            estimator=spec["estimator"],
            param_distributions=spec["params"],
            X_train=X_train,
            y_train=y_train,
        )

        holdout_rmse, holdout_r2 = evaluate_on_holdout(fitted_model, X_test, y_test)
        cv_metrics = evaluate_with_cross_validation(fitted_model, X_train, y_train)

        results.append(
            {
                "Model": model_name,
                "Holdout_RMSE": holdout_rmse,
                "Holdout_R2": holdout_r2,
                **cv_metrics,
            }
        )
        fitted_models[model_name] = fitted_model

        print(
            f"{model_name} -> Holdout RMSE: {holdout_rmse:,.2f}, "
            f"Holdout R2: {holdout_r2:.4f}, CV RMSE: {cv_metrics['CV_RMSE_Mean']:,.2f}, "
            f"CV R2: {cv_metrics['CV_R2_Mean']:.4f}"
        )

    comparison_df = pd.DataFrame(results).sort_values(by="Holdout_RMSE", ascending=True)

    report_path = os.path.join(output_dirs["reports"], "model_comparison.csv")
    comparison_df.to_csv(report_path, index=False)
    print(f"\nSaved model comparison report: {report_path}")
    print("\nModel comparison:")
    print(comparison_df)

    return comparison_df, fitted_models


def analyze_feature_importance(
    model,
    model_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dirs: Dict[str, str],
) -> pd.DataFrame:
    """Model-agnostic permutation importance on holdout set."""
    print("\n" + "=" * 80)
    print("10) FEATURE IMPORTANCE ANALYSIS (PERMUTATION IMPORTANCE)")
    print("=" * 80)

    perm = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="neg_root_mean_squared_error",
        n_jobs=1,
    )

    importance_df = pd.DataFrame(
        {
            "Feature": X_test.columns,
            "Importance_Mean": perm.importances_mean,
            "Importance_STD": perm.importances_std,
        }
    ).sort_values(by="Importance_Mean", ascending=False)

    importance_path = os.path.join(output_dirs["reports"], "feature_importance_permutation.csv")
    importance_df.to_csv(importance_path, index=False)
    print(f"Saved feature importance values: {importance_path}")

    top_n = 20
    top_importance = importance_df.head(top_n).iloc[::-1]

    plt.figure(figsize=(12, 8))
    plt.barh(top_importance["Feature"], top_importance["Importance_Mean"], color="#e76f51")
    plt.title(f"Top {top_n} Permutation Importances - {model_name}")
    plt.xlabel("Importance (increase in RMSE when shuffled)")
    plt.ylabel("Feature")
    plt.tight_layout()

    plot_path = os.path.join(output_dirs["figures"], "feature_importance_permutation.png")
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved feature importance plot: {plot_path}")

    positive_top = importance_df[importance_df["Importance_Mean"] > 0].head(10)
    explanation_lines = [
        f"Feature importance explanation for model: {model_name}",
        "",
        "How to read this:",
        "- Higher value means model performance gets worse more when that feature is shuffled.",
        "- So higher value = feature is more important for predictions.",
        "",
        "Top features (simple explanation):",
    ]

    for _, row in positive_top.iterrows():
        explanation_lines.append(
            f"- {row['Feature']}: strong influence on price prediction in this model."
        )

    explanation_path = os.path.join(output_dirs["reports"], "feature_importance_explanation.txt")
    with open(explanation_path, "w", encoding="utf-8") as f:
        f.write("\n".join(explanation_lines))
    print(f"Saved feature explanation: {explanation_path}")

    return importance_df


def save_model(model, output_dirs: Dict[str, str]) -> str:
    """Persist best trained model to disk."""
    model_path = os.path.join(output_dirs["models"], "best_model_pipeline.joblib")
    joblib.dump(model, model_path)
    return model_path


def save_metadata(
    feature_columns: List[str],
    dropped_features: List[str],
    best_model_name: str,
    output_dirs: Dict[str, str],
) -> str:
    """Save metadata required for inference apps."""
    metadata = {
        "feature_columns_after_engineering": feature_columns,
        "dropped_high_correlation_features": dropped_features,
        "best_model_name": best_model_name,
        "target_transformation": "log1p",
    }
    metadata_path = os.path.join(output_dirs["models"], "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return metadata_path


def main() -> None:
    output_dirs = ensure_directories()

    df = load_data("train.csv")
    run_eda(df, output_dirs)

    print("\n" + "=" * 80)
    print("4) FEATURE ENGINEERING")
    print("=" * 80)
    df = feature_engineering(df)
    print("Added engineered features: TotalSF, HouseAge, RemodAge, TotalBath (when available)")

    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not found in dataset")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    X, dropped_features = drop_highly_correlated_numeric_features(X, threshold=0.95)
    print(f"Dropped highly correlated numeric features ({len(dropped_features)}): {dropped_features}")

    print("\n" + "=" * 80)
    print("5) TRAIN-TEST SPLIT")
    print("=" * 80)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"X_train shape: {X_train.shape}, X_test shape: {X_test.shape}")
    print(f"y_train shape: {y_train.shape}, y_test shape: {y_test.shape}")

    comparison_df, fitted_models = train_and_evaluate_models(
        X_train, X_test, y_train, y_test, output_dirs
    )

    best_model_name = comparison_df.iloc[0]["Model"]
    best_model = fitted_models[best_model_name]
    print(f"\nBest model selected: {best_model_name}")

    analyze_feature_importance(best_model, best_model_name, X_test, y_test, output_dirs)

    print("\n" + "=" * 80)
    print("12) SAVE TRAINED MODEL")
    print("=" * 80)
    model_path = save_model(best_model, output_dirs)
    print(f"Saved best model at: {model_path}")
    metadata_path = save_metadata(X.columns.tolist(), dropped_features, best_model_name, output_dirs)
    print(f"Saved model metadata at: {metadata_path}")

    print("\nInterview-ready summary:")
    print("- We trained all models on log(SalePrice) to reduce skew and improve stability.")
    print("- Final metrics are reported on original SalePrice scale for business interpretability.")
    print("- We compared holdout and cross-validation scores to check generalization.")

    print("\nProject pipeline completed successfully.")


if __name__ == "__main__":
    main()
