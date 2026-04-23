# House Price Prediction - Machine Learning Project

## Project Overview
This project predicts residential house sale prices using the **Kaggle House Prices (Ames Housing)** dataset.

It is designed as an end-to-end machine learning workflow, including:
- Data loading and exploratory analysis
- Data preprocessing and feature engineering
- Model training and tuning
- Performance evaluation and comparison
- Model export for deployment
- Streamlit app for interactive prediction

The project is beginner-friendly while still following production-style practices such as pipelines, cross-validation, and saved artifacts.

---

## Dataset Description
- **Dataset**: Kaggle - *House Prices: Advanced Regression Techniques*
- **Primary file used**: `train.csv`
- **Rows**: 1460
- **Columns**: 81
- **Target variable**: `SalePrice`

The dataset contains property details such as quality, area, garage capacity, basement size, neighborhood, and construction year.

---

## Technologies Used
- **Language**: Python
- **Libraries**:
  - `pandas`, `numpy` (data handling)
  - `matplotlib`, `seaborn` (visualization)
  - `scikit-learn` (preprocessing, modeling, evaluation)
  - `joblib` (model persistence)
  - `streamlit` (web app deployment)

---

## ML Pipeline Steps
1. Load data and inspect shape, columns, and data types
2. Perform EDA:
   - Summary statistics
   - Distribution plots
   - Correlation heatmap
3. Preprocess data:
   - Missing value imputation
   - One-hot encoding for categorical features
   - Scaling for numeric features
4. Feature engineering:
   - `TotalSF`, `TotalBath`, and age-based features
   - Removal of highly correlated numeric features
5. Train/test split
6. Train and tune models
7. Evaluate using RMSE and R2 (plus cross-validation)
8. Compare models and select best model
9. Save model and metadata for deployment

---

## Models Used
- **Linear Regression** (baseline)
- **Random Forest Regressor** (with hyperparameter tuning)
- **Gradient Boosting Regressor** (extended model comparison)

---

## Results
From the baseline model-comparison phase, the project achieved around:
- **R2 ~ 0.88**

In the enhanced pipeline (with additional experimentation such as log-target transformation), performance can vary by model and split, and reports are saved in the `outputs/reports/` folder.

Main report file:
- `outputs/reports/model_comparison.csv`

---

## Key Insights
Important features affecting sale price include:
- `OverallQual`
- `GrLivArea`
- `Neighborhood`
- `YearBuilt`
- `TotalSF`
- `GarageArea`

These features consistently show strong impact in feature-importance analysis and align well with real-estate intuition.

---

## Project Structure
```text
house prediction/
|- house_price_ml_project.py
|- app.py
|- requirements.txt
|- train.csv
|- README.md
|- outputs/
|  |- figures/
|  |- reports/
|  |- models/
```

---

## How to Run the Project
### 1) Clone and move into project directory
```bash
git clone <your-repo-url>
cd "house prediction"
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Run model training pipeline
```bash
python house_price_ml_project.py
```

### 4) Run Streamlit app
```bash
python -m streamlit run app.py
```

Then open:
- `http://localhost:8501`

---

## Screenshots / Visualizations
Add screenshots here after running the project.

Suggested visuals to include:
- Correlation heatmap
  - `outputs/figures/correlation_heatmap.png`
- Feature distributions
  - `outputs/figures/distribution_plots.png`
- Feature importance chart
  - `outputs/figures/feature_importance_permutation.png`

Example markdown format:
```md
![Correlation Heatmap](outputs/figures/correlation_heatmap.png)
![Feature Distributions](outputs/figures/distribution_plots.png)
![Feature Importance](outputs/figures/feature_importance_permutation.png)
```

---

## Future Improvements
- Add XGBoost/CatBoost comparison
- Add model monitoring metrics
- Deploy online (Streamlit Cloud / Render)
- Add automated unit tests for pipeline functions

---

## Author
If you are publishing this on GitHub, add your name and profile link here.
