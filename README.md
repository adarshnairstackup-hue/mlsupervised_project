# NCD Risk Modelling Project

## Detailed project overview

This project is a command-line machine-learning workflow for exploring non-communicable-disease (NCD) records and training models for three related prediction tasks:

1. **Diabetes status classification** — assign a record to Normal, Prediabetes, or Diabetes.
2. **CVD risk-category classification** — assign a record to Low, Moderate, or High cardiovascular risk.
3. **CVD 10-year-risk regression** — estimate the numeric 10-year cardiovascular-risk percentage.

For each task, `models.py` compares LightGBM, XGBoost, and Random Forest. The intent is to compare different tree-based ensemble approaches on shared health and lifestyle features, inspect their performance, and provide an interactive way to generate predictions for entered records. These outputs are model estimates for an educational project, not medical diagnoses or clinical advice.

## Files and their roles

### Python files

- **`models.py` — main modelling and interactive prediction workflow.**
  - Loads `ncd_combined_ml_dataset.csv`, normalizes the CVD risk labels, and encodes the diabetes and CVD classification targets as integer classes.
  - Builds a feature table that excludes the target labels, CVD numeric target, record ID, and source-file marker.
  - Defines numeric and categorical feature groups. The classification workflows one-hot encode categorical features and standardize numeric features; the CVD regression workflow one-hot encodes categories and passes numeric features through.
  - Provides data-quality summaries and plots, then trains and evaluates the three algorithms for each of the three tasks.
  - Reports accuracy and classification reports for classifiers; also plots confusion matrices, feature importances, one-vs-rest ROC curves, and precision-recall curves. The regression workflow reports R-squared, MAE, MSE, and RMSE and plots actual-versus-predicted values, residuals, metric comparisons, and feature importance.
  - Saves trained pipelines using Joblib. Its interactive menu accepts user-provided health/lifestyle fields and displays predictions from the three algorithms.
  - The file creates the model object and opens the menu at module execution, so running it starts the interactive program.

- **`modeltest.py` — separate multi-algorithm benchmark.**
  - Defines preprocessing for mixed data: median imputation and standardization for numeric columns, and most-frequent imputation plus one-hot encoding for categorical columns.
  - Benchmarks a broader set of classification algorithms (Logistic Regression, Decision Tree, Random Forest, SVM, KNN, LightGBM, and XGBoost) and regression algorithms (Linear Regression, Decision Tree, Random Forest, SVR, Gradient Boosting, and XGBoost).
  - Prints classification measures including accuracy, precision, recall, macro F1, balanced accuracy, confusion matrices, and classification reports. For regression it reports train/test R-squared, MAE, RMSE, score gap, and runtime.
  - Runs comparisons for CVD risk category, three-class diabetes status (including a comparison without blood-pressure features), and CVD 10-year-risk regression when the script is executed.
  - Reads its input dataset from a separate, user-specific Downloads path, rather than from this project folder.

### Datasets

- **`ncd_combined_ml_dataset.csv`** — combined dataset used by `models.py`; it contains 30,000 records and fields for age, sex, BMI, waist circumference, lifestyle, family history, blood pressure, glucose, HbA1c, cholesterol, medication indicators, diabetes status, and CVD risk. It also includes record/source metadata and derived risk fields.
- **`ncd_high_ncd_burden.csv`** — 10,000-record high-NCD-burden dataset.
- **`ncd_low_ncd_burden.csv`** — 10,000-record low-NCD-burden dataset.

The two burden-specific files are part of the project data collection. The current main training workflow in `models.py` loads the combined file.

## Workflow details

### 1. Target preparation and features

`models.py` converts the three diabetes labels to integer classes (0–2). It also combines the source CVD labels `high` and `very_high` into `high`, then maps Low, Moderate, and High to integer classes (0–2). These derived columns become classification targets. The CVD 10-year risk percentage remains the regression target.

The predictors include demographic, body-measurement, lifestyle, family-history, clinical-measurement, medication, and NCD-burden fields. The script separates seven categorical fields from numeric fields so preprocessing can be applied by feature type.

### 2. Training and evaluation

The two classification methods use an 80/20 train/test split with a fixed random seed and stratification. The regression method uses an 80/20 split with a fixed random seed. All three methods fit each estimator inside a preprocessing pipeline so transformations are applied consistently to training and prediction inputs.

Classification comparisons include LightGBM, XGBoost, and Random Forest. Regression comparisons use the corresponding regressor variants. Model evaluation includes class-level reports and visual diagnostics for classification, and error/fit metrics plus residual plots for regression. The source code reports results from its own current split and settings; the README does not imply that these results establish clinical validity.

### 3. Interactive use

The menu in `models.py` offers dataset inspection, visualization, each model-training workflow, and predictions. The prediction menu accepts category values from the dataset's observed categories and numeric values, then displays individual or combined model outputs.

## Run and portability considerations

- The Python scripts rely on Python packages including pandas, NumPy, Matplotlib, Seaborn, scikit-learn, Joblib, LightGBM, and XGBoost.
- The dataset paths in both scripts are hard-coded to locations on the original Windows machine. In this mirrored folder, `models.py` still points to `C:\Stackup\ML\project\ncd_combined_ml_dataset.csv`; `modeltest.py` points to a CSV in the original user's Downloads folder. These paths were not edited.
- `models.py` writes serialized models to the current working directory. Its prediction workflow expects model files to exist, so the relevant training methods must be run first (or compatible model files must already be present).
- The Random Forest diabetes pipeline is saved with the `.n` suffix in the training method, while the prediction loader looks for a `.pkl` suffix. As written, that mismatch can prevent loading that saved model for prediction.
- The menu includes a model-comparison option, but the current menu does not dispatch that option to a comparison implementation.

The scripts and data are retained as supplied; this documentation describes the existing implementation rather than changing or validating the models.
