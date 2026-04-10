# Crime Risk Prediction System

## 1. Project Overview
This project is an end-to-end machine learning application for crime risk prediction with model explainability.

It contains:
- A Flask backend that trains models, serves predictions, and computes explanations.
- A React frontend that provides a dashboard, training controls, prediction form, and explanation views.
- A data folder with the source dataset files.

Main goal:
- Predict whether a case is high crime risk or low crime risk.
- Explain why a specific prediction was made, both at transformed-feature level and input-field level.

## 2. Current Scope
Current implementation is prediction-focused.

Included:
- Training and model selection.
- Prediction API.
- Global and local explainability.
- Input-wise explanation for each submitted field.
- Model metrics visualization.

Not included in active flow:
- Debiasing/mitigation endpoints.
- Bias before-vs-after analysis screens.

## 3. Repository Structure
```text
project/
|
|- backend/
|  |- app.py
|  |- model.py
|  |- explain.py
|  |- .venv/ (local virtual environment, optional)
|
|- frontend/
|  |- package.json
|  |- vite.config.js
|  |- src/
|     |- App.jsx
|     |- api.js
|     |- main.jsx
|     |- styles.css
|     |- components/
|     |  |- ExplanationPanel.jsx
|     |  |- MetricCard.jsx
|     |  |- PredictionForm.jsx
|     |- pages/
|        |- DashboardPage.jsx
|        |- MetricsPage.jsx
|        |- PredictionPage.jsx
|
|- data/
|  |- US_Crime_DataSet.csv
|  |- crime.csv
|
|- notebooks/
|  |- training.ipynb
|
|- requirements.txt
|- README.md
```

## 4. Technology Stack
Backend:
- Python
- Flask
- pandas, numpy
- scikit-learn
- xgboost (optional heavy model)
- shap (optional)
- lime (optional)

Frontend:
- React 18
- Vite
- axios
- react-router-dom
- recharts

## 5. Backend Design

### 5.1 Flask Service
Entry file: backend/app.py

Responsibilities:
- API routing.
- Dataset path resolution and alias handling.
- Trigger training and prediction through backend/model.py.
- Trigger explainability through backend/explain.py.
- Build input-wise explanation aggregation from local explanations.
- CORS handling for frontend access.

Core runtime state held in memory:
- data_path: active training/prediction dataset path.
- target_column: target inferred or requested during latest training.

### 5.2 Data Path Resolution
app.py resolves the dataset path in the following order:
1. Raw path as provided.
2. Relative path from project root.
3. Aliases:
   - us_crime_dataset.csv -> US_Crime_DataSet.csv
   - crime.csv -> US_Crime_DataSet.csv

### 5.3 API Endpoints

#### GET /
Returns service metadata and endpoint list.

#### GET /health
Returns simple health payload:
- status
- service

#### POST /train
Triggers training and global explainability generation.

Optional request JSON:
```json
{
  "data_path": "data/US_Crime_DataSet.csv",
  "target_column": "high_crime_risk",
  "max_training_rows": 30000,
  "use_sensitive_features": false
}
```

Response includes:
- message
- training:
  - best_model
  - all_metrics
  - xgboost_available
  - target_column
  - feature_columns
  - training_rows
  - sampled_from_rows
  - use_sensitive_features
- explainability:
  - global_feature_importance
  - method
  - shap_available

#### GET /predict/options
Builds form options from the dataset (reads first 100000 rows).

Returns:
- feature_columns
- categorical_options
- numeric_defaults with min/max/default

#### GET /predict and POST /predict
Predicts on user-provided feature values.

Behavior:
1. Validates that model has been trained.
2. Parses and type-casts numeric fields when possible.
3. Runs model prediction.
4. Builds local explanation.
5. Aggregates local explanation into input_feature_explanation per original input column.

Response includes:
- prediction
- explanation:
  - local_explanation
  - method
  - lime_available
  - input_feature_explanation

## 6. Model Pipeline and Training Logic
Implementation file: backend/model.py

### 6.1 Training Artifacts
TrainingArtifacts stores:
- best_model_name
- metrics
- y_test, y_pred, y_score
- test_frame
- protected_attribute (kept in dataclass for compatibility)
- target_column
- training_rows
- sampled_from_rows

### 6.2 Data Preparation Flow
During train:
1. Load data if not passed directly.
2. Normalize column names:
   - lowercase
   - non-alphanumeric -> underscore
   - deduplicate collisions by suffixing
3. Ensure required feature columns exist with defaults.
4. Infer target column with this priority:
   - requested target
   - known target-like columns
   - crime_count-derived target
   - synthetic target from location frequency + incident
5. Select model feature candidates.
6. Optionally remove sensitive columns when use_sensitive_features is false.
7. Compress high-cardinality columns into top categories + other.
8. Cast numeric feature candidates to numeric.
9. Sample rows if max_training_rows is set and lower than dataset size.
10. Stratified train/test split (80/20 when possible).

### 6.3 Default Training Size and Sampling
- default_max_training_rows = 30000
- If max_training_rows is:
  - null -> default 30000
  - 0 or negative -> full dataset
  - positive -> cap to that many rows

Returned counts:
- training_rows: rows used after sampling, before split.
- sampled_from_rows: original dataset rows before sampling.

### 6.4 Feature Preprocessing
ColumnTransformer with two pipelines:
- Categorical:
  - SimpleImputer(most_frequent)
  - OneHotEncoder(handle_unknown="ignore")
- Numerical:
  - SimpleImputer(median)
  - StandardScaler()

### 6.5 Models Used
Always trained:
- logistic_regression
  - class_weight balanced
  - solver liblinear
  - max_iter 250
- random_forest
  - n_estimators 45
  - max_depth 18
  - min_samples_leaf 2
  - class_weight balanced_subsample
  - n_jobs -1

Optional heavy model mode:
- Controlled by environment variable ENABLE_HEAVY_MODELS
- ENABLE_HEAVY_MODELS=1 and xgboost available:
  - xgboost model is added
- ENABLE_HEAVY_MODELS=1 and xgboost not available:
  - HistGradientBoosting fallback is added

### 6.6 Model Selection
After fitting all active models:
- Compute accuracy, precision, recall, f1 on test split.
- Select best model by highest f1.

### 6.7 Prediction Output
predict() returns:
- prediction_label: High Crime Risk or Low Crime Risk
- crime_risk_probability
- predicted_class
- model_used

## 7. Explainability Engine
Implementation file: backend/explain.py

### 7.1 Global Explanation
Method selection order:
1. estimator.feature_importances_ if available.
2. absolute estimator.coef_ if available.
3. SHAP mean absolute values if SHAP is installed and execution succeeds.
4. Uniform fallback importance if none of the above is available.

Top-k default: 10 features.

### 7.2 Local Explanation
Method selection order:
1. LIME explanation if lime is installed and execution succeeds.
2. Linear contribution fallback if estimator has coefficients.
3. Global importance fallback from most recent global explanation.
4. Empty explanation if none available.

### 7.3 Human-Readable Feature Parsing
Transformed names like:
- num__incident
- cat__city_Los Angeles

are parsed into:
- source_column, for example city or incident
- category_value when present, for example Los Angeles

Each local item also includes an effect label:
- increases_risk
- decreases_risk
- magnitude_only

### 7.4 Input-Wise Explanation Aggregation
app.py builds input_feature_explanation by:
1. Mapping local explanation rows to original source columns.
2. Summing scores per source column.
3. Returning one row per model input column with:
   - column
   - input_value
   - score
   - effect

Effect values:
- increases_risk
- decreases_risk
- not_in_top_factors

## 8. Frontend Architecture

### 8.1 Routing and Main App
File: frontend/src/App.jsx

Routes:
- /
- /prediction
- /metrics

Header contains training controls:
- Training rows selector:
  - Fast (30000)
  - Balanced (50000)
  - Full Dataset (0)
  - Custom
- Optional custom numeric row input.
- Train Model button.

### 8.2 API Client Layer
File: frontend/src/api.js

Functions:
- trainModel(payload)
- getPredictionOptions(params)
- predictRisk(params)

Default base URL:
- http://localhost:8000
- Override using VITE_API_BASE_URL

### 8.3 Pages
- DashboardPage:
  - Shows best model and selected metrics.
- PredictionPage:
  - Hosts form and explanation panel.
- MetricsPage:
  - Visual line chart comparing model metrics.

### 8.4 Components
- PredictionForm:
  - Dynamic form with select/number/text fields from /predict/options.
  - Submits prediction request.
- ExplanationPanel:
  - Displays prediction summary.
  - Displays sorted local explanation.
  - Displays per-input-field explanation.
- MetricCard:
  - Reusable summary card for dashboard metrics.

## 9. End-to-End Runtime Workflow
1. User opens UI.
2. UI calls /predict/options to populate form options.
3. User selects training row mode and clicks Train Model.
4. Backend trains models and returns metrics + global explanation.
5. UI shows best model metrics on dashboard and metrics chart.
6. User submits prediction form.
7. Backend returns prediction + local explanation + input-wise explanation.
8. UI renders model decision factors and per-field effects.

## 10. Setup and Run

### 10.1 Backend
```bash
cd backend
python -m venv .venv
source .venv/Scripts/activate
pip install -r ../requirements.txt
python app.py
```

Backend URL:
- http://localhost:8000

Optional heavy models:
```bash
set ENABLE_HEAVY_MODELS=1
python app.py
```

### 10.2 Frontend
```bash
cd frontend
npm install
npm run dev
```

Frontend URL:
- http://localhost:5173

## 11. Environment and Dependencies

### 11.1 Python Dependencies
From requirements.txt:
- flask
- pandas
- numpy
- scikit-learn
- xgboost
- shap
- lime
- matplotlib
- seaborn

Notes:
- xgboost, shap, and lime may have platform-specific build/runtime requirements.
- The project gracefully falls back when optional explainability pieces are unavailable.

### 11.2 Frontend Dependencies
From frontend/package.json:
- react, react-dom
- react-router-dom
- axios
- recharts
- vite, @vitejs/plugin-react

## 12. Configuration Summary
Backend request-time options:
- data_path
- target_column
- max_training_rows
- use_sensitive_features

Environment variables:
- ENABLE_HEAVY_MODELS
- VITE_API_BASE_URL

## 13. Practical Performance Guidance
- Use 30000 rows for faster development iterations.
- Use full dataset for final training/evaluation runs.
- Enable heavy models only when you need broader model search.
- Keep high-cardinality compression enabled for better training speed.

## 14. Known Limitations
- Model is only as representative as the dataset quality and coverage.
- Automatically inferred targets may not match domain-specific target definitions in all datasets.
- Local explanations are approximate and method-dependent.
- Input-wise explanation is aggregated from local explanation terms, so it reflects top factors rather than full exact decomposition in all model types.

## 15. Suggested Validation Checklist
1. Train with Fast, Balanced, and Full modes.
2. Compare best model and f1 across modes.
3. Verify prediction stability on representative and rare samples.
4. Check explanation outputs for readability and domain plausibility.
5. Freeze a final training configuration for deployment.
