from __future__ import annotations

from dataclasses import dataclass
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from xgboost import XGBClassifier

    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False


@dataclass
class TrainingArtifacts:
    best_model_name: str
    metrics: Dict[str, Dict[str, float]]
    y_test: pd.Series
    y_pred: np.ndarray
    y_score: np.ndarray
    test_frame: pd.DataFrame
    protected_attribute: Optional[str]
    target_column: str
    training_rows: int
    sampled_from_rows: int


class CrimePredictor:
    def __init__(self, data_path: str) -> None:
        self.data_path = data_path
        self.models: Dict[str, Pipeline] = {}
        self.metrics: Dict[str, Dict[str, float]] = {}
        self.best_model_name: Optional[str] = None
        self.feature_columns: List[str] = []
        self.training_artifacts: Optional[TrainingArtifacts] = None
        self.default_max_training_rows = 30_000
        self.enable_heavy_models = os.getenv("ENABLE_HEAVY_MODELS", "0") == "1"
        self._sensitive_features = {
            "victim_sex",
            "victim_race",
            "victim_ethnicity",
            "perpetrator_sex",
            "perpetrator_race",
            "perpetrator_ethnicity",
        }

    @staticmethod
    def _safe_numeric_median(series: pd.Series, fallback: float) -> float:
        numeric = pd.to_numeric(series, errors="coerce")
        median = numeric.median()
        if pd.isna(median):
            return float(fallback)
        return float(median)

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        rename_map: Dict[str, str] = {}
        seen: Dict[str, int] = {}

        for original in df.columns:
            normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(original)).strip("_").lower()
            normalized = normalized or "column"
            counter = seen.get(normalized, 0)
            final_name = normalized if counter == 0 else f"{normalized}_{counter}"
            seen[normalized] = counter + 1
            rename_map[original] = final_name

        return df.rename(columns=rename_map)

    @staticmethod
    def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
        defaults = {
            "agency_type": "unknown",
            "city": "unknown",
            "state": "unknown",
            "year": int(CrimePredictor._safe_numeric_median(df.get("year", pd.Series([2000])), 2000)),
            "month": "unknown",
            "incident": CrimePredictor._safe_numeric_median(df.get("incident", pd.Series([1])), 1),
            "crime_type": "unknown",
            "victim_sex": "unknown",
            "victim_age": CrimePredictor._safe_numeric_median(df.get("victim_age", pd.Series([30])), 30),
            "victim_race": "unknown",
            "perpetrator_sex": "unknown",
            "perpetrator_age": CrimePredictor._safe_numeric_median(df.get("perpetrator_age", pd.Series([30])), 30),
            "perpetrator_race": "unknown",
            "relationship": "unknown",
            "weapon": "unknown",
            "victim_count": CrimePredictor._safe_numeric_median(df.get("victim_count", pd.Series([1])), 1),
            "perpetrator_count": CrimePredictor._safe_numeric_median(df.get("perpetrator_count", pd.Series([1])), 1),
        }
        for col, default in defaults.items():
            if col not in df.columns:
                df[col] = default
        return df

    @staticmethod
    def _infer_target_column(df: pd.DataFrame, requested_target: Optional[str]) -> Tuple[pd.DataFrame, str]:
        candidate_columns = [
            requested_target,
            "high_crime_risk",
            "crime_solved",
            "risk_label",
            "target",
            "is_high_risk",
            "crime_risk",
        ]

        text_binary_mapping = {
            "high": 1,
            "low": 0,
            "yes": 1,
            "no": 0,
            "true": 1,
            "false": 0,
            "solved": 1,
            "unsolved": 0,
            "closed": 1,
            "open": 0,
        }

        for col in candidate_columns:
            if col and col in df.columns:
                series = df[col]
                if series.dtype == object:
                    lowered = series.astype(str).str.strip().str.lower()
                    mapped = lowered.map(text_binary_mapping)
                    numeric_col = pd.to_numeric(mapped.fillna(lowered), errors="coerce")
                else:
                    numeric_col = pd.to_numeric(series, errors="coerce")

                unique_non_null = int(numeric_col.nunique(dropna=True))
                if unique_non_null <= 1:
                    continue

                if unique_non_null == 2:
                    df[col] = numeric_col.fillna(0).astype(int)
                    return df, col

                threshold = float(numeric_col.median())
                df["high_crime_risk"] = (numeric_col.fillna(threshold) >= threshold).astype(int)
                return df, "high_crime_risk"

        if "crime_count" in df.columns:
            threshold = df["crime_count"].median()
            df["high_crime_risk"] = (df["crime_count"] >= threshold).astype(int)
            return df, "high_crime_risk"

        location_cols = [c for c in ["city", "state", "year", "month"] if c in df.columns]
        incident = pd.to_numeric(df.get("incident", 1), errors="coerce").fillna(1)
        if location_cols:
            event_count = df.groupby(location_cols)[location_cols[0]].transform("size")
            synthetic_score = incident + event_count
        else:
            synthetic_score = incident

        cutoff = synthetic_score.quantile(0.75)
        df["high_crime_risk"] = (synthetic_score >= cutoff).astype(int)

        if df["high_crime_risk"].nunique(dropna=True) <= 1:
            fallback_score = incident.rank(method="average", pct=True)
            df["high_crime_risk"] = (fallback_score >= 0.5).astype(int)

        return df, "high_crime_risk"
    @staticmethod
    def _compress_high_cardinality(df: pd.DataFrame, columns: List[str], max_categories: int = 35) -> pd.DataFrame:
        for col in columns:
            if col not in df.columns:
                continue
            series = df[col].astype(str).fillna("unknown")
            top_values = series.value_counts(dropna=False).head(max_categories).index
            df[col] = np.where(series.isin(top_values), series, "other")
        return df

    def prepare_training_frame(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, str]:
        prepared = df.copy()
        prepared = self._normalize_columns(prepared)
        prepared = self._ensure_required_columns(prepared)
        prepared, resolved_target = self._infer_target_column(prepared, target_column)
        return prepared, resolved_target

    @staticmethod
    def _sample_training_rows(
        X: pd.DataFrame,
        y: pd.Series,
        max_rows: Optional[int],
        random_state: int = 42,
    ) -> Tuple[pd.DataFrame, pd.Series, int]:
        original_rows = len(X)
        if max_rows is None or max_rows <= 0 or original_rows <= max_rows:
            return X, y, original_rows

        sample_n = int(max_rows)
        stratify_target = y if y.nunique() > 1 else None
        _, X_sample, _, y_sample = train_test_split(
            X,
            y,
            test_size=sample_n,
            random_state=random_state,
            stratify=stratify_target,
        )
        return X_sample.sort_index(), y_sample.sort_index(), original_rows

    def load_data(self, data_path: Optional[str] = None) -> pd.DataFrame:
        path = data_path or self.data_path
        return pd.read_csv(path)

    def _build_preprocessor(self, X: pd.DataFrame) -> ColumnTransformer:
        categorical_cols = [
            col
            for col in X.columns
            if X[col].dtype == object
            or str(X[col].dtype).startswith("category")
            or col
            in {
                "agency_code",
                "agency_type",
                "city",
                "state",
                "month",
                "crime_type",
                "victim_sex",
                "victim_race",
                "victim_ethnicity",
                "perpetrator_sex",
                "perpetrator_race",
                "perpetrator_ethnicity",
                "relationship",
                "weapon",
                "record_source",
            }
        ]
        numerical_cols = [col for col in X.columns if col not in categorical_cols]

        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        numerical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        return ColumnTransformer(
            transformers=[
                ("cat", categorical_pipeline, categorical_cols),
                ("num", numerical_pipeline, numerical_cols),
            ],
            remainder="drop",
        )

    def _build_models(self) -> Dict[str, Any]:
        models: Dict[str, Any] = {
            "logistic_regression": LogisticRegression(
                max_iter=250,
                solver="liblinear",
                random_state=42,
                class_weight="balanced",
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=45,
                max_depth=18,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced_subsample",
            ),
        }
        if self.enable_heavy_models and XGB_AVAILABLE:
            models["xgboost"] = XGBClassifier(
                n_estimators=50,
                max_depth=4,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=-1,
            )
        elif self.enable_heavy_models:
            models["xgboost_fallback"] = HistGradientBoostingClassifier(random_state=42)
        return models

    def train(
        self,
        df: Optional[pd.DataFrame] = None,
        target_column: Optional[str] = None,
        protected_attribute: Optional[str] = None,
        sample_weight_series: Optional[pd.Series] = None,
        max_training_rows: Optional[int] = None,
        use_sensitive_features: bool = False,
    ) -> Dict[str, Any]:
        if df is None:
            df = self.load_data()

        df, resolved_target = self.prepare_training_frame(df, target_column)

        feature_candidates = [
            "agency_code",
            "agency_type",
            "city",
            "state",
            "year",
            "month",
            "incident",
            "crime_type",
            "victim_sex",
            "victim_age",
            "victim_race",
            "victim_ethnicity",
            "perpetrator_sex",
            "perpetrator_age",
            "perpetrator_race",
            "perpetrator_ethnicity",
            "relationship",
            "weapon",
            "victim_count",
            "perpetrator_count",
            "record_source",
        ]
        self.feature_columns = [c for c in feature_candidates if c in df.columns]

        if not use_sensitive_features:
            self.feature_columns = [
                c
                for c in self.feature_columns
                if c not in self._sensitive_features and c != (protected_attribute or "")
            ]

        high_cardinality_candidates = [
            c for c in ["agency_code", "city", "relationship", "weapon"] if c in self.feature_columns
        ]
        df = self._compress_high_cardinality(df, high_cardinality_candidates)

        X = df[self.feature_columns].copy()
        numeric_feature_candidates = [
            "year",
            "incident",
            "victim_age",
            "perpetrator_age",
            "victim_count",
            "perpetrator_count",
        ]
        for col in numeric_feature_candidates:
            if col in X.columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")

        y = pd.to_numeric(df[resolved_target], errors="coerce").fillna(0).astype(int)

        max_rows = self.default_max_training_rows if max_training_rows is None else max_training_rows
        X, y, original_row_count = self._sample_training_rows(
            X,
            y,
            max_rows=max_rows,
            random_state=42,
        )

        stratify_target = y if y.nunique() > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=stratify_target,
        )

        preprocessor = self._build_preprocessor(X_train)
        estimator_map = self._build_models()

        self.models = {}
        self.metrics = {}

        train_weights = None
        if sample_weight_series is not None:
            aligned_weights = sample_weight_series.reindex(df.index).fillna(1.0)
            train_weights = aligned_weights.loc[X_train.index].values

        for model_name, estimator in estimator_map.items():
            pipeline = Pipeline(
                steps=[
                    ("preprocess", preprocessor),
                    ("model", estimator),
                ]
            )

            if train_weights is not None:
                pipeline.fit(X_train, y_train, model__sample_weight=train_weights)
            else:
                pipeline.fit(X_train, y_train)

            y_pred = pipeline.predict(X_test)
            if hasattr(pipeline, "predict_proba"):
                y_score = pipeline.predict_proba(X_test)[:, 1]
            else:
                y_score = y_pred.astype(float)

            self.metrics[model_name] = {
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            }
            self.models[model_name] = pipeline

        self.best_model_name = max(self.metrics, key=lambda m: self.metrics[m]["f1"])
        best_model = self.models[self.best_model_name]

        best_pred = best_model.predict(X_test)
        if hasattr(best_model, "predict_proba"):
            best_score = best_model.predict_proba(X_test)[:, 1]
        else:
            best_score = best_pred.astype(float)

        self.training_artifacts = TrainingArtifacts(
            best_model_name=self.best_model_name,
            metrics=self.metrics,
            y_test=y_test,
            y_pred=np.asarray(best_pred),
            y_score=np.asarray(best_score),
            test_frame=df.loc[X_test.index].copy(),
            protected_attribute=protected_attribute,
            target_column=resolved_target,
            training_rows=len(X),
            sampled_from_rows=original_row_count,
        )

        return {
            "best_model": self.best_model_name,
            "all_metrics": self.metrics,
            "xgboost_available": XGB_AVAILABLE,
            "target_column": resolved_target,
            "feature_columns": self.feature_columns,
            "training_rows": len(X),
            "sampled_from_rows": original_row_count,
            "use_sensitive_features": use_sensitive_features,
        }

    def predict(self, features: Dict[str, Any]) -> Dict[str, Any]:
        if not self.best_model_name:
            raise RuntimeError("Model is not trained. Call /train first.")

        prepared_row = {col: features.get(col, None) for col in self.feature_columns}
        X_infer = pd.DataFrame([prepared_row])
        model = self.models[self.best_model_name]

        label = int(model.predict(X_infer)[0])
        if hasattr(model, "predict_proba"):
            score = float(model.predict_proba(X_infer)[0][1])
        else:
            score = float(label)

        return {
            "prediction_label": "High Crime Risk" if label == 1 else "Low Crime Risk",
            "crime_risk_probability": round(score, 4),
            "predicted_class": label,
            "model_used": self.best_model_name,
        }

    def get_best_model(self) -> Pipeline:
        if not self.best_model_name:
            raise RuntimeError("No trained model found.")
        return self.models[self.best_model_name]
