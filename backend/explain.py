from __future__ import annotations

from typing import Any, Dict, List, Optional

import re

import numpy as np
import pandas as pd

try:
    import shap

    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False

try:
    from lime.lime_tabular import LimeTabularExplainer

    LIME_AVAILABLE = True
except Exception:
    LIME_AVAILABLE = False


class ExplainabilityEngine:
    def __init__(self) -> None:
        self._last_global_importance: List[Dict[str, Any]] = []

    @staticmethod
    def _extract_source_column(
        transformed_feature: str,
        original_columns: List[str],
    ) -> Dict[str, Optional[str]]:
        if not transformed_feature:
            return {"source_column": None, "category_value": None}

        if transformed_feature.startswith("num__"):
            raw = transformed_feature.replace("num__", "", 1)
            matched = next((c for c in sorted(original_columns, key=len, reverse=True) if raw == c), raw)
            return {"source_column": matched, "category_value": None}

        if transformed_feature.startswith("cat__"):
            raw = transformed_feature.replace("cat__", "", 1)
            matched = next(
                (
                    c
                    for c in sorted(original_columns, key=len, reverse=True)
                    if raw == c or raw.startswith(f"{c}_")
                ),
                None,
            )
            if matched:
                category_value = raw[len(matched) + 1 :] if raw.startswith(f"{matched}_") else None
                return {"source_column": matched, "category_value": category_value}

            fallback_col = raw.split("_", 1)[0]
            return {"source_column": fallback_col or None, "category_value": None}

        return {"source_column": None, "category_value": None}

    def _to_human_feature_item(
        self,
        transformed_feature: str,
        score: Optional[float],
        original_columns: List[str],
    ) -> Dict[str, Any]:
        parsed = self._extract_source_column(transformed_feature, original_columns)
        effect = "magnitude_only"
        if score is not None:
            if score > 0:
                effect = "increases_risk"
            elif score < 0:
                effect = "decreases_risk"

        return {
            "feature": transformed_feature,
            "source_column": parsed["source_column"],
            "category_value": parsed["category_value"],
            "score": float(score) if score is not None else None,
            "effect": effect,
        }

    def _get_pipeline_parts(self, predictor):
        model_pipeline = predictor.get_best_model()
        preprocessor = model_pipeline.named_steps["preprocess"]
        estimator = model_pipeline.named_steps["model"]
        return model_pipeline, preprocessor, estimator

    def get_global_explanation(self, predictor, top_k: int = 10) -> Dict[str, Any]:
        if predictor.training_artifacts is None:
            return {"message": "Model not trained yet.", "global_feature_importance": []}

        model_pipeline, preprocessor, estimator = self._get_pipeline_parts(predictor)
        X_test = predictor.training_artifacts.test_frame[predictor.feature_columns]

        transformed = preprocessor.transform(X_test)
        feature_names = preprocessor.get_feature_names_out().tolist()

        importance_values = None

        if hasattr(estimator, "feature_importances_"):
            importance_values = np.asarray(estimator.feature_importances_)
        elif hasattr(estimator, "coef_"):
            coef = np.asarray(estimator.coef_)
            importance_values = np.abs(coef[0] if coef.ndim > 1 else coef)
        elif SHAP_AVAILABLE:
            try:
                explainer = shap.Explainer(estimator, transformed, feature_names=feature_names)
                shap_values = explainer(transformed)
                importance_values = np.abs(shap_values.values).mean(axis=0)
            except Exception:
                importance_values = None

        if importance_values is None:
            importance_values = np.ones(len(feature_names)) / max(len(feature_names), 1)

        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": np.asarray(importance_values).reshape(-1)}
        ).sort_values("importance", ascending=False)

        top_df = importance_df.head(top_k)
        self._last_global_importance = [
            {
                **row,
                **self._extract_source_column(str(row["feature"]), predictor.feature_columns),
            }
            for row in top_df.to_dict(orient="records")
        ]
        return {
            "global_feature_importance": self._last_global_importance,
            "method": "model_feature_importance",
            "shap_available": SHAP_AVAILABLE,
        }

    def get_local_explanation(self, predictor, input_row: pd.DataFrame) -> Dict[str, Any]:
        model_pipeline, preprocessor, estimator = self._get_pipeline_parts(predictor)
        transformed_input = preprocessor.transform(input_row)
        transformed_train = preprocessor.transform(
            predictor.training_artifacts.test_frame[predictor.feature_columns]
        )

        feature_names = preprocessor.get_feature_names_out().tolist()

        if LIME_AVAILABLE:
            try:
                explainer = LimeTabularExplainer(
                    training_data=np.asarray(transformed_train),
                    feature_names=feature_names,
                    class_names=["low", "high"],
                    mode="classification",
                )
                explanation = explainer.explain_instance(
                    data_row=np.asarray(transformed_input)[0],
                    predict_fn=estimator.predict_proba,
                    num_features=min(8, len(feature_names)),
                )
                local_items = []
                for feature_rule, weight in explanation.as_list():
                    match = re.search(r"(cat__|num__)([^<>=]+)", feature_rule)
                    transformed_feature = (
                        f"{match.group(1)}{match.group(2).strip()}" if match else feature_rule
                    )
                    human_item = self._to_human_feature_item(
                        transformed_feature,
                        float(weight),
                        predictor.feature_columns,
                    )
                    human_item["feature_rule"] = feature_rule
                    human_item["weight"] = float(weight)
                    local_items.append(human_item)
                return {
                    "local_explanation": local_items,
                    "method": "lime",
                    "lime_available": True,
                }
            except Exception:
                pass

        if hasattr(estimator, "coef_"):
            coefs = estimator.coef_[0] if np.asarray(estimator.coef_).ndim > 1 else estimator.coef_
            values = np.asarray(transformed_input)[0]
            contributions = values * np.asarray(coefs)
            top_idx = np.argsort(np.abs(contributions))[::-1][:8]
            local_items = [
                {
                    **self._to_human_feature_item(
                        feature_names[i],
                        float(contributions[i]),
                        predictor.feature_columns,
                    ),
                    "contribution": float(contributions[i]),
                    "value": float(values[i]),
                }
                for i in top_idx
            ]
            return {
                "local_explanation": local_items,
                "method": "linear_contributions",
                "lime_available": LIME_AVAILABLE,
            }

        if self._last_global_importance:
            return {
                "local_explanation": self._last_global_importance[:8],
                "method": "global_fallback",
                "lime_available": LIME_AVAILABLE,
            }

        return {
            "local_explanation": [],
            "method": "unavailable",
            "lime_available": LIME_AVAILABLE,
        }
