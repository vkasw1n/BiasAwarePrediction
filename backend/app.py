from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from flask import Flask, jsonify, request

from explain import ExplainabilityEngine
from model import CrimePredictor

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_PATH = BASE_DIR / "data" / "US_Crime_DataSet.csv"


def _resolve_data_path(raw_path: str) -> str:
    candidate = Path(raw_path)
    if candidate.exists():
        return str(candidate)

    if not candidate.is_absolute():
        from_base = (BASE_DIR / candidate).resolve()
        if from_base.exists():
            return str(from_base)

    normalized = candidate.name.lower()
    aliases = {
        "us_crime_dataset.csv": "US_Crime_DataSet.csv",
        "crime.csv": "US_Crime_DataSet.csv",
    }
    if normalized in aliases:
        alias_path = BASE_DIR / "data" / aliases[normalized]
        if alias_path.exists():
            return str(alias_path)

    return str(candidate)

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    request_origin = request.headers.get("Origin")
    if request_origin:
        response.headers["Access-Control-Allow-Origin"] = request_origin
        response.headers["Vary"] = "Origin"
    else:
        response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    return response


@app.route("/<path:_any>", methods=["OPTIONS"])
def options_preflight(_any: str):
    return ("", 204)

predictor = CrimePredictor(str(DEFAULT_DATA_PATH))
explainer = ExplainabilityEngine()

runtime_state: Dict[str, Any] = {
    "data_path": str(DEFAULT_DATA_PATH),
    "target_column": None,
}


def _extract_score(item: Dict[str, Any]) -> float:
    for key in ("score", "weight", "contribution", "importance"):
        try:
            if key in item and item[key] is not None:
                return float(item[key])
        except Exception:
            continue
    return 0.0


def _build_input_feature_explanation(
    payload: Dict[str, Any],
    feature_columns: List[str],
    local_items: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    by_column: Dict[str, float] = {}
    for item in local_items:
        source_col = item.get("source_column")
        if not source_col:
            feature_name = str(item.get("feature") or item.get("feature_rule") or "")
            if feature_name.startswith("num__"):
                source_col = feature_name.replace("num__", "", 1)
            elif feature_name.startswith("cat__"):
                raw = feature_name.replace("cat__", "", 1)
                source_col = raw.split("_", 1)[0]

        if not source_col:
            continue

        by_column[source_col] = by_column.get(source_col, 0.0) + _extract_score(item)

    explanation: List[Dict[str, Any]] = []
    for col in feature_columns:
        score = float(by_column.get(col, 0.0))
        if score > 0:
            effect = "increases_risk"
        elif score < 0:
            effect = "decreases_risk"
        else:
            effect = "not_in_top_factors"

        explanation.append(
            {
                "column": col,
                "input_value": payload.get(col),
                "score": score,
                "effect": effect,
            }
        )

    return explanation


def _require_trained_model():
    if predictor.training_artifacts is None:
        return jsonify({"error": "Model not trained. Call POST /train first."}), 400
    return None


@app.route("/", methods=["GET"])
def index() -> Any:
    return jsonify(
        {
            "service": "Crime Risk Prediction API",
            "status": "running",
            "dataset_default": str(DEFAULT_DATA_PATH.name),
            "endpoints": ["/health", "/train", "/predict", "/predict/options"],
        }
    )


@app.route("/health", methods=["GET"])
def health() -> Any:
    return jsonify({"status": "ok", "service": "Crime Risk Prediction API"})


@app.route("/train", methods=["POST"])
def train_model() -> Any:
    try:
        payload = request.get_json(silent=True) or {}

        data_path = _resolve_data_path(payload.get("data_path", runtime_state["data_path"]))
        target_column = payload.get("target_column", runtime_state["target_column"])
        max_training_rows = payload.get("max_training_rows")
        use_sensitive_features = bool(payload.get("use_sensitive_features", False))

        runtime_state["data_path"] = data_path

        df = pd.read_csv(data_path)
        train_result = predictor.train(
            df=df,
            target_column=target_column,
            protected_attribute=None,
            max_training_rows=max_training_rows,
            use_sensitive_features=use_sensitive_features,
        )

        runtime_state["target_column"] = train_result["target_column"]

        global_explanation = explainer.get_global_explanation(predictor)

        return jsonify(
            {
                "message": "Training completed successfully.",
                "training": train_result,
                "explainability": global_explanation,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/predict/options", methods=["GET"])
def prediction_options() -> Any:
    try:
        data_path = _resolve_data_path(request.args.get("data_path", runtime_state["data_path"]))
        df_raw = pd.read_csv(data_path, nrows=100000)

        feature_candidates = [
            "agency_type",
            "city",
            "state",
            "year",
            "month",
            "incident",
            "crime_type",
            "victim_age",
            "perpetrator_age",
            "relationship",
            "weapon",
            "victim_count",
            "perpetrator_count",
        ]

        categorical_options: Dict[str, List[str]] = {}
        numeric_defaults: Dict[str, Dict[str, float]] = {}

        for col in feature_candidates:
            normalized_col = col.lower().replace(" ", "_")
            for actual_col in df_raw.columns:
                actual_normalized = actual_col.lower().replace(" ", "_")
                if actual_normalized == normalized_col:
                    series = df_raw[actual_col]
                    
                    numeric = pd.to_numeric(series, errors="coerce")
                    if numeric.notna().sum() > series.notna().sum() * 0.8:
                        numeric_clean = numeric.dropna()
                        if len(numeric_clean) > 0:
                            numeric_defaults[col] = {
                                "min": float(numeric_clean.min()),
                                "max": float(numeric_clean.max()),
                                "default": float(numeric_clean.median()),
                            }
                    else:
                        values = (
                            series.astype(str)
                            .str.strip()
                            .replace("nan", "unknown")
                            .replace("", "unknown")
                            .fillna("unknown")
                            .value_counts(dropna=False)
                            .head(25)
                            .index.tolist()
                        )
                        if values:
                            categorical_options[col] = [str(v) for v in values]
                    break

        feature_columns = list(categorical_options.keys()) + list(numeric_defaults.keys())

        return jsonify(
            {
                "data_path": data_path,
                "feature_columns": feature_columns,
                "categorical_options": categorical_options,
                "numeric_defaults": numeric_defaults,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc), "traceback": str(type(exc))}), 500


@app.route("/predict", methods=["GET", "POST"])
def predict() -> Any:
    guard = _require_trained_model()
    if guard:
        return guard

    if request.method == "POST":
        payload = request.get_json(silent=True) or {}
    else:
        payload = request.args.to_dict()

    cast_fields = {
        "year": int,
        "incident": float,
        "victim_age": float,
        "perpetrator_age": float,
        "victim_count": float,
        "perpetrator_count": float,
    }

    for field, caster in cast_fields.items():
        if field in payload:
            try:
                payload[field] = caster(payload[field])
            except Exception:
                pass

    prediction = predictor.predict(payload)

    input_df = pd.DataFrame([{col: payload.get(col, None) for col in predictor.feature_columns}])
    local_explanation = explainer.get_local_explanation(predictor, input_df)
    local_items = local_explanation.get("local_explanation", [])
    local_explanation["input_feature_explanation"] = _build_input_feature_explanation(
        payload=payload,
        feature_columns=predictor.feature_columns,
        local_items=local_items,
    )

    return jsonify(
        {
            "prediction": prediction,
            "explanation": local_explanation,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
