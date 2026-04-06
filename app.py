from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Solar Energy Yield Predictor", page_icon="☀️", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "wrexham_solar_model.pkl"
SCALER_PATH = BASE_DIR / "wrexham_solar_scaler.pkl"
FEATURES_PATH = BASE_DIR / "feature_names.pkl"

DEFAULT_FEATURES = [
    "Temp_C",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "temp_irradiance_interaction",
]


def load_joblib(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path.name}")
    import joblib
    return joblib.load(path)


@st.cache_resource
def load_assets():
    model = load_joblib(MODEL_PATH)
    scaler = load_joblib(SCALER_PATH)

    try:
        saved_features = load_joblib(FEATURES_PATH)
        if not isinstance(saved_features, (list, tuple)):
            saved_features = []
        saved_features = list(saved_features)
    except Exception:
        saved_features = []

    scaler_features = list(getattr(scaler, "feature_names_in_", []))
    model_features = list(getattr(model, "feature_names_in_", []))

    if scaler_features and model_features:
        feature_order = [f for f in scaler_features if f in model_features]
    elif scaler_features:
        feature_order = scaler_features
    elif model_features:
        feature_order = model_features
    elif saved_features:
        feature_order = saved_features
    else:
        feature_order = DEFAULT_FEATURES

    return model, scaler, feature_order, saved_features, scaler_features, model_features


def compute_feature_map(irradiance: float, temp_c: float, hour: int, month: int) -> dict:
    hour_angle = 2 * np.pi * (hour / 24.0)
    month_angle = 2 * np.pi * ((month - 1) / 12.0)

    return {
        "Irradiance": float(irradiance),
        "Temp_C": float(temp_c),
        "hour_sin": float(np.sin(hour_angle)),
        "hour_cos": float(np.cos(hour_angle)),
        "month_sin": float(np.sin(month_angle)),
        "month_cos": float(np.cos(month_angle)),
        "temp_irradiance_interaction": float(temp_c * irradiance),
    }


def build_feature_frame(feature_order, irradiance: float, temp_c: float, hour: int, month: int) -> pd.DataFrame:
    feature_map = compute_feature_map(irradiance, temp_c, hour, month)
    missing = [f for f in feature_order if f not in feature_map]
    if missing:
        raise ValueError(f"Missing required features for this model: {missing}")
    return pd.DataFrame([{f: feature_map[f] for f in feature_order}])


def human_label(prediction_value):
    label_map = {0: "Low Yield", 1: "Medium Yield", 2: "High Yield"}
    return label_map.get(int(prediction_value), f"Class {prediction_value}")


def predict_single(model, scaler, feature_order, irradiance: float, temp_c: float, hour: int, month: int):
    input_df = build_feature_frame(feature_order, irradiance, temp_c, hour, month)
    scaled_input = scaler.transform(input_df)
    pred = model.predict(scaled_input)[0]

    probabilities = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(scaled_input)[0]
        classes = getattr(model, "classes_", list(range(len(proba))))
        probabilities = pd.DataFrame({
            "Yield Class": [human_label(c) for c in classes],
            "Probability": np.round(proba, 4)
        }).sort_values("Probability", ascending=False)

    return input_df, pred, probabilities


def prepare_batch_dataframe(df: pd.DataFrame, feature_order: list) -> pd.DataFrame:
    required_cols = ["Irradiance", "Temp_C", "Hour", "Month"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Uploaded CSV must include columns {required_cols}. Missing: {missing}")

    rows = []
    for _, row in df.iterrows():
        feature_map = compute_feature_map(
            irradiance=float(row["Irradiance"]),
            temp_c=float(row["Temp_C"]),
            hour=int(row["Hour"]),
            month=int(row["Month"]),
        )
        rows.append({f: feature_map[f] for f in feature_order})

    return pd.DataFrame(rows)


def main():
    st.title("☀️ Solar Energy Yield Predictor")
    st.write("Predict the solar energy yield class from temperature, time, and irradiance-derived features.")

    try:
        model, scaler, feature_order, saved_features, scaler_features, model_features = load_assets()
    except Exception as exc:
        st.error(f"Error loading model files: {type(exc).__name__}: {exc}")
        st.stop()

    with st.expander("Deployment diagnostics", expanded=False):
        try:
            import sklearn
            sklearn_ver = sklearn.__version__
        except Exception:
            sklearn_ver = "unknown"

        st.code(
            f"Python: {platform.python_version()}\n"
            f"scikit-learn: {sklearn_ver}\n"
            f"Base directory: {BASE_DIR}\n"
            f"Model exists: {MODEL_PATH.exists()}\n"
            f"Scaler exists: {SCALER_PATH.exists()}\n"
            f"Features exists: {FEATURES_PATH.exists()}\n"
            f"feature_names.pkl: {saved_features}\n"
            f"scaler.feature_names_in_: {scaler_features}\n"
            f"model.feature_names_in_: {model_features}\n"
            f"Using feature order: {feature_order}"
        )

    if saved_features and scaler_features and set(saved_features) != set(scaler_features):
        st.warning(
            "Feature mismatch detected: feature_names.pkl does not match the scaler/model training features. "
            "The app is using the scaler/model feature names to avoid prediction errors."
        )

    st.sidebar.header("Prediction Mode")
    mode = st.sidebar.radio("Choose mode", ["Single Prediction", "Batch Prediction"])

    if mode == "Single Prediction":
        c1, c2 = st.columns(2)
        with c1:
            irradiance = st.number_input("Solar Irradiance (W/m²)", min_value=0.0, max_value=2000.0, value=550.0, step=1.0)
            temp_c = st.number_input("Ambient Temperature (°C)", min_value=-30.0, max_value=60.0, value=18.0, step=0.1)
        with c2:
            hour = st.slider("Hour of Day", min_value=0, max_value=23, value=12)
            month = st.slider("Month of Year", min_value=1, max_value=12, value=6)

        if st.button("Predict Yield"):
            try:
                input_df, pred, probabilities = predict_single(model, scaler, feature_order, irradiance, temp_c, hour, month)
                st.subheader("Prediction Result")
                st.success(f"Predicted Yield Category: {human_label(pred)}")
                st.subheader("Actual Model Input Used")
                st.dataframe(input_df, use_container_width=True)
                if probabilities is not None:
                    st.subheader("Prediction Probabilities")
                    st.dataframe(probabilities, use_container_width=True)
            except Exception as exc:
                st.error(f"Prediction failed: {type(exc).__name__}: {exc}")

    else:
        st.subheader("Batch Prediction")
        uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
        st.caption("Required CSV columns: Irradiance, Temp_C, Hour, Month")

        if uploaded_file is not None:
            try:
                raw_df = pd.read_csv(uploaded_file)
                model_input_df = prepare_batch_dataframe(raw_df, feature_order)
                scaled_batch = scaler.transform(model_input_df)
                predictions = model.predict(scaled_batch)

                results_df = raw_df.copy()
                results_df["Predicted_Class"] = predictions
                results_df["Predicted_Label"] = [human_label(p) for p in predictions]

                if hasattr(model, "predict_proba"):
                    probas = model.predict_proba(scaled_batch)
                    classes = getattr(model, "classes_", list(range(probas.shape[1])))
                    for idx, cls in enumerate(classes):
                        results_df[f"Probability_{human_label(cls)}"] = np.round(probas[:, idx], 4)

                st.dataframe(results_df, use_container_width=True)
                st.download_button(
                    label="Download Predictions as CSV",
                    data=results_df.to_csv(index=False).encode("utf-8"),
                    file_name="solar_yield_predictions.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch prediction failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
