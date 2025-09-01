import streamlit as st
import pandas as pd
import io
from initialize_automl import initialize_automl
from data_preparation import prepare_data
from model_selection_training import train_models
from evaluation_validation import evaluate_models
from model_selection_output import select_and_save_best_model
from advanced_features import ensemble_models, feature_importance

st.title("AutoML as a Service")

# File upload
uploaded_file = st.file_uploader("Upload CSV or CDF dataset", type=["csv", "cdf"])
if uploaded_file:
    df = initialize_automl("classification", uploaded_file, "dummy")  # Dummy call to get columns
    st.write("Dataset Preview:", df.head())

    # Task type selection
    task_type = st.selectbox("Task Type", ["classification", "regression"])

    # Column selection
    target_column = st.selectbox("Target (Dependent) Column", df.columns)
    feature_columns = st.multiselect("Feature (Independent) Columns", [col for col in df.columns if col != target_column], default=[col for col in df.columns if col != target_column])

    # Hyperparameter config
    hyperparam_config = st.text_area("Custom Hyperparameters (JSON, optional)", "{}")
    import json
    try:
        hyperparam_config = json.loads(hyperparam_config)
    except:
        hyperparam_config = None
        st.warning("Invalid JSON; using default hyperparameters.")

    # Advanced features
    enable_advanced = st.checkbox("Enable Advanced Features (Ensemble, Feature Importance)")

    if st.button("Run AutoML"):
        with st.spinner("Running AutoML..."):
            uploaded_file.seek(0)  # Reset file pointer
            df = initialize_automl(task_type, uploaded_file, target_column, feature_columns)
            X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = prepare_data(df, target_column)
            preprocessor.fit(X_train)
            best_models = train_models(task_type, X_train, y_train, preprocessor, hyperparam_config)
            results = evaluate_models(task_type, best_models, X_val, y_val, X_test, y_test)
            best_model_name = select_and_save_best_model(task_type, results, best_models)
            st.write(f"Best Model: {best_model_name}")
            st.write("Results:", results)

            if enable_advanced:
                ensemble = ensemble_models(task_type, best_models, X_train, y_train)
                feature_importance(best_models[best_model_name], X_train)
                st.image("feature_importance.png")