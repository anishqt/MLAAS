from flask import Flask, request, jsonify
import pandas as pd
import io
import os
from initialize_automl import initialize_automl
from data_preparation import prepare_data
from model_selection_training import train_models
from evaluation_validation import evaluate_models
from model_selection_output import select_and_save_best_model
from advanced_features import ensemble_models, feature_importance
import json

app = Flask(__name__)

@app.route('/run_automl', methods=['POST'])
def run_automl():
    try:
        task_type = request.form['task_type']
        target_column = request.form['target_column']
        feature_columns = request.form.get('feature_columns', None)
        hyperparam_config = request.form.get('hyperparam_config', None)
        enable_advanced = request.form.get('enable_advanced', 'false').lower() == 'true'

        if 'file' not in request.files:
            return jsonify({"error": "No file uploaded"}), 400
        file = request.files['file']
        filename = file.filename
        file_ext = os.path.splitext(filename)[1].lower()

        if file_ext not in ['.csv', '.cdf']:
            return jsonify({"error": "Unsupported file format. Use .csv or .cdf"}), 400

        # Handle file as file-like object
        dataset_path = io.BytesIO(file.read())
        feature_columns = feature_columns.split(',') if feature_columns else None
        hyperparam_config = json.loads(hyperparam_config) if hyperparam_config else None

        df = initialize_automl(task_type, dataset_path, target_column, feature_columns)
        X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = prepare_data(df, target_column)
        preprocessor.fit(X_train)
        best_models = train_models(task_type, X_train, y_train, preprocessor, hyperparam_config)
        results = evaluate_models(task_type, best_models, X_val, y_val, X_test, y_test)
        best_model_name = select_and_save_best_model(task_type, results, best_models)

        response = {"best_model": best_model_name, "results": results}
        if enable_advanced:
            ensemble = ensemble_models(task_type, best_models, X_train, y_train)
            feature_importance(best_models[best_model_name], X_train)
            response["feature_importance"] = "Saved as feature_importance.png"

        return jsonify(response)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000)