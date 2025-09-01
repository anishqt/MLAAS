import argparse
from initialize_automl import initialize_automl
from data_preparation import prepare_data
from model_selection_training import train_models
from evaluation_validation import evaluate_models
from model_selection_output import select_and_save_best_model
from advanced_features import ensemble_models, feature_importance

def main():
    parser = argparse.ArgumentParser(description="AutoML as a Service: Run AutoML for classification or regression with CSV/CDF datasets.")
    parser.add_argument('--task_type', type=str, required=True, choices=['classification', 'regression'], help="Task type: classification or regression")
    parser.add_argument('--dataset_path', type=str, required=True, help="Path to the CSV or CDF dataset")
    parser.add_argument('--target_column', type=str, required=True, help="Name of the target (dependent) column")
    parser.add_argument('--feature_columns', type=str, default=None, help="Comma-separated list of feature (independent) columns (default: all except target)")
    parser.add_argument('--hyperparam_config', type=str, default=None, help="Path to JSON file for custom hyperparameter grids")
    parser.add_argument('--output_model_path', type=str, default='best_model.joblib', help="Path to save the best model")
    parser.add_argument('--report_path', type=str, default='report.json', help="Path to save the report")
    parser.add_argument('--enable_advanced', action='store_true', help="Enable advanced features like ensemble and feature importance")

    args = parser.parse_args()

    # Process feature_columns
    feature_columns = args.feature_columns.split(',') if args.feature_columns else None

    # Step 1: Initialize
    df = initialize_automl(args.task_type, args.dataset_path, args.target_column, feature_columns)

    # Step 2: Prepare Data
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = prepare_data(df, args.target_column)

    # Fit preprocessor on train data
    preprocessor.fit(X_train)

    # Step 3: Train Models
    best_models = train_models(args.task_type, X_train, y_train, preprocessor, args.hyperparam_config)

    # Step 4: Evaluate
    results = evaluate_models(args.task_type, best_models, X_val, y_val, X_test, y_test)

    # Step 5: Select and Output
    best_model_name = select_and_save_best_model(args.task_type, results, best_models, args.output_model_path, args.report_path)

    # Step 6: Advanced (Optional)
    if args.enable_advanced:
        ensemble = ensemble_models(args.task_type, best_models, X_train, y_train)
        feature_importance(best_models[best_model_name], X_train)

if __name__ == "__main__":
    main()