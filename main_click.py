import click
from initialize_automl import initialize_automl
from data_preparation import prepare_data
from model_selection_training import train_models
from evaluation_validation import evaluate_models
from model_selection_output import select_and_save_best_model
from advanced_features import ensemble_models, feature_importance

@click.command()
@click.option('--task_type', required=True, type=click.Choice(['classification', 'regression']), help="Task type")
@click.option('--dataset_path', required=True, type=click.Path(exists=True), help="Path to CSV or CDF dataset")
@click.option('--target_column', required=True, help="Target column name")
@click.option('--feature_columns', default=None, help="Comma-separated feature columns (default: all except target)")
@click.option('--hyperparam_config', default=None, type=click.Path(exists=True), help="Path to JSON hyperparameter config")
@click.option('--output_model_path', default='best_model.joblib', help="Path to save best model")
@click.option('--report_path', default='report.json', help="Path to save report")
@click.option('--enable_advanced', is_flag=True, help="Enable advanced features")
def run_automl(task_type, dataset_path, target_column, feature_columns, hyperparam_config, output_model_path, report_path, enable_advanced):
    feature_columns = feature_columns.split(',') if feature_columns else None
    df = initialize_automl(task_type, dataset_path, target_column, feature_columns)
    X_train, X_val, X_test, y_train, y_val, y_test, preprocessor = prepare_data(df, target_column)
    preprocessor.fit(X_train)
    best_models = train_models(task_type, X_train, y_train, preprocessor, hyperparam_config)
    results = evaluate_models(task_type, best_models, X_val, y_val, X_test, y_test)
    best_model_name = select_and_save_best_model(task_type, results, best_models, output_model_path, report_path)
    if enable_advanced:
        ensemble = ensemble_models(task_type, best_models, X_train, y_train)
        feature_importance(best_models[best_model_name], X_train)

if __name__ == "__main__":
    run_automl()