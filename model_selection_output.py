import joblib
import json

def select_and_save_best_model(task_type, results, best_models, output_path='best_model.joblib', report_path='report.json'):
    """
    Select the best model based on validation score and save it.
    
    Parameters:
    - task_type: str
    - results: dict of evaluation metrics
    - best_models: dict of fitted models
    - output_path: str, path to save the model
    - report_path: str, path to save the report
    
    Returns:
    - best_model_name: str
    """
    if task_type == 'classification':
        best_model_name = max(results, key=lambda x: results[x]['val_accuracy'])
    else:
        best_model_name = min(results, key=lambda x: results[x]['val_mse'])
    
    best_model = best_models[best_model_name]
    
    joblib.dump(best_model, output_path)
    print(f"Best model '{best_model_name}' saved to {output_path}")
    
    with open(report_path, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Report saved to {report_path}")
    
    return best_model_name