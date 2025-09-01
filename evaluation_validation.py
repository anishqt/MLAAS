from sklearn.metrics import accuracy_score, mean_squared_error

def evaluate_models(task_type, best_models, X_val, y_val, X_test, y_test):
    """
    Evaluate models on validation and test sets.
    
    Parameters:
    - task_type: str
    - best_models: dict of fitted models
    - X_val, y_val: validation data
    - X_test, y_test: test data
    
    Returns:
    - results: dict of evaluation metrics
    """
    results = {}
    
    for name, model in best_models.items():
        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)
        
        if task_type == 'classification':
            val_score = accuracy_score(y_val, val_pred)
            test_score = accuracy_score(y_test, test_pred)
            metric = 'accuracy'
        else:
            val_score = mean_squared_error(y_val, val_pred)
            test_score = mean_squared_error(y_test, test_pred)
            metric = 'mse'
        
        results[name] = {f'val_{metric}': val_score, f'test_{metric}': test_score}
        
        print(f"{name} - Val {metric.capitalize()}: {val_score:.4f}, Test {metric.capitalize()}: {test_score:.4f}")
    
    return results