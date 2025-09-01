from sklearn.ensemble import VotingClassifier, VotingRegressor
import shap
import matplotlib.pyplot as plt

def ensemble_models(task_type, best_models, X_train, y_train, ensemble_name='VotingEnsemble'):
    """
    Create an ensemble of the best models.
    
    Parameters:
    - task_type: str
    - best_models: dict of fitted models
    - X_train, y_train: training data (for refitting if needed)
    - ensemble_name: str
    
    Returns:
    - ensemble: fitted VotingClassifier or VotingRegressor
    """
    estimators = [(name, model.named_steps['classifier']) for name, model in best_models.items()]  # Extract classifiers
    if task_type == 'classification':
        ensemble = VotingClassifier(estimators=estimators, voting='soft')
    else:
        ensemble = VotingRegressor(estimators=estimators)
    
    # To fit, we need to preprocess X_train
    preprocessor = list(best_models.values())[0].named_steps['preprocessor']  # Assume same preprocessor
    ensemble.fit(preprocessor.transform(X_train), y_train)
    
    print(f"Ensemble '{ensemble_name}' created and fitted.")
    return ensemble

def feature_importance(model, X, feature_names=None, output_path='feature_importance.png'):
    """
    Analyze feature importance (for tree-based models) or use SHAP.
    
    Parameters:
    - model: fitted model (assumes pipeline with 'classifier')
    - X: data to explain
    - feature_names: list of feature names (optional)
    - output_path: str, path to save plot
    """
    classifier = model.named_steps['classifier']
    
    if hasattr(classifier, 'feature_importances_'):
        importances = classifier.feature_importances_
        if feature_names is None:
            feature_names = model.named_steps['preprocessor'].get_feature_names_out()
        
        plt.figure(figsize=(10, 6))
        plt.barh(feature_names, importances)
        plt.xlabel('Importance')
        plt.title('Feature Importance')
        plt.savefig(output_path)
        print(f"Feature importance plot saved to {output_path}")
    else:
        print("Model does not have built-in feature importances. Using SHAP.")
        explainer = shap.Explainer(classifier, model.named_steps['preprocessor'].transform(X))
        shap_values = explainer(model.named_steps['preprocessor'].transform(X))
        shap.summary_plot(shap_values, model.named_steps['preprocessor'].transform(X), feature_names=model.named_steps['preprocessor'].get_feature_names_out(), show=False)
        plt.savefig(output_path)
        print(f"SHAP summary plot saved to {output_path}")

def model_interpretability(model, X, instance_index=0):
    """
    Use SHAP for model interpretability on a single instance.
    
    Parameters:
    - model: fitted model
    - X: data
    - instance_index: int, index of instance to explain
    """
    explainer = shap.Explainer(model.named_steps['classifier'], model.named_steps['preprocessor'].transform(X))
    shap_values = explainer(model.named_steps['preprocessor'].transform(X.iloc[[instance_index]]))
    shap.initjs()
    return shap.force_plot(explainer.expected_value, shap_values[0], X.iloc[instance_index])