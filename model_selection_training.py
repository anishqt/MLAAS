import mlflow
import mlflow.sklearn
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.pipeline import Pipeline
import json

def get_candidates(task_type, hyperparam_config=None):
    """
    Get candidate models and their hyperparameter grids based on task type.
    
    Parameters:
    - task_type: str, 'classification' or 'regression'
    - hyperparam_config: dict or str (path to JSON), optional custom hyperparams
    
    Returns:
    - candidates: dict of model configs
    """
    if isinstance(hyperparam_config, str):
        with open(hyperparam_config, 'r') as f:
            hyperparam_config = json.load(f)
    
    if task_type == 'classification':
        candidates = {
            'LogisticRegression': {
                'model': LogisticRegression(max_iter=1000),
                'params': {'classifier__C': [0.1, 1, 10]}
            },
            'RandomForest': {
                'model': RandomForestClassifier(),
                'params': {'classifier__n_estimators': [50, 100], 'classifier__max_depth': [None, 10, 20]}
            },
            'GradientBoosting': {
                'model': GradientBoostingClassifier(),
                'params': {'classifier__n_estimators': [50, 100], 'classifier__learning_rate': [0.01, 0.1]}
            }
        }
    elif task_type == 'regression':
        candidates = {
            'LinearRegression': {
                'model': LinearRegression(),
                'params': {}  # No hyperparameters for basic linear regression
            },
            'RandomForest': {
                'model': RandomForestRegressor(),
                'params': {'classifier__n_estimators': [50, 100], 'classifier__max_depth': [None, 10, 20]}
            },
            'GradientBoosting': {
                'model': GradientBoostingRegressor(),
                'params': {'classifier__n_estimators': [50, 100], 'classifier__learning_rate': [0.01, 0.1]}
            }
        }
    
    if hyperparam_config:
        for model_name, params in hyperparam_config.items():
            if model_name in candidates:
                candidates[model_name]['params'].update(params)
    
    return candidates

def train_models(task_type, X_train, y_train, preprocessor, hyperparam_config=None, cv_folds=5):
    """
    Train candidate models with hyperparameter tuning using k-fold CV.
    
    Parameters:
    - task_type: str
    - X_train, y_train: training data
    - preprocessor: fitted ColumnTransformer
    - hyperparam_config: dict or path to JSON, optional
    - cv_folds: int, number of folds for cross-validation
    
    Returns:
    - best_models: dict of best estimators for each algorithm
    """
    candidates = get_candidates(task_type, hyperparam_config)
    
    if task_type == 'classification':
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scoring = 'accuracy'
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scoring = 'neg_mean_squared_error'
    
    best_models = {}
    
    for name, config in candidates.items():
        with mlflow.start_run(run_name=name):
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', config['model'])
            ])
            
            grid_search = GridSearchCV(pipeline, config['params'], cv=cv, scoring=scoring, n_jobs=-1)
            grid_search.fit(X_train, y_train)
            
            best_models[name] = grid_search.best_estimator_
            
            mlflow.log_params(grid_search.best_params_)
            if task_type == 'classification':
                mlflow.log_metric('best_cv_accuracy', grid_search.best_score_)
            else:
                mlflow.log_metric('best_cv_neg_mse', grid_search.best_score_)
            mlflow.sklearn.log_model(grid_search.best_estimator_, name)
            
            print(f"{name} trained with best CV score: {grid_search.best_score_:.4f}")
    
    return best_models