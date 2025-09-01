import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def prepare_data(df, target_column, test_size=0.15, val_size=0.15, random_state=42):
    """
    Prepare the data: handle missing values, encode categoricals, and split into train/val/test.
    
    Parameters:
    - df: pandas DataFrame
    - target_column: str
    - test_size: float, proportion for test set
    - val_size: float, proportion for validation set (from remaining after test split)
    - random_state: int
    
    Returns:
    - X_train, X_val, X_test, y_train, y_val, y_test
    - preprocessor: fitted ColumnTransformer
    """
    X = df.drop(columns=[target_column])
    y = df[target_column]
    
    # Identify numerical and categorical columns
    numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    
    # Preprocessing pipelines
    numerical_transformer = SimpleImputer(strategy='mean')
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ])
    
    # Split data: first split off test set, then split remaining into train/val
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
    val_adjusted = val_size / (1 - test_size)  # Adjust val_size for the remaining data
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_adjusted, random_state=random_state)
    
    print(f"Data split: Train {len(X_train)}, Val {len(X_val)}, Test {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test, preprocessor