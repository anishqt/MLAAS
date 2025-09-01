import pandas as pd
import cdflib
import os

def initialize_automl(task_type, dataset_path, target_column, feature_columns=None, min_samples=100):
    """
    Initialize the AutoML job, supporting CSV and CDF files.
    
    Parameters:
    - task_type: str, 'classification' or 'regression'
    - dataset_path: str or file-like object, path to CSV/CDF file or file-like object
    - target_column: str, name of the target column
    - feature_columns: list of str, optional, specific features to use (default: all except target)
    - min_samples: int, minimum number of samples required (default: 100)
    
    Returns:
    - df: pandas DataFrame with selected columns
    """
    if task_type not in ['classification', 'regression']:
        raise ValueError("Task type must be 'classification' or 'regression'.")
    
    # Determine file type and load accordingly
    if isinstance(dataset_path, str):
        file_ext = os.path.splitext(dataset_path)[1].lower()
        if file_ext == '.csv':
            df = pd.read_csv(dataset_path)
        elif file_ext == '.cdf':
            cdf_file = cdflib.CDF(dataset_path)
            # Convert CDF variables to DataFrame (assumes variables are tabular)
            cdf_data = {var: cdf_file.varget(var) for var in cdf_file.cdf_info()['zVariables']}
            df = pd.DataFrame(cdf_data)
        else:
            raise ValueError("Unsupported file format. Use .csv or .cdf")
    else:
        # Handle file-like object (e.g., Streamlit/Flask upload)
        try:
            df = pd.read_csv(dataset_path)
        except:
            try:
                # Save temporarily to read CDF
                with open('temp.cdf', 'wb') as f:
                    f.write(dataset_path.read())
                cdf_file = cdflib.CDF('temp.cdf')
                cdf_data = {var: cdf_file.varget(var) for var in cdf_file.cdf_info()['zVariables']}
                df = pd.DataFrame(cdf_data)
                os.remove('temp.cdf')
            except:
                raise ValueError("Failed to read file as CSV or CDF")
    
    if len(df) <= min_samples:
        raise ValueError(f"Dataset must have more than {min_samples} samples. Current size: {len(df)}")
    
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' not found in dataset.")
    
    if feature_columns is None:
        feature_columns = [col for col in df.columns if col != target_column]
    else:
        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Feature columns not found: {missing}")
    
    df = df[feature_columns + [target_column]]
    
    print(f"AutoML job initialized for {task_type} with dataset of shape {df.shape}, target '{target_column}', and features {feature_columns}.")
    return df