import pandas as pd
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler, Normalizer, LabelEncoder

def load_data(filepath):
    """
    Loads data from a given filepath, supporting CSV and Excel files.
    Returns a pandas DataFrame or None if the format is unsupported or an error occurs.
    """
    if not filepath or not os.path.exists(filepath):
        return None

    try:
        file_ext = os.path.splitext(filepath)[1].lower()
        if file_ext == '.csv':
            return pd.read_csv(filepath)
        elif file_ext in ['.xls', '.xlsx']:
            return pd.read_excel(filepath)
        return None # Unsupported format
    except Exception:
        return None

def handle_missing_values(df, column, method, constant_value=''):
    """
    Handles missing values in a specific column of a DataFrame.
    Returns the updated DataFrame and a status message.
    """
    df_updated = df.copy()

    if method == 'drop_row':
        rows_before = len(df_updated)
        df_updated.dropna(subset=[column], inplace=True)
        rows_after = len(df_updated)
        status = f"Dropped {rows_before - rows_after} rows with missing values in '{column}'."
    elif method == 'drop_column':
        df_updated.drop(columns=[column], inplace=True)
        status = f"Dropped column '{column}'."
    elif method in ['mean', 'median']:
        if pd.api.types.is_numeric_dtype(df_updated[column]):
            fill_value = df_updated[column].mean() if method == 'mean' else df_updated[column].median()
            df_updated[column] = df_updated[column].fillna(fill_value)
            status = f"Filled missing values in '{column}' using the {method} ({fill_value:.2f})."
        else:
            status = f"Error: Method '{method}' can only be applied to numeric columns."
    elif method == 'mode':
        if df_updated[column].isnull().all():
            status = f"Error: Cannot use mode because column '{column}' contains only missing values."
        else:
            mode_value = df_updated[column].mode()[0]
            df_updated[column] = df_updated[column].fillna(mode_value)
            status = f"Filled missing values in '{column}' using mode ('{mode_value}')."
    elif method == 'constant':
        if constant_value == '':
            status = "Error: Please provide a constant value to fill."
        else:
            fill_value = constant_value
            if pd.api.types.is_numeric_dtype(df_updated[column]):
                try:
                    fill_value = pd.to_numeric(constant_value)
                except ValueError:
                    status = f"Error: Constant value '{constant_value}' is not a valid number for the numeric column '{column}'."
                    return df, status
            
            df_updated[column] = df_updated[column].fillna(fill_value)
            status = f"Filled missing values in '{column}' with the constant value '{fill_value}'."
    
    return df_updated, status

def scale_features(df, method):
    """
    Applies a scaling method to the numeric columns of a DataFrame.
    Returns the scaled DataFrame, a message, the selected method name, and its description.
    """
    df_scaled = df.copy()
    numeric_cols = df_scaled.select_dtypes(include=['number']).columns
    
    if len(numeric_cols) == 0:
        return None, "No numeric columns to scale.", "", ""

    scaler = None
    selected_method = ""
    method_description = ""

    if method == 'standard':
        scaler = StandardScaler()
        selected_method = "Standard Scaling"
        method_description = "StandardScaler standardizes features by removing the mean and scaling to unit variance. This is a column-wise operation."
    elif method == 'minmax':
        scaler = MinMaxScaler()
        selected_method = "Min-Max Scaling"
        method_description = "MinMaxScaler scales and translates each feature individually to a given range (typically [0, 1]). This is a column-wise operation."
    elif method == 'normalizer':
        scaler = Normalizer()
        selected_method = "Normalizer"
        method_description = "Normalizer scales each sample (row) independently to have unit norm (L1 or L2). This is a row-wise operation, often used for text classification or clustering, and may not be suitable for this type of dataset."

    if scaler:
        df_scaled[numeric_cols] = scaler.fit_transform(df_scaled[numeric_cols])
        return df_scaled, None, selected_method, method_description
    
    return None, "Invalid scaling method selected.", "", ""

def encode_features(df, column, method):
    """
    Applies encoding to a specific categorical column.
    Returns the updated DataFrame, a status message, and the code used.
    """
    df_encoded = df.copy()
    message = ""
    code_used = ""
    try:
        if method.lower() == 'label encoding':
            le = LabelEncoder()
            df_encoded[column] = le.fit_transform(df_encoded[column].astype(str))
            message = f"Label encoding applied to column '{column}'."
            code_used = "LabelEncoder()"
        elif method.lower() == 'one hot encoding':
            df_encoded = pd.get_dummies(df_encoded, columns=[column], prefix=column)
            message = f"One-hot encoding applied to column '{column}'."
            code_used = "pd.get_dummies()"
        else:
            message = f"Encoding method '{method}' not recognized."
            code_used = "None"
    except Exception as e:
        message = f"Error applying encoding: {str(e)}"
        code_used = "Error"
    return df_encoded, message, code_used