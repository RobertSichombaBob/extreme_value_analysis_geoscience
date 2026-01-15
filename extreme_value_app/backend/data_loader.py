# backend/data_loader.py
import pandas as pd
import numpy as np
from typing import Union, Dict, List, Optional
import io
import warnings

class DataValidator:
    """Advanced data validation and cleaning"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.validation_report = {}
    
    def has_numeric_columns(self) -> bool:
        """Check if dataframe has numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        return len(numeric_cols) > 0
    
    def get_numeric_columns(self) -> List[str]:
        """Get list of numeric columns"""
        return self.df.select_dtypes(include=[np.number]).columns.tolist()
    
    def get_column_statistics(self, column: str) -> Dict:
        """Get comprehensive statistics for a column"""
        series = self.df[column].dropna()
        
        return {
            'count': len(series),
            'mean': series.mean(),
            'std': series.std(),
            'min': series.min(),
            '25%': series.quantile(0.25),
            'median': series.median(),
            '75%': series.quantile(0.75),
            'max': series.max(),
            'skewness': series.skew(),
            'kurtosis': series.kurtosis(),
            'missing': self.df[column].isnull().sum(),
            'zeros': (series == 0).sum(),
            'negatives': (series < 0).sum()
        }
    
    def clean_series(self, series: pd.Series, method: str = 'log_transform') -> pd.Series:
        """Clean series based on selected method"""
        clean_series = series.copy().dropna()
        
        if method == 'log_transform':
            # Add constant to make all values positive
            min_val = clean_series.min()
            if min_val <= 0:
                shift = abs(min_val) + 1e-10
                clean_series = clean_series + shift
        
        elif method == 'shift_positive':
            min_val = clean_series.min()
            if min_val <= 0:
                clean_series = clean_series + abs(min_val) + 1e-10
        
        elif method == 'remove':
            clean_series = clean_series[clean_series > 0]
        
        return clean_series

def load_dataset(file_path_or_buffer, numeric_only: bool = True) -> pd.DataFrame:
    """
    Advanced dataset loader with automatic format detection
    
    Parameters:
    -----------
    file_path_or_buffer : str or file-like object
        Path to file or file buffer
    numeric_only : bool
        If True, keep only numeric columns
    
    Returns:
    --------
    pandas.DataFrame
    """
    try:
        # Handle file buffer (Streamlit upload)
        if hasattr(file_path_or_buffer, 'read'):
            content = file_path_or_buffer.read()
            
            # Try to detect format
            if hasattr(file_path_or_buffer, 'name'):
                filename = file_path_or_buffer.name.lower()
                
                if filename.endswith('.csv'):
                    df = pd.read_csv(io.BytesIO(content))
                elif filename.endswith(('.xlsx', '.xls')):
                    df = pd.read_excel(io.BytesIO(content))
                elif filename.endswith('.parquet'):
                    df = pd.read_parquet(io.BytesIO(content))
                elif filename.endswith('.txt'):
                    # Try different delimiters
                    try:
                        df = pd.read_csv(io.BytesIO(content), delim_whitespace=True)
                    except:
                        df = pd.read_csv(io.BytesIO(content), delimiter='\t')
                else:
                    # Try CSV as default
                    try:
                        df = pd.read_csv(io.BytesIO(content))
                    except:
                        # Try with different encodings
                        for encoding in ['utf-8', 'latin-1', 'iso-8859-1']:
                            try:
                                df = pd.read_csv(io.StringIO(content.decode(encoding)))
                                break
                            except:
                                continue
        else:
            # Handle file path
            if str(file_path_or_buffer).endswith('.csv'):
                df = pd.read_csv(file_path_or_buffer)
            elif str(file_path_or_buffer).endswith(('.xlsx', '.xls')):
                df = pd.read_excel(file_path_or_buffer)
            elif str(file_path_or_buffer).endswith('.parquet'):
                df = pd.read_parquet(file_path_or_buffer)
            elif str(file_path_or_buffer).endswith('.txt'):
                try:
                    df = pd.read_csv(file_path_or_buffer, delim_whitespace=True)
                except:
                    df = pd.read_csv(file_path_or_buffer, delimiter='\t')
            else:
                raise ValueError(f"Unsupported file type: {file_path_or_buffer}")
        
        # Keep only numeric columns if requested
        if numeric_only:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                df = df[numeric_cols]
            else:
                warnings.warn("No numeric columns found in dataset")
        
        # Generate data summary
        print(f"Dataset loaded successfully:")
        print(f"  Shape: {df.shape}")
        print(f"  Columns: {list(df.columns)}")
        print(f"  Numeric columns: {df.select_dtypes(include=[np.number]).columns.tolist()}")
        
        return df
        
    except Exception as e:
        raise ValueError(f"Error loading dataset: {str(e)}")