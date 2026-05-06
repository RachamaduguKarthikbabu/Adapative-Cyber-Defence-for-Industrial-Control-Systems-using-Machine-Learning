import pandas as pd
import numpy as np
import streamlit as st
from config import SELECTED_FEATURES

@st.cache_data
def load_data(filepath):
    """Load and preprocess the dataset"""
    try:
        df = pd.read_csv(filepath)
        
        # Sample data if too large (for faster training in Streamlit)
        if len(df) > 30000:
            df = df.sample(n=30000, random_state=42)
        
        # Clean column names
        df.columns = df.columns.str.strip()
        
        # Handle infinite values
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        
        # Handle Label column (case insensitive)
        label_col = None
        for col in ['Label', 'label', ' Label']:
            if col in df.columns:
                label_col = col
                break
        
        if label_col:
            df.rename(columns={label_col: 'Label'}, inplace=True)
        
        return df
    except FileNotFoundError:
        return None
    except Exception as e:
        st.error(f"Error loading data: {e}")
        return None

def get_available_features(df):
    """Get features available in the dataset from selected features"""
    available = [f for f in SELECTED_FEATURES if f in df.columns]
    
    # If not enough features, try to get all numeric columns
    if len(available) < 5:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'Label' in numeric_cols:
            numeric_cols.remove('Label')
        available = numeric_cols
    
    return available
