"""
Shared ML pipeline components for the Telecom Churn project.
Updated for Classification (F1 Score).
"""

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import RidgeClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

cat_pipeline = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False)
)

# Pipeline for Numerical Variables
num_pipeline = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler()
)

def build_preprocessing():
    """
    Returns the ColumnTransformer for the Churn dataset.
    Identifies categorical vs numerical columns automatically.
    """
    preprocessing = ColumnTransformer(
        [
            ("cat", cat_pipeline, make_column_selector(dtype_include=['object', 'category'])),
            ("num", num_pipeline, make_column_selector(dtype_include=np.number)),
        ],
        remainder="drop", 
        verbose_feature_names_out=False
    )
    return preprocessing

def make_estimator_for_name(name: str):
    """
    Returns an unconfigured CLASSIFIER instance.
    """
    if name == "ridge":
        return RidgeClassifier(random_state=42)
    
    elif name == "histgradientboosting":
        return HistGradientBoostingClassifier(random_state=42)
    
    elif name == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_estimators=100,
            n_jobs=-1
        )
    
    elif name == "lightgbm":
        return LGBMClassifier(
            objective="binary",
            random_state=42,
            n_estimators=100,
            n_jobs=-1,
            verbose=-1
        )
    
    else:
        raise ValueError(f"Unknown model name: {name}")