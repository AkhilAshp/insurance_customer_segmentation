import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA

def load_and_preprocess_data(file_path):
    """
    Load and preprocess the insurance customer data
    """
    # Read data
    df = pd.read_csv(file_path)
    
    # Drop ID column
    if 'id' in df.columns:
        df.drop(columns=['id'], inplace=True)
    
    # Encode categorical variables
    le = LabelEncoder()
    categorical_cols = ['Gender', 'Vehicle_Age', 'Vehicle_Damage']
    for col in categorical_cols:
        if col in df.columns:
            df[col] = le.fit_transform(df[col])
    
    return df

def scale_and_reduce_dimensions(data, n_components=2):
    """
    Scale features and apply PCA
    """
    # Scale features
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(data)
    
    # Apply PCA
    pca = PCA(n_components=n_components, random_state=42)
    reduced_data = pca.fit_transform(scaled_data)
    
    return reduced_data, pca.explained_variance_ratio_

def calculate_cluster_statistics(df, cluster_labels):
    """
    Calculate summary statistics for each cluster
    """
    df_with_clusters = df.copy()
    df_with_clusters['Cluster'] = cluster_labels
    
    cluster_stats = df_with_clusters.groupby('Cluster').agg({
        'Age': ['mean', 'std'],
        'Annual_Premium': ['mean', 'std'],
        'Previously_Insured': 'mean',
        'Vintage': ['mean', 'std']
    })
    
    return cluster_stats