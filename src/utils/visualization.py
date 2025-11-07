import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def plot_elbow_curve(K_range, inertias):
    """
    Plot elbow curve for KMeans clustering
    """
    plt.figure(figsize=(10, 6))
    plt.plot(K_range, inertias, 'bo-')
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Inertia')
    plt.title('Elbow Method for Optimal K')
    plt.grid(True)
    return plt.gcf()

def plot_clusters_2d(data_2d, labels, algorithm_name='Clustering'):
    """
    Plot 2D visualization of clusters
    """
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(data_2d[:, 0], data_2d[:, 1], 
                         c=labels, cmap='viridis', 
                         alpha=0.6)
    plt.colorbar(scatter)
    plt.xlabel('First Principal Component')
    plt.ylabel('Second Principal Component')
    plt.title(f'{algorithm_name} Results (2D PCA)')
    plt.grid(True)
    return plt.gcf()

def plot_cluster_profiles(cluster_stats, feature_names):
    """
    Plot feature distributions for each cluster
    """
    n_features = len(feature_names)
    n_clusters = len(cluster_stats)
    
    fig, axes = plt.subplots(n_features, 1, figsize=(12, 4*n_features))
    
    for i, feature in enumerate(feature_names):
        cluster_means = [stats[feature] for stats in cluster_stats]
        axes[i].bar(range(n_clusters), cluster_means)
        axes[i].set_xlabel('Cluster')
        axes[i].set_ylabel(feature)
        axes[i].set_title(f'Average {feature} by Cluster')
    
    plt.tight_layout()
    return fig