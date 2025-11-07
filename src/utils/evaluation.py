from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score

def evaluate_clustering(data, labels):
    """
    Calculate various clustering quality metrics
    """
    metrics = {
        'silhouette': silhouette_score(data, labels),
        'calinski_harabasz': calinski_harabasz_score(data, labels),
        'davies_bouldin': davies_bouldin_score(data, labels)
    }
    return metrics

def compare_clustering_results(data, kmeans_labels, dbscan_labels):
    """
    Compare different clustering algorithms
    """
    results = {
        'KMeans': evaluate_clustering(data, kmeans_labels),
        'DBSCAN': evaluate_clustering(data, dbscan_labels)
    }
    return results