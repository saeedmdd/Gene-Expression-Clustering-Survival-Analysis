"""Clustering and dimensionality reduction utilities for transcriptomics analysis.

This module provides type-hinted, production-grade functions for PCA and K-means
clustering analysis of gene expression data.

Mathematical Background:
-----------------------
PCA (Principal Component Analysis):
- Finds orthogonal directions (principal components) that maximize variance
- Based on eigendecomposition of the covariance matrix: C = X^T X / (n-1)
- First PC captures most variance, subsequent PCs capture remaining variance
- Time complexity: O(min(n, p)^2 * max(n, p)) for SVD approach
- Space complexity: O(n * p) for centered data matrix

K-Means Clustering:
- Iteratively refines cluster centroids to minimize within-cluster variance
- Objective: minimize sum of squared distances from points to their assigned centroid
- Convergence: guaranteed to reach local minimum (not necessarily global)
- Time complexity: O(k * n * i * d) where k=clusters, n=samples, i=iterations, d=dimensions
- Space complexity: O(n * d + k * d) for data and centroids
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.preprocessing import StandardScaler
from typing import Optional, Tuple, List, Dict, Union, Literal

import warnings
warnings.filterwarnings('ignore')


class PCAAnalyzer:
    """Perform Principal Component Analysis on gene expression data.

    This class wraps scikit-learn's PCA with additional visualization
    and analysis methods tailored for transcriptomics data.

    Attributes:
        scaler: StandardScaler for data normalization
        pca_fitted: Fitted PCA model
        explained_variance_ratio: Array of explained variance ratios
        cumulative_variance: Cumulative explained variance
        n_components: Number of principal components retained
    """

    def __init__(self, n_components: Optional[float | int] = None,
                 scale: bool = True,
                 random_state: int = 42) -> None:
        """Initialize PCA analyzer.

        Args:
            n_components: Number of components to keep. If float (0-1), keep enough
                components to explain this fraction of variance. If int, keep exactly
                this many components. If None, keep min(n_samples, n_features).
            scale: Whether to standardize features (zero mean, unit variance)
            random_state: Random seed for reproducibility

        Example:
            >>> analyzer = PCAAnalyzer(n_components=0.95)  # Keep 95% variance
            >>> components = analyzer.fit_transform(expression_data)
        """
        self.n_components = n_components
        self.scale = scale
        self.random_state = random_state
        self.scaler = StandardScaler() if scale else None
        self.pca_fitted: Optional[PCA] = None
        self.explained_variance_ratio: Optional[np.ndarray] = None
        self.cumulative_variance: Optional[np.ndarray] = None
        self.feature_names: Optional[List[str]] = None

    def fit(self, X: Union[pd.DataFrame, np.ndarray]) -> "PCAAnalyzer":
        """Fit PCA model to data without transforming.

        The fitting process:
        1. (Optional) Center and scale each feature to zero mean, unit variance
        2. Compute covariance matrix: C = (X_centered)^T @ X_centered / (n-1)
        3. Perform eigendecomposition: C = V @ Λ @ V^T
        4. Principal components are eigenvectors V sorted by eigenvalues Λ

        Args:
            X: Input data matrix of shape (n_samples, n_features)

        Returns:
            Self for method chaining
        """
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X_array = X.values
        else:
            X_array = X

        # Scale data if requested
        if self.scale:
            X_scaled = self.scaler.fit_transform(X_array)
        else:
            X_scaled = X_array - X_array.mean(axis=0)

        # Initialize and fit PCA
        self.pca_fitted = PCA(
            n_components=self.n_components,
            random_state=self.random_state
        )
        self.pca_fitted.fit(X_scaled)

        # Store variance information
        self.explained_variance_ratio = self.pca_fitted.explained_variance_ratio_
        self.cumulative_variance = np.cumsum(self.explained_variance_ratio)

        return self

    def fit_transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Fit PCA model and return transformed data.

        Args:
            X: Input data matrix of shape (n_samples, n_features)

        Returns:
            DataFrame with principal components as columns
        """
        self.fit(X)
        return self.transform(X)

    def transform(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Transform data using fitted PCA model.

        Projects data onto principal components: X_transformed = X @ V
        where V contains the eigenvectors as columns.

        Args:
            X: Input data matrix of shape (n_samples, n_features)

        Returns:
            DataFrame with principal components as columns

        Raises:
            ValueError: If PCA model has not been fitted
        """
        if self.pca_fitted is None:
            raise ValueError("PCA model must be fitted before transform")

        if isinstance(X, pd.DataFrame):
            X_array = X.values
            index = X.index
        else:
            X_array = X
            index = pd.RangeIndex(len(X))

        # Scale data if needed
        if self.scale:
            X_scaled = self.scaler.transform(X_array)
        else:
            X_scaled = X_array - X_array.mean(axis=0)

        # Transform
        X_transformed = self.pca_fitted.transform(X_scaled)

        # Create DataFrame with meaningful column names
        columns = [f'PC{i+1}' for i in range(X_transformed.shape[1])]
        return pd.DataFrame(X_transformed, index=index, columns=columns)

    def get_component_loadings(self, n_features: int = 10) -> pd.DataFrame:
        """Get feature loadings for each principal component.

        Loadings represent the correlation between original features
        and principal components. High absolute values indicate
        features that contribute most to each component.

        Args:
            n_features: Number of top features to return per component

        Returns:
            DataFrame with feature names and their loadings
        """
        if self.pca_fitted is None:
            raise ValueError("PCA model must be fitted first")

        if self.feature_names is None:
            feature_names = [f'Gene_{i}' for i in range(self.pca_fitted.components_.shape[1])]
        else:
            feature_names = self.feature_names

        loadings = []
        for i, component in enumerate(self.pca_fitted.components_):
            for j, loading in enumerate(component):
                loadings.append({
                    'PC': f'PC{i+1}',
                    'Feature': feature_names[j],
                    'Loading': loading
                })

        return pd.DataFrame(loadings)

    def get_variance_summary(self) -> pd.DataFrame:
        """Get summary of explained variance for each component.

        Returns:
            DataFrame with component-wise variance information
        """
        if self.explained_variance_ratio is None:
            raise ValueError("PCA model must be fitted first")

        return pd.DataFrame({
            'Component': [f'PC{i+1}' for i in range(len(self.explained_variance_ratio))],
            'Explained_Variance_Ratio': self.explained_variance_ratio,
            'Cumulative_Variance': self.cumulative_variance
        })


class KMeansClusterer:
    """Perform K-means clustering analysis.

    This class provides methods for determining optimal K and
    performing clustering with comprehensive analysis.

    Attributes:
        optimal_k: Optimal number of clusters determined by elbow/silhouette
        kmeans_fitted: Fitted KMeans model
        labels: Cluster labels for training data
        inertia: Within-cluster sum of squares (WCSS)
    """

    def __init__(self,
                 k_range: Tuple[int, int] = (2, 10),
                 random_state: int = 42,
                 n_init: int = 10,
                 max_iter: int = 300) -> None:
        """Initialize K-means clusterer.

        Args:
            k_range: Range of cluster numbers to evaluate (min, max)
            random_state: Random seed for reproducibility
            n_init: Number of k-means++ initializations (best result kept)
            max_iter: Maximum iterations per initialization

        Example:
            >>> clusterer = KMeansClusterer(k_range=(2, 8))
            >>> optimal_k = clusterer.find_optimal_k(data)
            >>> labels = clusterer.fit_predict(data, n_clusters=optimal_k)
        """
        self.k_range = k_range
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter
        self.optimal_k: Optional[int] = None
        self.kmeans_fitted: Optional[KMeans] = None
        self.labels: Optional[np.ndarray] = None
        self.inertia: Optional[float] = None
        self.silhouette_scores: Dict[int, float] = {}
        self.inertia_scores: Dict[int, float] = {}

    def find_optimal_k(self,
                       X: Union[pd.DataFrame, np.ndarray],
                       method: Literal["elbow", "silhouette", "both"] = "both") -> int:
        """Find optimal number of clusters using elbow method and/or silhouette analysis.

        Algorithm intuition:
        - Elbow method: Plot WCSS vs K. Look for "elbow" where improvement diminishes.
          Based on the trade-off between compression (few K) and accuracy (low WCSS).
        - Silhouette score: Measures how similar an object is to its own cluster
          compared to other clusters. Range [-1, 1]. Higher = better clustering.

        Args:
            X: Input data of shape (n_samples, n_features)
            method: Which method(s) to use for determining optimal K

        Returns:
            Optimal number of clusters k
        """
        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X

        k_min, k_max = self.k_range

        # Compute metrics for each k
        for k in range(k_min, k_max + 1):
            kmeans = KMeans(
                n_clusters=k,
                n_init=self.n_init,
                max_iter=self.max_iter,
                random_state=self.random_state
            )
            kmeans.fit(X_array)
            self.inertia_scores[k] = kmeans.inertia_

            # Silhouette score requires at least 2 clusters
            if k > 1 and k < X_array.shape[0]:
                self.silhouette_scores[k] = silhouette_score(X_array, kmeans.labels_)

        # Determine optimal K
        if method == "silhouette" or method == "both":
            if self.silhouette_scores:
                self.optimal_k = max(self.silhouette_scores, key=self.silhouette_scores.get)
            else:
                # Fallback to elbow if silhouette not available
                self.optimal_k = self._find_elbow_k()
        elif method == "elbow":
            self.optimal_k = self._find_elbow_k()
        else:
            raise ValueError(f"Unknown method: {method}")

        return self.optimal_k

    def _find_elbow_k(self) -> int:
        """Find elbow point in inertia curve using angle-based method.

        The elbow is the point where the rate of decrease sharply changes.
        This implementation finds the point of maximum curvature.

        Returns:
            Optimal k based on elbow method
        """
        if not self.inertia_scores:
            raise ValueError("Must run find_optimal_k first")

        ks = np.array(list(self.inertia_scores.keys()))
        inertias = np.array(list(self.inertia_scores.values()))

        # Normalize to [0, 1]
        ks_norm = (ks - ks.min()) / (ks.max() - ks.min())
        inertias_norm = (inertias - inertias.min()) / (inertias.max() - inertias.min())

        # Find point with maximum distance from line connecting endpoints
        # This approximates the point of maximum curvature
        x1, y1 = ks_norm[0], inertias_norm[0]
        x2, y2 = ks_norm[-1], inertias_norm[-1]

        max_distance = 0
        elbow_idx = 0

        for i in range(len(ks_norm)):
            # Distance from point (x, y) to line through (x1, y1) and (x2, y2)
            x, y = ks_norm[i], inertias_norm[i]
            distance = abs((y2 - y1) * x - (x2 - x1) * y + x2 * y1 - y2 * x1)
            distance /= np.sqrt((y2 - y1)**2 + (x2 - x1)**2)

            if distance > max_distance:
                max_distance = distance
                elbow_idx = i

        return ks[elbow_idx]

    def fit(self, X: Union[pd.DataFrame, np.ndarray], n_clusters: Optional[int] = None) -> "KMeansClusterer":
        """Fit K-means model to data.

        K-means algorithm steps:
        1. Initialize k centroids (using k-means++ for better initialization)
        2. Assignment step: Assign each sample to nearest centroid
        3. Update step: Recalculate centroids as mean of assigned points
        4. Repeat steps 2-3 until convergence (centroids don't change or max iterations)

        Convergence: Algorithm is guaranteed to converge to local minimum.
        The objective function (WCSS) monotonically decreases.

        Args:
            X: Input data of shape (n_samples, n_features)
            n_clusters: Number of clusters. If None, uses optimal_k from find_optimal_k()

        Returns:
            Self for method chaining
        """
        if n_clusters is None:
            if self.optimal_k is None:
                raise ValueError("Must call find_optimal_k() or specify n_clusters")
            n_clusters = self.optimal_k

        if isinstance(X, pd.DataFrame):
            X_array = X.values
            index = X.index
        else:
            X_array = X
            index = pd.RangeIndex(len(X))

        self.kmeans_fitted = KMeans(
            n_clusters=n_clusters,
            n_init=self.n_init,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        self.kmeans_fitted.fit(X_array)
        self.labels = self.kmeans_fitted.labels_
        self.inertia = self.kmeans_fitted.inertia_

        return self

    def fit_predict(self, X: Union[pd.DataFrame, np.ndarray],
                    n_clusters: Optional[int] = None) -> np.ndarray:
        """Fit model and return cluster labels.

        Args:
            X: Input data of shape (n_samples, n_features)
            n_clusters: Number of clusters

        Returns:
            Array of cluster labels
        """
        self.fit(X, n_clusters)
        return self.labels

    def predict(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Predict cluster labels for new data.

        Assigns each sample to the nearest centroid using Euclidean distance.

        Args:
            X: Input data of shape (n_samples, n_features)

        Returns:
            Array of cluster labels

        Raises:
            ValueError: If model has not been fitted
        """
        if self.kmeans_fitted is None:
            raise ValueError("Model must be fitted before prediction")

        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X

        return self.kmeans_fitted.predict(X_array)

    def get_silhouette_samples(self, X: Union[pd.DataFrame, np.ndarray]) -> np.ndarray:
        """Get silhouette score for each sample.

        Silhouette score for a single sample:
        s(i) = (b(i) - a(i)) / max(a(i), b(i))

        Where:
        - a(i) = mean distance to points in same cluster (cohesion)
        - b(i) = min mean distance to points in other clusters (separation)

        Range: [-1, 1]
        - Near 1: Well-clustered
        - Near 0: On cluster boundary
        - Negative: Possibly misclustered

        Args:
            X: Input data

        Returns:
            Array of silhouette scores for each sample
        """
        if self.labels is None:
            raise ValueError("Model must be fitted first")

        if isinstance(X, pd.DataFrame):
            X_array = X.values
        else:
            X_array = X

        return silhouette_samples(X_array, self.labels)

    def get_cluster_summary(self, X: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """Get summary statistics for each cluster.

        Args:
            X: Input data

        Returns:
            DataFrame with cluster size and mean silhouette score
        """
        if self.labels is None:
            raise ValueError("Model must be fitted first")

        silhouette_samples = self.get_silhouette_samples(X)

        unique_labels = np.unique(self.labels)
        summary = []

        for label in unique_labels:
            mask = self.labels == label
            cluster_silhouettes = silhouette_samples[mask]

            summary.append({
                'Cluster': label,
                'Size': mask.sum(),
                'Mean_Silhouette': cluster_silhouettes.mean(),
                'Std_Silhouette': cluster_silhouettes.std()
            })

        return pd.DataFrame(summary)


def compute_optimal_components_for_variance(X: Union[pd.DataFrame, np.ndarray],
                                           target_variance: float = 0.95,
                                           max_components: Optional[int] = None) -> int:
    """Determine minimum number of PCs needed to explain target variance.

    Useful for determining how many components to retain before running
    computationally expensive clustering algorithms.

    Args:
        X: Input data matrix
        target_variance: Desired cumulative explained variance (0-1)
        max_components: Maximum components to consider

    Returns:
        Number of components needed
    """
    pca = PCA().fit(X)
    cumulative = np.cumsum(pca.explained_variance_ratio_)

    if max_components is None:
        max_components = len(cumulative)

    n_components = np.argmax(cumulative >= target_variance) + 1
    return min(n_components, max_components)


def validate_clustering_stability(X: Union[pd.DataFrame, np.ndarray],
                                  n_clusters: int,
                                  n_runs: int = 10,
                                  metric: str = "adjusted_rand") -> float:
    """Assess clustering stability across multiple random initializations.

    K-means can converge to different local minima depending on initialization.
    This function runs K-means multiple times and measures consistency of
    cluster assignments using pairwise metrics.

    Args:
        X: Input data
        n_clusters: Number of clusters
        n_runs: Number of times to run clustering
        metric: Stability metric ('adjusted_rand', 'adjusted_mutual_info')

    Returns:
        Mean pairwise similarity score (higher = more stable)
    """
    from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score

    if metric == "adjusted_rand":
        score_fn = adjusted_rand_score
    elif metric == "adjusted_mutual_info":
        score_fn = adjusted_mutual_info_score
    else:
        raise ValueError(f"Unknown metric: {metric}")

    if isinstance(X, pd.DataFrame):
        X_array = X.values
    else:
        X_array = X

    labels_list = []
    for i in range(n_runs):
        kmeans = KMeans(n_clusters=n_clusters, random_state=i)
        labels = kmeans.fit_predict(X_array)
        labels_list.append(labels)

    # Compute pairwise similarities
    scores = []
    for i in range(len(labels_list)):
        for j in range(i + 1, len(labels_list)):
            scores.append(score_fn(labels_list[i], labels_list[j]))

    return np.mean(scores)
