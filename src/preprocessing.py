"""
Data Preprocessing Module for Transcriptomics Analysis

This module provides functions for cleaning, normalizing, and preparing
gene expression data for downstream analysis. All functions are designed
with computational efficiency in mind, leveraging NumPy's vectorized operations
and pandas' optimized data structures.

Mathematical Rationale:
---------------------
RNA-seq data requires specific preprocessing steps:
1. Log2 transformation stabilizes variance (heteroscedasticity correction)
2. Missing value imputation preserves sample size for statistical power
3. Z-score standardization enables comparison across genes with different
   expression ranges

Complexity Analysis:
-------------------
All functions are designed to operate in O(n) or O(n*m) where n is the number
of samples and m is the number of genes, utilizing vectorized operations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Tuple, Union, Literal
from scipy import stats
import warnings


class TranscriptomicsData:
    """
    A container class for gene expression data with metadata.

    This class encapsulates both the expression matrix and associated metadata,
    providing a unified interface for preprocessing operations. It uses dense
    matrix representation internally (pandas DataFrame) which is memory-efficient
    for typical transcriptomics datasets (up to ~60k genes x ~2000 samples).

    Memory Complexity:
    -----------------
    For a dense matrix of n samples × m genes with float64 precision:
    - Storage: O(n * m * 8 bytes)
    - Example: 2000 samples × 20000 genes = ~320 MB

    For sparse data (e.g., single-cell RNA-seq), consider scipy.sparse matrices.

    Attributes:
        expression: pd.DataFrame of shape (n_samples, n_genes)
        metadata: pd.DataFrame of shape (n_samples, n_metadata_cols)
        gene_names: Index of gene identifiers
        sample_ids: Index of sample identifiers
    """

    def __init__(
        self,
        expression: pd.DataFrame,
        metadata: Optional[pd.DataFrame] = None
    ) -> None:
        """
        Initialize TranscriptomicsData container.

        Parameters
        ----------
        expression : pd.DataFrame
            Gene expression matrix with samples as rows, genes as columns.
            Values should be raw counts or normalized expression values.
        metadata : pd.DataFrame, optional
            Sample metadata (clinical data, batch information, etc.)
            Must have the same index as expression DataFrame.
        """
        self.expression = expression.copy()
        self.metadata = metadata if metadata is not None else pd.DataFrame(
            index=expression.index
        )

        if not self.expression.index.equals(self.metadata.index):
            raise ValueError(
                "Expression and metadata must have matching sample indices."
            )

        self.gene_names = self.expression.columns
        self.sample_ids = self.expression.index
        self._preprocessing_history: list[str] = []

    def __repr__(self) -> str:
        n_samples, n_genes = self.expression.shape
        return (
            f"TranscriptomicsData(n_samples={n_samples}, "
            f"n_genes={n_genes}, metadata_cols={len(self.metadata.columns)})"
        )

    def add_preprocessing_step(self, step: str) -> None:
        """Track preprocessing operations for reproducibility."""
        self._preprocessing_history.append(step)

    def get_preprocessing_history(self) -> list[str]:
        """Return list of applied preprocessing operations."""
        return self._preprocessing_history.copy()


def check_missing_values(
    data: pd.DataFrame,
    threshold: float = 0.5
) -> Tuple[pd.Series, pd.Series]:
    """
    Analyze missing value patterns in expression data.

    Missing values in transcriptomics data can arise from:
    - Technical dropouts (common in single-cell RNA-seq)
    - Low expression genes below detection threshold
    - Failed assays or sample quality issues

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix (samples × genes)
    threshold : float, default=0.5
        Proportion threshold for flagging genes/samples with excessive missingness

    Returns
    -------
    missing_by_gene : pd.Series
        Proportion of missing values per gene
    missing_by_sample : pd.Series
        Proportion of missing values per sample

    Time Complexity: O(n * m) for single pass through matrix
    Space Complexity: O(m + n) for result vectors
    """
    # Vectorized computation - much faster than iterative approaches
    missing_by_gene = data.isna().mean(axis=0)
    missing_by_sample = data.isna().mean(axis=1)

    n_genes_flagged = (missing_by_gene > threshold).sum()
    n_samples_flagged = (missing_by_sample > threshold).sum()

    if n_genes_flagged > 0:
        warnings.warn(
            f"{n_genes_flagged} genes exceed missingness threshold ({threshold}). "
            "Consider filtering these genes."
        )
    if n_samples_flagged > 0:
        warnings.warn(
            f"{n_samples_flagged} samples exceed missingness threshold ({threshold}). "
            "Consider filtering these samples."
        )

    return missing_by_gene, missing_by_sample


def filter_by_missingness(
    data: pd.DataFrame,
    gene_threshold: float = 0.5,
    sample_threshold: float = 0.5,
    verbose: bool = True
) -> pd.DataFrame:
    """
    Filter genes and samples based on missing value thresholds.

    This is a critical quality control step. Genes with excessive missing
    values provide little statistical information and can bias downstream
    analysis. Similarly, samples with poor quality should be removed.

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix
    gene_threshold : float, default=0.5
        Maximum proportion of missing values allowed per gene
    sample_threshold : float, default=0.5
        Maximum proportion of missing values allowed per sample
    verbose : bool, default=True
        Print filtering statistics

    Returns
    -------
    pd.DataFrame
        Filtered expression matrix

    Time Complexity: O(n * m) for missing value calculation
    Space Complexity: O(n * m) for the filtered result (creates copy)
    """
    missing_by_gene, missing_by_sample = check_missing_values(data)

    # Create boolean masks for filtering
    genes_to_keep = missing_by_gene <= gene_threshold
    samples_to_keep = missing_by_sample <= sample_threshold

    # Apply filters
    filtered_data = data.loc[samples_to_keep, genes_to_keep].copy()

    if verbose:
        n_genes_removed = data.shape[1] - filtered_data.shape[1]
        n_samples_removed = data.shape[0] - filtered_data.shape[0]
        print(f"Removed {n_genes_removed} genes ({gene_threshold*100}% missingness threshold)")
        print(f"Removed {n_samples_removed} samples ({sample_threshold*100}% missingness threshold)")
        print(f"Remaining: {filtered_data.shape[0]} samples × {filtered_data.shape[1]} genes")

    return filtered_data


def log2_transform(
    data: pd.DataFrame,
    pseudocount: float = 1.0,
    clip_negative: bool = True
) -> pd.DataFrame:
    """
    Apply log2 transformation to gene expression data.

    Mathematical Rationale:
    ---------------------
    Raw RNA-seq count data exhibits mean-variance dependency: higher expressed
    genes have higher variance. Log transformation stabilizes variance,
    making data more suitable for:
    - Euclidean distance-based methods (PCA, clustering)
    - Linear modeling assumptions (homoscedasticity)

    Formula: log2(x + pseudocount)

    The pseudocount prevents log(0) = -infinity. For RNA-seq counts, pseudocount=1
    is commonly used. For already normalized data (e.g., FPKM, TPM), smaller
    pseudocounts may be appropriate.

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix (assumes non-negative values)
    pseudocount : float, default=1.0
        Small value added before log transformation to handle zeros
    clip_negative : bool, default=True
        Whether to clip negative values to zero before transformation

    Returns
    -------
    pd.DataFrame
        Log2-transformed expression matrix

    Time Complexity: O(n * m) - single pass vectorized operation
    Space Complexity: O(n * m) - creates new DataFrame

    Notes
    -----
    - This is an in-place operation on a copy of the data
    - For count data, consider variance-stabilizing transformation (VST) or
      regularized log (rlog) from DESeq2 for alternative approaches
    """
    result = data.copy()

    if clip_negative:
        # Clip negative values to 0 (can occur with normalized data)
        result = result.clip(lower=0)

    # Vectorized log2 transformation - much faster than apply/lambda
    result = np.log2(result + pseudocount)

    return result


def impute_missing_values(
    data: pd.DataFrame,
    method: Literal["median", "mean", "knn"] = "median",
    k: int = 5
) -> pd.DataFrame:
    """
    Impute missing values in expression matrix.

    Imputation Rationale:
    -------------------
    Missing values in bulk RNA-seq are typically low (if properly processed),
    but single-cell data can have >50% sparsity. Imputation enables:
    - Complete data for algorithms that don't handle NaN (e.g., PCA)
    - Preservation of sample size for statistical power

    Method Selection:
    ---------------
    - median: Robust to outliers, preserves gene-wise distributions
    - mean: Faster but sensitive to outlier expression values
    - knn: More sophisticated, uses local gene expression patterns
      (requires sklearn.impute.KNNImputer)

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix with potential missing values
    method : {'median', 'mean', 'knn'}, default='median'
        Imputation strategy
    k : int, default=5
        Number of neighbors for KNN imputation (only used if method='knn')

    Returns
    -------
    pd.DataFrame
        Expression matrix with imputed values

    Time Complexity:
    ---------------
    - median/mean: O(n * m) - single pass for statistic calculation
    - knn: O(n^2 * m) - requires pairwise distance calculations

    Space Complexity: O(n * m) - stores imputed matrix

    Notes
    -----
    - Imputation should be performed AFTER filtering low-quality genes/samples
    - For single-cell data, consider specialized methods (MAGIC, SAVER, scImpute)
    """
    result = data.copy()

    if method == "median":
        # Gene-wise median imputation
        # Vectorized operation using pandas fillna with computed medians
        gene_medians = result.median(axis=0, skipna=True)
        result = result.fillna(gene_medians)

    elif method == "mean":
        # Gene-wise mean imputation
        gene_means = result.mean(axis=0, skipna=True)
        result = result.fillna(gene_means)

    elif method == "knn":
        from sklearn.impute import KNNImputer
        imputer = KNNImputer(n_neighbors=k)
        # KNN imputer returns numpy array, need to reconstruct DataFrame
        imputed_values = imputer.fit_transform(result)
        result = pd.DataFrame(
            imputed_values,
            index=result.index,
            columns=result.columns
        )
    else:
        raise ValueError(f"Unknown imputation method: {method}")

    return result


def standardize_genes(
    data: pd.DataFrame,
    method: Literal["zscore", "minmax", "robust"] = "zscore"
) -> pd.DataFrame:
    """
    Standardize gene expression values across samples.

    Standardization Rationale:
    ------------------------
    Genes have vastly different expression ranges and variances. Standardization
    puts all genes on comparable scales, which is essential for:
    - PCA: high-variance genes don't dominate
    - Clustering: distance-based metrics work appropriately
    - Machine learning: feature scaling for gradient-based methods

    Methods:
    --------
    - zscore: (x - μ) / σ - Standard normal distribution, assumes Gaussian
    - minmax: (x - min) / (max - min) - Fixed range [0, 1], sensitive to outliers
    - robust: (x - median) / IQR - Resistant to outliers, better for non-Gaussian

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix (typically log-transformed)
    method : {'zscore', 'minmax', 'robust'}, default='zscore'
        Standardization method

    Returns
    -------
    pd.DataFrame
        Standardized expression matrix

    Time Complexity: O(n * m) - single pass for statistic calculation
    Space Complexity: O(n * m) - creates new DataFrame

    Notes
    -----
    - Standardization is performed per gene (column-wise)
    - For RNA-seq, zscore is typically applied to log-transformed data
    - Store scaling parameters if you need to reverse-transform later
    """
    result = data.copy()

    if method == "zscore":
        # Vectorized z-score computation
        # axis=0 means compute per column (per gene)
        result = (result - result.mean(axis=0)) / result.std(axis=0)

        # Handle genes with zero variance (all samples have same expression)
        # Replace NaN/Inf with 0 (centered at mean with no variation)
        result = result.fillna(0)
        result = result.replace([np.inf, -np.inf], 0)

    elif method == "minmax":
        # Min-max scaling to [0, 1] range
        gene_mins = result.min(axis=0)
        gene_maxs = result.max(axis=0)
        gene_ranges = gene_maxs - gene_mins

        # Handle zero-range genes (avoid division by zero)
        gene_ranges[gene_ranges == 0] = 1
        result = (result - gene_mins) / gene_ranges

    elif method == "robust":
        # Robust scaling using median and IQR
        gene_medians = result.median(axis=0)
        q75 = result.quantile(0.75, axis=0)
        q25 = result.quantile(0.25, axis=0)
        iqrs = q75 - q25

        # Handle zero IQR
        iqrs[iqrs == 0] = 1
        result = (result - gene_medians) / iqrs
        result = result.fillna(0)

    else:
        raise ValueError(f"Unknown standardization method: {method}")

    return result


def detect_outliers(
    data: pd.DataFrame,
    method: Literal["zscore", "iqr", "isolation"] = "iqr",
    threshold: float = 3.0
) -> pd.Series:
    """
    Detect outlier samples based on expression profiles.

    Outlier Detection Rationale:
    --------------------------
    Outlier samples can arise from:
    - Sample contamination or poor quality
    - Technical artifacts (batch effects, handling errors)
    - True biological extremes (rare subtypes)

    Identifying outliers before analysis prevents them from distorting:
    - Clustering results
    - Differential expression analysis
    - Survival analysis estimates

    Methods:
    --------
    - zscore: Flag samples with extreme PC scores using standard deviation cutoff
    - iqr: Interquartile range method (non-parametric)
    - isolation: Isolation Forest algorithm (sklearn.ensemble.IsolationForest)

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix (typically standardized)
    method : {'zscore', 'iqr', 'isolation'}, default='iqr'
        Outlier detection method
    threshold : float, default=3.0
        - For zscore: number of standard deviations
        - For iqr: multiplier for IQR (default 1.5 for mild outliers)
        - For isolation: contamination proportion

    Returns
    -------
    pd.Series
        Boolean Series indicating outliers (True = outlier)

    Time Complexity:
    ---------------
    - zscore/iqr: O(n * m) - operates on first few PCs
    - isolation: O(n * m * t) where t is number of trees

    Notes
    -----
    - Outlier detection is performed on PCA-reduced space for efficiency
    - Always visualize outliers before removing to ensure they're not biological
    """
    # First reduce to principal components for efficiency
    from sklearn.decomposition import PCA
    pca = PCA(n_components=min(10, data.shape[0], data.shape[1]))
    pc_scores = pca.fit_transform(data)

    outliers = pd.Series(False, index=data.index)

    if method == "zscore":
        # Z-score method on first PC
        z_scores = np.abs(stats.zscore(pc_scores[:, 0]))
        outliers = z_scores > threshold

    elif method == "iqr":
        # IQR method on first PC
        pc1 = pc_scores[:, 0]
        q75 = np.percentile(pc1, 75)
        q25 = np.percentile(pc1, 25)
        iqr = q75 - q25
        lower_bound = q25 - threshold * iqr
        upper_bound = q75 + threshold * iqr
        outliers = (pc1 < lower_bound) | (pc1 > upper_bound)

    elif method == "isolation":
        from sklearn.ensemble import IsolationForest
        iso_forest = IsolationForest(
            contamination=threshold,
            random_state=42
        )
        outlier_labels = iso_forest.fit_predict(pc_scores)
        outliers = pd.Series(outlier_labels == -1, index=data.index)

    else:
        raise ValueError(f"Unknown outlier detection method: {method}")

    n_outliers = outliers.sum()
    if n_outliers > 0:
        warnings.warn(
            f"Detected {n_outliers} outlier samples using {method} method. "
            "Review before removal."
        )

    return outliers


def summarize_dataset(
    data: pd.DataFrame,
    metadata: Optional[pd.DataFrame] = None
) -> dict:
    """
    Generate comprehensive summary statistics for expression dataset.

    This function produces key metrics for dataset characterization:
    - Dimensions and sparsity
    - Expression value distributions
    - Missing value patterns
    - Memory footprint

    Parameters
    ----------
    data : pd.DataFrame
        Expression matrix
    metadata : pd.DataFrame, optional
        Sample metadata for additional context

    Returns
    -------
    dict
        Dictionary containing summary statistics

    Time Complexity: O(n * m) - requires full scan of data
    Space Complexity: O(1) - returns summary dictionary
    """
    n_samples, n_genes = data.shape

    # Memory usage calculation
    memory_mb = data.memory_usage(deep=True).sum() / (1024 ** 2)

    # Missing value statistics
    n_missing = data.isna().sum().sum()
    total_values = n_samples * n_genes
    prop_missing = n_missing / total_values if total_values > 0 else 0

    # Expression distribution (non-missing values only)
    valid_values = data.values[~np.isnan(data.values)]

    summary = {
        "dimensions": {
            "n_samples": n_samples,
            "n_genes": n_genes,
            "total_values": total_values
        },
        "memory": {
            "megabytes": round(memory_mb, 2),
            "bytes_per_value": 8  # float64
        },
        "missing_values": {
            "count": int(n_missing),
            "proportion": round(prop_missing, 4)
        },
        "expression_distribution": {
            "min": float(np.nanmin(data.values)) if len(valid_values) > 0 else np.nan,
            "max": float(np.nanmax(data.values)) if len(valid_values) > 0 else np.nan,
            "mean": float(np.nanmean(data.values)) if len(valid_values) > 0 else np.nan,
            "median": float(np.nanmedian(data.values)) if len(valid_values) > 0 else np.nan,
            "std": float(np.nanstd(data.values)) if len(valid_values) > 0 else np.nan
        },
        "sparsity": {
            "zero_values": int((data == 0).sum().sum()),
            "proportion_zero": round(((data == 0).sum().sum() / total_values), 4)
        }
    }

    if metadata is not None:
        summary["metadata"] = {
            "n_columns": len(metadata.columns),
            "column_names": list(metadata.columns)
        }

    return summary


def preprocess_pipeline(
    data: pd.DataFrame,
    metadata: Optional[pd.DataFrame] = None,
    filter_missing: bool = True,
    impute_method: Literal["median", "mean", "knn"] = "median",
    log_transform: bool = True,
    pseudocount: float = 1.0,
    standardize: bool = True,
    standardize_method: Literal["zscore", "minmax", "robust"] = "zscore",
    remove_outliers: bool = False,
    outlier_method: Literal["zscore", "iqr", "isolation"] = "iqr",
    verbose: bool = True
) -> TranscriptomicsData:
    """
    Complete preprocessing pipeline for transcriptomics data.

    This function orchestrates all preprocessing steps in the recommended order:
    1. Missing value filtering
    2. Log2 transformation (if not already transformed)
    3. Missing value imputation (for remaining NaN values)
    4. Standardization
    5. Optional outlier detection

    Pipeline Rationale:
    ------------------
    Order matters! The sequence above ensures:
    - Filtering happens before expensive imputation
    - Transformation stabilizes variance before standardization
    - Outliers are detected on properly scaled data

    Parameters
    ----------
    data : pd.DataFrame
        Raw or minimally processed expression matrix
    metadata : pd.DataFrame, optional
        Sample metadata
    filter_missing : bool, default=True
        Whether to filter genes/samples by missingness
    impute_method : {'median', 'mean', 'knn'}, default='median'
        Imputation strategy
    log_transform : bool, default=True
        Whether to apply log2 transformation
    pseudocount : float, default=1.0
        Pseudocount for log transformation
    standardize : bool, default=True
        Whether to standardize gene expression
    standardize_method : {'zscore', 'minmax', 'robust'}, default='zscore'
        Standardization method
    remove_outliers : bool, default=False
        Whether to detect and flag outliers
    outlier_method : {'zscore', 'iqr', 'isolation'}, default='iqr'
        Outlier detection method
    verbose : bool, default=True
        Print progress information

    Returns
    -------
    TranscriptomicsData
        Container with preprocessed expression and metadata

    Example
    -------
    >>> raw_data = pd.read_csv("expression_matrix.csv", index_col=0)
    >>> metadata = pd.read_csv("clinical_data.csv", index_col=0)
    >>> processed = preprocess_pipeline(raw_data, metadata, verbose=True)
    """
    result = TranscriptomicsData(data, metadata)

    if verbose:
        print("=" * 60)
        print("TRANSCRIPTOMICS DATA PREPROCESSING PIPELINE")
        print("=" * 60)
        print(f"\nInitial shape: {result.expression.shape}")

    # Step 1: Filter by missingness
    if filter_missing:
        if verbose:
            print("\n[Step 1/5] Filtering by missingness...")
        result.expression = filter_by_missingness(result.expression)
        result.add_preprocessing_step("missingness_filtering")

    # Step 2: Log2 transformation
    if log_transform:
        if verbose:
            print("\n[Step 2/5] Applying log2 transformation...")
        result.expression = log2_transform(result.expression, pseudocount=pseudocount)
        result.add_preprocessing_step(f"log2_transform(pseudocount={pseudocount})")

    # Step 3: Impute remaining missing values
    if result.expression.isna().any().any():
        if verbose:
            print(f"\n[Step 3/5] Imputing missing values (method: {impute_method})...")
        result.expression = impute_missing_values(result.expression, method=impute_method)
        result.add_preprocessing_step(f"imputation(method={impute_method})")

    # Step 4: Standardize
    if standardize:
        if verbose:
            print(f"\n[Step 4/5] Standardizing genes (method: {standardize_method})...")
        result.expression = standardize_genes(result.expression, method=standardize_method)
        result.add_preprocessing_step(f"standardization(method={standardize_method})")

    # Step 5: Outlier detection
    if remove_outliers:
        if verbose:
            print(f"\n[Step 5/5] Detecting outliers (method: {outlier_method})...")
        outliers = detect_outliers(result.expression, method=outlier_method)
        result.metadata["is_outlier"] = outliers
        result.add_preprocessing_step(f"outlier_detection(method={outlier_method})")

        if verbose:
            n_outliers = outliers.sum()
            print(f"Flagged {n_outliers} samples as outliers.")
            print("Outliers are NOT removed automatically. Review before removal.")

    if verbose:
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE")
        print("=" * 60)
        print(f"Final shape: {result.expression.shape}")
        print(f"\nPreprocessing steps applied:")
        for i, step in enumerate(result.get_preprocessing_history(), 1):
            print(f"  {i}. {step}")

    return result
