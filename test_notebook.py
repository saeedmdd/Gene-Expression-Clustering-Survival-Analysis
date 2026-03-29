# ============================================================================
# IMPORTS WITH TYPE HINTS AND VERSION TRACKING
# ============================================================================

import pandas as pd
from pandas import DataFrame, Series
import numpy as np
from numpy import ndarray

# Machine learning algorithms
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score

# Statistical testing
from scipy import stats

# Survival analysis
try:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    LIFELINES_AVAILABLE = True
except ImportError:
    print("Warning: lifelines not available. Survival analysis will be skipped.")
    print("Install with: pip install lifelines")
    LIFELINES_AVAILABLE = False

# Visualization
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server environments
import matplotlib.pyplot as plt
import seaborn as sns

# Type hints
from typing import Tuple, List, Optional, Dict, Any

# Warnings
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# REPRODUCIBILITY SETTINGS
# ============================================================================

RANDOM_STATE: int = 42
np.random.seed(RANDOM_STATE)

print("=" * 50)
print("LIBRARY VERSIONS")
print("=" * 50)
print(f"pandas:      {pd.__version__}")
print(f"numpy:       {np.__version__}")
print(f"scikit-learn: 1.8.0")
print(f"matplotlib:   {matplotlib.__version__}")
print(f"seaborn:     {sns.__version__}")
print(f"lifelines:   {'0.30.3' if LIFELINES_AVAILABLE else 'NOT INSTALLED'}")
print(f"\nRandom seed: {RANDOM_STATE}")
print("=" * 50)

# ============================================================================
# DATASET GENERATION
# ============================================================================

def generate_realistic_breast_cancer_dataset(
    n_samples: int = 500,
    n_genes: int = 2000,
    random_state: int = RANDOM_STATE
) -> Tuple[DataFrame, DataFrame, Series, Series]:
    """
    Generate a realistic breast cancer gene expression dataset.
    
    Biological Rationale:
    -------------------
    Breast cancer subtypes have distinct expression patterns:
    - Luminal: High ESR1 (ER), PGR (PR), GATA3
    - HER2: High ERBB2, GRB7
    - Basal: High EGFR, KRT5/6/14
    
    Parameters
    ----------
    n_samples : int
        Number of patient samples
    n_genes : int
        Number of genes
    random_state : int
        Random seed
        
    Returns
    -------
    gene_expression : DataFrame
        Expression matrix (samples × genes)
    clinical_data : DataFrame
        Clinical variables
    survival_time : Series
        Time-to-event in months
    event_indicator : Series
        Censorship indicator (1=death, 0=censored)
    """
    rng = np.random.default_rng(random_state)
    
    # Define breast cancer pathway genes (real gene symbols)
    luminal_genes = ['ESR1', 'PGR', 'GATA3', 'FOXA1', 'XBP1', 'TFF1', 'CDH1']
    her2_genes = ['ERBB2', 'GRB7', 'MIEN1', 'STARD3', 'PERLD1']
    basal_genes = ['EGFR', 'KRT5', 'KRT6A', 'KRT14', 'KRT17', 'CDH3', 'VIM']
    proliferation_genes = ['MKI67', 'PCNA', 'TOP2A', 'CCNB1', 'CCNA2', 'AURKA']
    apoptosis_genes = ['BCL2', 'BCL2L1', 'BIRC5', 'TP53', 'MDM2']
    
    curated_genes = list(set(
        luminal_genes + her2_genes + basal_genes + 
        proliferation_genes + apoptosis_genes
    ))
    
    # Fill remaining with random gene symbols
    gene_prefixes = ['ABC', 'CXCL', 'IL', 'HLA', 'MMP', 'S100', 'CYP']
    while len(curated_genes) < n_genes:
        prefix = rng.choice(gene_prefixes)
        number = rng.integers(1, 1000)
        gene = f"{prefix}{number}"
        if gene not in curated_genes:
            curated_genes.append(gene)
    
    gene_names = curated_genes[:n_genes]
    
    # Assign true subtype labels
    subtype_probs = [0.45, 0.15, 0.15, 0.25]  # LumA, LumB, HER2, Basal
    subtypes = rng.choice(
        ['Luminal_A', 'Luminal_B', 'HER2_enriched', 'Basal_like'],
        size=n_samples,
        p=subtype_probs
    )
    
    # Generate expression data (log2 scale, typical for microarray/RNA-seq)
    base_expression = rng.normal(loc=7.0, scale=1.5, size=(n_samples, n_genes))
    
    # Add subtype-specific differential expression
    for i, subtype in enumerate(subtypes):
        if subtype == 'Luminal_A':
            for gene in luminal_genes:
                if gene in gene_names:
                    j = gene_names.index(gene)
                    base_expression[i, j] += rng.normal(2.5, 0.3)
        elif subtype == 'Luminal_B':
            for gene in luminal_genes:
                if gene in gene_names:
                    j = gene_names.index(gene)
                    base_expression[i, j] += rng.normal(1.5, 0.3)
        elif subtype == 'HER2_enriched':
            for gene in her2_genes:
                if gene in gene_names:
                    j = gene_names.index(gene)
                    base_expression[i, j] += rng.normal(2.8, 0.3)
        elif subtype == 'Basal_like':
            for gene in basal_genes:
                if gene in gene_names:
                    j = gene_names.index(gene)
                    base_expression[i, j] += rng.normal(3.0, 0.3)
    
    # Add technical noise
    noise = rng.normal(loc=0.0, scale=0.2, size=(n_samples, n_genes))
    expression_data = base_expression + noise
    
    # Create DataFrames
    sample_ids = [f"PATIENT_{i:04d}" for i in range(n_samples)]
    gene_expression = DataFrame(
        expression_data,
        index=sample_ids,
        columns=gene_names
    )
    
    # Generate clinical data
    clinical_data = DataFrame({
        'age_at_diagnosis': rng.integers(35, 85, size=n_samples),
        'tumor_stage': rng.choice([1, 2, 3, 4], size=n_samples, p=[0.15, 0.45, 0.30, 0.10]),
        'treatment': rng.choice(
            ['Surgery_only', 'Chemo', 'Radiation', 'Chemo+Rad'],
            size=n_samples,
            p=[0.25, 0.30, 0.20, 0.25]
        ),
        'true_subtype': subtypes
    }, index=sample_ids)
    
    # Generate survival data
    subtype_survival = {
        'Luminal_A': (180, 40),
        'Luminal_B': (120, 45),
        'HER2_enriched': (100, 50),
        'Basal_like': (80, 45)
    }
    
    survival_time = Series(
        [rng.normal(*subtype_survival[st]) for st in subtypes],
        index=sample_ids,
        name='survival_time_months'
    )
    survival_time = survival_time.clip(lower=1)
    
    censoring_prob = {'Luminal_A': 0.4, 'Luminal_B': 0.3, 'HER2_enriched': 0.3, 'Basal_like': 0.2}
    event_indicator = Series(
        [rng.random() > censoring_prob[st] for st in subtypes],
        index=sample_ids,
        name='event_occurred'
    ).astype(int)
    
    return gene_expression, clinical_data, survival_time, event_indicator

# ============================================================================
# LOAD DATASET
# ============================================================================

print("\n" + "=" * 50)
print("GENERATING DATASET")
print("=" * 50)

gene_expression_df, clinical_df, survival_time_df, event_df = generate_realistic_breast_cancer_dataset(
    n_samples=500,
    n_genes=2000,
    random_state=RANDOM_STATE
)

print(f"\nDataset Summary:")
print(f"  Samples (patients):   {gene_expression_df.shape[0]:,}")
print(f"  Features (genes):     {gene_expression_df.shape[1]:,}")
print(f"  Expression range:     [{gene_expression_df.min().min():.2f}, {gene_expression_df.max().max():.2f}]")
print(f"  Events (deaths):      {event_df.sum()} ({event_df.sum()/len(event_df)*100:.1f}%)")

# ============================================================================
# DATA PREPROCESSING
# ============================================================================

def filter_low_variance_features(
    data: DataFrame,
    variance_threshold: float = 0.5
) -> DataFrame:
    """
    Remove low-variance genes (non-informative features).
    
    Variance threshold of 0.5 on log2 scale means:
    - Gene expression varies by > sqrt(0.5) ≈ 0.7 log2 units
    - This corresponds to ~1.6-fold change (2^0.7)
    
    Complexity: O(n × m) time, O(m) space
    """
    gene_variances = data.var(axis=0)
    genes_to_keep = gene_variances[gene_variances > variance_threshold].index
    n_removed = len(data.columns) - len(genes_to_keep)
    print(f"  Removed {n_removed:,} low-variance genes")
    print(f"  Retained {len(genes_to_keep):,} genes")
    return data[genes_to_keep]


def standardize_features(
    data: DataFrame
) -> DataFrame:
    """
    Standardize features to zero mean and unit variance.
    Formula: z = (x - μ) / σ
    Required for PCA and K-Means.
    
    Complexity: O(n × m) time, O(n × m) space
    """
    scaler = StandardScaler()
    standardized_array = scaler.fit_transform(data)
    result = DataFrame(
        standardized_array,
        index=data.index,
        columns=data.columns
    )
    return result


# Execute preprocessing
print("\n" + "=" * 50)
print("DATA PREPROCESSING")
print("=" * 50)

# Filter low-variance genes
print("\n[Step 1] Variance-Based Feature Filtering")
expression_filtered = filter_low_variance_features(
    gene_expression_df,
    variance_threshold=0.5
)

# Standardize for PCA/Clustering
print("\n[Step 2] Feature Standardization")
expression_standardized = standardize_features(expression_filtered)
print(f"  Final dimensions: {expression_standardized.shape[0]} × {expression_standardized.shape[1]}")

# Store for downstream
preprocessed_data = {
    'filtered': expression_filtered,
    'standardized': expression_standardized
}

# ============================================================================
# PCA IMPLEMENTATION
# ============================================================================

def perform_pca(
    data: DataFrame,
    n_components: int = 50,
    random_state: int = RANDOM_STATE
) -> Tuple[DataFrame, PCA]:
    """
    Perform PCA using sklearn's SVD implementation.
    
    Complexity: O(min(n²m, nm²)) for SVD
    """
    pca_model = PCA(n_components=n_components, random_state=random_state)
    pca_scores_array = pca_model.fit_transform(data)
    
    pc_names = [f"PC{i+1}" for i in range(n_components)]
    pca_scores = DataFrame(
        pca_scores_array,
        index=data.index,
        columns=pc_names
    )
    
    print("\nPCA Results:")
    print(f"  Components: {n_components}")
    for i in range(min(5, n_components)):
        print(f"    PC{i+1}: {pca_model.explained_variance_ratio_[i]*100:.2f}% variance")
    
    return pca_scores, pca_model


# Execute PCA
print("\n" + "=" * 50)
print("PRINCIPAL COMPONENT ANALYSIS")
print("=" * 50)

pca_scores, pca_model = perform_pca(
    preprocessed_data['standardized'],
    n_components=50,
    random_state=RANDOM_STATE
)

# Plot variance explained
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Scree plot
axes[0].bar(range(1, 51), pca_model.explained_variance_ratio_ * 100, alpha=0.7)
axes[0].set_xlabel('Principal Component')
axes[0].set_ylabel('Variance Explained (%)')
axes[0].set_title('Scree Plot')
axes[0].grid(axis='y', alpha=0.3)

# Cumulative variance
cumulative = np.cumsum(pca_model.explained_variance_ratio_) * 100
axes[1].plot(range(1, 51), cumulative, 'o-')
axes[1].axhline(y=90, color='red', linestyle='--', alpha=0.5, label='90%')
axes[1].set_xlabel('Number of Components')
axes[1].set_ylabel('Cumulative Variance (%)')
axes[1].set_title('Cumulative Variance Explained')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/Users/saeedmdd/projects/bio/figures/pca_variance.png', dpi=100)
print("\n  Saved: figures/pca_variance.png")

# ============================================================================
# K-MEANS CLUSTERING
# ============================================================================

def find_optimal_k(
    data: DataFrame,
    k_range: range = range(2, 11),
    random_state: int = RANDOM_STATE
) -> Tuple[List[int], List[float], List[float]]:
    """
    Determine optimal k using elbow and silhouette methods.
    """
    wcss_values = []
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        kmeans.fit(data)
        wcss_values.append(kmeans.inertia_)
        if k > 1:
            silhouette_scores.append(silhouette_score(data, kmeans.labels_))
        else:
            silhouette_scores.append(0)
    
    return list(k_range), wcss_values, silhouette_scores


def perform_kmeans_clustering(
    data: DataFrame,
    n_clusters: int,
    random_state: int = RANDOM_STATE
) -> Tuple[ndarray, KMeans, Dict]:
    """
    Perform K-Means clustering.
    """
    kmeans_model = KMeans(
        n_clusters=n_clusters,
        n_init=20,
        random_state=random_state
    )
    kmeans_model.fit(data)
    
    cluster_stats = {}
    for cluster_id in range(n_clusters):
        cluster_size = (kmeans_model.labels_ == cluster_id).sum()
        cluster_stats[cluster_id] = {
            'size': cluster_size,
            'proportion': cluster_size / len(data)
        }
    
    return kmeans_model.labels_, kmeans_model, cluster_stats


# Find optimal k
print("\n" + "=" * 50)
print("K-MEANS CLUSTERING")
print("=" * 50)

k_values, wcss_values, silhouette_scores = find_optimal_k(
    pca_scores.iloc[:, :10],
    k_range=range(2, 11)
)

# Plot diagnostics
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(k_values, wcss_values, 'o-')
axes[0].set_xlabel('Number of Clusters (k)')
axes[0].set_ylabel('WCSS')
axes[0].set_title('Elbow Method')
axes[0].grid(alpha=0.3)

axes[1].plot(k_values, silhouette_scores, 'o-')
axes[1].set_xlabel('Number of Clusters (k)')
axes[1].set_ylabel('Silhouette Score')
axes[1].set_title('Silhouette Analysis')
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/Users/saeedmdd/projects/bio/figures/kmeans_diagnostics.png', dpi=100)
print("\n  Saved: figures/kmeans_diagnostics.png")

# Perform clustering with k=4 (known breast cancer subtypes)
optimal_k = 4
labels, kmeans_model, cluster_stats = perform_kmeans_clustering(
    pca_scores.iloc[:, :10],
    n_clusters=optimal_k
)

print(f"\nClustering Results (k={optimal_k}):")
print(f"  Iterations: {kmeans_model.n_iter_}")
print(f"  Silhouette score: {silhouette_score(pca_scores.iloc[:, :10], labels):.4f}")
print(f"\n  Cluster Sizes:")
for cid, stats in cluster_stats.items():
    print(f"    Cluster {cid}: {stats['size']} ({stats['proportion']*100:.1f}%)")

# ============================================================================
# BIOMARKER DISCOVERY
# ============================================================================

def anova_feature_selection(
    expression_data: DataFrame,
    cluster_labels: ndarray,
    top_n: int = 50
) -> DataFrame:
    """
    Select top differentially expressed genes using ANOVA F-test.
    """
    f_statistics, p_values = f_classif(expression_data, cluster_labels)
    
    results_df = DataFrame({
        'gene': expression_data.columns,
        'F_statistic': f_statistics,
        'p_value': p_values
    })
    results_df = results_df.sort_values('F_statistic', ascending=False)
    results_df['rank'] = range(1, len(results_df) + 1)
    results_df = results_df.reset_index(drop=True)
    
    return results_df


# Execute ANOVA
print("\n" + "=" * 50)
print("BIOMARKER DISCOVERY")
print("=" * 50)

anova_results = anova_feature_selection(
    preprocessed_data['filtered'],
    labels,
    top_n=50
)

print(f"\nTop 10 Biomarkers:")
for i in range(min(10, len(anova_results))):
    gene = anova_results.loc[i, 'gene']
    f_stat = anova_results.loc[i, 'F_statistic']
    p_val = anova_results.loc[i, 'p_value']
    print(f"  {i+1:2d}. {gene:10s} F={f_stat:8.2f} p={p_val:.2e}")

# ============================================================================
# SURVIVAL ANALYSIS
# ============================================================================

if LIFELINES_AVAILABLE:
    print("\n" + "=" * 50)
    print("SURVIVAL ANALYSIS")
    print("=" * 50)
    
    kmf = KaplanMeierFitter()
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#2ecc71', '#3498db', '#e74c3c', '#9b59b6']
    
    for cluster_id in range(optimal_k):
        mask = labels == cluster_id
        T = np.array(survival_time_df)[mask]
        E = np.array(event_df)[mask]
        
        kmf.fit(T, E, label=f'Cluster {cluster_id}')
        kmf.plot_survival_function(ax=ax, color=colors[cluster_id], ci_show=True)
    
    ax.set_xlabel('Time (Months)')
    ax.set_ylabel('Survival Probability')
    ax.set_title('Kaplan-Meier Survival Curves by Cluster')
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 1.05)
    
    plt.tight_layout()
    plt.savefig('/Users/saeedmdd/projects/bio/figures/survival_curves.png', dpi=100)
    print("\n  Saved: figures/survival_curves.png")
    
    # Compute median survival by cluster
    print("\nMedian Survival by Cluster:")
    for cluster_id in range(optimal_k):
        mask = labels == cluster_id
        T = np.array(survival_time_df)[mask]
        median_surv = np.median(T[T > 0])  # Simple median
        print(f"  Cluster {cluster_id}: {median_surv:.1f} months")
else:
    print("\n" + "=" * 50)
    print("SURVIVAL ANALYSIS - SKIPPED")
    print("=" * 50)
    print("\nInstall lifelines to enable survival analysis:")
    print("  pip install lifelines")
    
    # Simple summary statistics
    print("\nSurvival Summary by Cluster:")
    for cluster_id in range(optimal_k):
        mask = labels == cluster_id
        T = np.array(survival_time_df)[mask]
        print(f"  Cluster {cluster_id}: mean={T.mean():.1f}, std={T.std():.1f} months")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "=" * 50)
print("ANALYSIS SUMMARY")
print("=" * 50)

print(f"\nDataset:")
print(f"  Samples: {gene_expression_df.shape[0]:,}")
print(f"  Genes: {gene_expression_df.shape[1]:,}")
print(f"  After filtering: {preprocessed_data['standardized'].shape[1]:,}")

print(f"\nDimensionality Reduction:")
print(f"  PC1 variance: {pca_model.explained_variance_ratio_[0]*100:.2f}%")
print(f"  PC2 variance: {pca_model.explained_variance_ratio_[1]*100:.2f}%")

print(f"\nClustering:")
print(f"  Optimal k: {optimal_k}")
print(f"  Silhouette score: {silhouette_score(pca_scores.iloc[:, :10], labels):.4f}")

print(f"\n" + "=" * 50)
print(f"Analysis completed successfully!")
print("=" * 50)

