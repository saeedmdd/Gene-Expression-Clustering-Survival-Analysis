# Cell 0
# Core scientific computing libraries
import numpy as np
import pandas as pd

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns

# Machine learning
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, silhouette_samples
from sklearn.feature_selection import f_classif

# Survival analysis
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test

# Local modules
import sys
sys.path.append('../src')
from preprocessing import TranscriptomicsData, preprocess_pipeline
from clustering import PCAAnalyzer, KMeansClusterer
from survival import SurvivalAnalyzer, compare_survival_by_groups

# Reproducibility settings
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Visualization settings
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['font.size'] = 10
sns.set_palette("husl")

print("Environment initialized successfully!")
print(f"NumPy version: {np.__version__}")
print(f"Pandas version: {pd.__version__}")

# Cell 1
# Final summary statistics
print("=" * 60)
print("TRANSCRIPTOMICS ANALYSIS - FINAL SUMMARY")
print("=" * 60)

print(f"\nDataset:")
print(f"  Samples: {expression_processed.shape[0]}")
print(f"  Genes: {expression_processed.shape[1]}")
print(f"  Clusters discovered: {optimal_k}")

print(f"\nClustering Quality:")
print(f"  Silhouette score: {clusterer.silhouette_scores[optimal_k]:.3f}")
print(f"  WCSS: {clusterer.inertia_scores[optimal_k]:.1f}")

print(f"\nSurvival Analysis:")
print(f"  Log-rank p-value: {logrank_results['p_value']:.4f}")
print(f"  Significant: {logrank_results['is_significant']}")

print(f"\nBiomarkers:")
print(f"  Significant genes (FDR<0.05): {sum(feature_importance['p_fdr'] < 0.05)}")
print(f"  Top biomarker: {top_biomarkers.iloc[0]['gene']}")

print("\n" + "=" * 60)
print("Analysis complete. All results saved to ../data/processed/")
print("=" * 60)

# Cell 2
# Initialize survival analyzer
survival_analyzer = SurvivalAnalyzer(figsize=(12, 6))

# Prepare survival data
durations = metadata_processed['survival_days'].values
events = metadata_processed['event'].values
clusters = metadata_processed['cluster'].values

# Create Kaplan-Meier survival curves
fig, ax = plt.subplots(figsize=(12, 7))

# Define colors for clusters
cluster_colors = sns.color_palette("Set1", optimal_k)
cluster_labels = [f'Cluster {i}' for i in range(optimal_k)]

# Plot survival curves for each cluster
for cluster_id in range(optimal_k):
    mask = clusters == cluster_id
    
    survival_analyzer.km_model.fit(
        durations[mask],
        events[mask],
        label=cluster_labels[cluster_id]
    )
    
    survival_analyzer.km_model.plot_survival_function(
        ax=ax,
        color=cluster_colors[cluster_id],
        ci_show=True,
        alpha=0.8
    )

# Perform log-rank test
logrank_results = survival_analyzer.perform_multivariate_logrank_test(
    durations, events, clusters
)

# Customize plot
ax.set_title('Kaplan-Meier Survival Curves by Molecular Subtype', 
             fontsize=14, fontweight='bold', pad=15)
ax.set_xlabel('Time (Days)', fontsize=12)
ax.set_ylabel('Survival Probability', fontsize=12)
ax.legend(loc='upper right', framealpha=0.9, fontsize=11)
ax.grid(True, alpha=0.3)
ax.set_xlim(left=0)
ax.set_ylim(bottom=0)

# Add test results
p_val = logrank_results['p_value']
sig_text = "Significant" if p_val < 0.05 else "Not Significant"

ax.text(0.02, 0.98, 
        f"Log-rank test:\n"
        f"χ² = {logrank_results['test_statistic']:.2f}\n"
        f"p = {p_val:.4f}\n"
        f"{sig_text} (α=0.05)",
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7),
        fontsize=10)

plt.tight_layout()
plt.savefig('../data/processed/survival_curves.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"\nLog-rank test results:")
print(f"  Test statistic: {logrank_results['test_statistic']:.4f}")
print(f"  p-value: {logrank_results['p_value']:.4f}")
print(f"  Interpretation: {logrank_results['interpretation']}")

# Cell 3
# Perform ANOVA F-test for feature selection
from scipy.stats import f_oneway

# Group expression data by cluster
cluster_groups = [expression_processed[metadata_processed['cluster'] == c].values 
                 for c in range(optimal_k)]

# Compute F-statistic for each gene
# Time complexity: O(k * n * m)
f_statistics = []
p_values = []

for gene_idx in range(expression_processed.shape[1]):
    gene_values = [group[:, gene_idx] for group in cluster_groups]
    
    # One-way ANOVA
    f_stat, p_val = f_oneway(*gene_values)
    f_statistics.append(f_stat)
    p_values.append(p_val)

# Create results DataFrame
feature_importance = pd.DataFrame({
    'gene': expression_processed.columns,
    'f_statistic': f_statistics,
    'p_value': p_values
})

# Apply FDR correction (Benjamini-Hochberg)
from scipy.stats import false_discovery_control
feature_importance['p_fdr'] = false_discovery_control(feature_importance['p_value'], method='bh')

# Sort by F-statistic (descending)
feature_importance = feature_importance.sort_values('f_statistic', ascending=False)

# Select top 50 biomarkers
top_n = 50
top_biomarkers = feature_importance.head(top_n)

print(f"Feature selection completed!")
print(f"\nTop {top_n} significant genes identified:")
print(top_biomarkers[['gene', 'f_statistic', 'p_value', 'p_fdr']].head(15).to_string(index=False))
print(f"\n... ({top_n-15} more genes)")

# Cell 4
# === Export Results ===
print("=" * 60)
print("EXPORTING RESULTS")
print("=" * 60)

# Create results directory
results_dir = Path('/Users/saeedmdd/projects/bio/data/results')
results_dir.mkdir(parents=True, exist_ok=True)

# Export cluster assignments
cluster_assignments = pd.DataFrame({
    'sample_id': X.index,
    'cluster': cluster_labels
})
cluster_assignments.to_csv(results_dir / 'cluster_assignments.csv', index=False)
print(f"Cluster assignments: {results_dir / 'cluster_assignments.csv'}")

# Export biomarker results
anova_results.to_csv(results_dir / 'anova_biomarkers.csv', index=False)
rf_results.to_csv(results_dir / 'randomforest_biomarkers.csv', index=False)
print(f"Biomarker results: {results_dir}")

# Export survival analysis results
survival_data.to_csv(results_dir / 'survival_data.csv', index=True)
hr_df.to_csv(results_dir / 'hazard_ratios.csv', index=True)
print(f"Survival analysis results: {results_dir}")

print("\n" + "=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)
print("\nAll results exported successfully.")
print("Notebook is ready for final review.")

# Cell 5
# === Visualize Hazard Ratios (Forest Plot) ===
fig, ax = plt.subplots(figsize=(10, 6))

y_positions = range(len(hr_df))
hr = hr_df['Hazard Ratio'].values
ci_lower = hr_df['95% CI Lower'].values
ci_upper = hr_df['95% CI Upper'].values

# Plot hazard ratios
colors = ['coral' if h > 1 else 'steelblue' for h in hr]
ax.scatter(hr, y_positions, c=colors, s=100, zorder=3, edgecolors='black', linewidth=1)

# Plot confidence intervals
ax.hlines(y_positions, ci_lower, ci_upper, colors='black', linewidth=2, zorder=2)

# Add reference line at HR=1
ax.axvline(x=1, color='gray', linestyle='--', linewidth=2, alpha=0.7)

# Labels
ax.set_yticks(y_positions)
ax.set_yticklabels(hr_df.index, fontsize=11)
ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=12, fontweight='bold')
ax.set_title('Cox Proportional Hazards: Forest Plot', fontsize=14, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')

# Add significance markers
for i, (h, sig) in enumerate(zip(hr, hr_df['Significant'])):
    if sig:
        ax.text(h, i, '*',
               ha='left' if h > 1 else 'right',
               va='center', fontsize=16, fontweight='bold')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='coral', label='Increased Risk (HR > 1)'),
    Patch(facecolor='steelblue', label='Decreased Risk (HR < 1)'),
    plt.Line2D([0], [0], color='gray', linestyle='--', label='No Effect (HR = 1)'),
    plt.Line2D([0], [0], marker='*', color='black', linestyle='None',
              markersize=12, label='p < 0.05')
]
ax.legend(handles=legend_elements, loc='lower right', framealpha=0.9)

plt.tight_layout()
plt.show()

# Cell 6
# === Cox Proportional Hazards Model ===
print("=" * 60)
print("COX PROPORTIONAL HAZARDS MODEL")
print("=" * 60)

# Prepare data for Cox model
cox_data = survival_data[['overall_survival_months', 'overall_survival_status', 'cluster']].copy()

# Add clinical covariates if available
if 'age_at_diagnosis' in metadata_df.columns:
    cox_data['age_at_diagnosis'] = metadata_df.loc[cox_data.index, 'age_at_diagnosis'].values

# Create dummy variables for cluster
cox_data = pd.get_dummies(cox_data, columns=['cluster'], drop_first=False)

# Remove rows with missing values
cox_data = cox_data.dropna()

print(f"\nCox Model Data:")
print(f"  Samples: {len(cox_data)}")
print(f"  Covariates: {list(cox_data.columns)}")

# Fit Cox model
cph = CoxPHFitter()
cph.fit(cox_data, duration_col='overall_survival_months', event_col='overall_survival_status')

# Print summary
print("\nModel Summary:")
print("-" * 60)
cph.print_summary()

# Extract hazard ratios
hr_df = pd.DataFrame({
    'Hazard Ratio': np.exp(cph.params_['coef']),
    '95% CI Lower': np.exp(cph.params_['coef'] - 1.96 * cph.confidence_intervals_['upper coef']),
    '95% CI Upper': np.exp(cph.params_['coef'] + 1.96 * cph.confidence_intervals_['lower coef']),
    'p-value': cph.summary['p'],
    'Significant': cph.summary['p'] < 0.05
})

print("\n" + "=" * 60)
print("HAZARD RATIOS")
print("=" * 60)
print(hr_df.to_string())

# Cell 7
# === Kaplan-Meier Survival Analysis ===
print("=" * 60)
print("SURVIVAL ANALYSIS: KAPLAN-MEIER")
print("=" * 60)

# Prepare survival data
try:
    survival_data = final_metadata[['overall_survival_months', 'overall_survival_status']].copy()
except NameError:
    survival_data = metadata_df[['overall_survival_months', 'overall_survival_status']].copy()

# Align with cluster assignments
survival_data = survival_data.iloc[:len(cluster_labels)].copy()
survival_data['cluster'] = cluster_labels

# Remove rows with missing survival data
survival_data = survival_data.dropna(subset=['overall_survival_months', 'overall_survival_status'])

print(f"\nSurvival Data Summary:")
print(f"  Total samples: {len(survival_data)}")
print(f"  Events (deaths): {survival_data['overall_survival_status'].sum()}")
print(f"  Censored: {(1 - survival_data['overall_survival_status']).sum()}")
print(f"  Median follow-up: {survival_data['overall_survival_months'].median():.1f} months")

# Initialize Kaplan-Meier fitter
kmf = KaplanMeierFitter()

# Create figure
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Kaplan-Meier curves
ax1 = axes[0]
colors = sns.color_palette("Set2", len(survival_data['cluster'].unique()))

cluster_survival_stats = {}
for i, cluster in enumerate(sorted(survival_data['cluster'].unique())):
    cluster_data = survival_data[survival_data['cluster'] == cluster]
    
    kmf.fit(
        durations=cluster_data['overall_survival_months'],
        event_observed=cluster_data['overall_survival_status'],
        label=f'Cluster {int(cluster)} (n={len(cluster_data)})'
    )
    kmf.plot_survival_function(ax=ax1, color=colors[i], ci_show=True)
    
    cluster_survival_stats[f'cluster_{int(cluster)}'] = {
        'n_samples': len(cluster_data),
        'n_events': cluster_data['overall_survival_status'].sum(),
        'median_survival': kmf.median_survival_time_,
        'event_rate': cluster_data['overall_survival_status'].mean()
    }

ax1.set_xlabel('Time (months)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Survival Probability', fontsize=12, fontweight='bold')
ax1.set_title('Kaplan-Meier Survival Curves by Cluster', fontsize=14, fontweight='bold')
ax1.legend(loc='best', framealpha=0.9)
ax1.grid(True, alpha=0.3)
ax1.set_xlim(left=0)

# Perform log-rank test
results = multivariate_logrank_test(
    survival_data['overall_survival_months'],
    survival_data['cluster'],
    survival_data['overall_survival_status']
)

# Add test results to plot
test_text = f"Log-rank test:\\nχ² = {results.test_statistic:.2f}\\np-value = {results.p_value:.4f}\\ndf = {len(survival_data['cluster'].unique()) - 1}"

ax1.text(0.02, 0.98, test_text,
        transform=ax1.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8),
        fontsize=10)

# Plot 2: Cumulative incidence
ax2 = axes[1]
for i, cluster in enumerate(sorted(survival_data['cluster'].unique())):
    cluster_data = survival_data[survival_data['cluster'] == cluster]
    
    kmf.fit(
        durations=cluster_data['overall_survival_months'],
        event_observed=cluster_data['overall_survival_status'],
        label=f'Cluster {int(cluster)}'
    )
    survival_df = kmf.survival_function_
    cumulative_incidence = 1 - survival_df
    ax2.plot(cumulative_incidence.index, cumulative_incidence.values,
            color=colors[i], linewidth=2, label=f'Cluster {int(cluster)}')
    ax2.fill_between(cumulative_incidence.index, 0, cumulative_incidence.values.flatten(),
                     color=colors[i], alpha=0.2)

ax2.set_xlabel('Time (months)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Cumulative Incidence', fontsize=12, fontweight='bold')
ax2.set_title('Cumulative Incidence by Cluster', fontsize=14, fontweight='bold')
ax2.legend(loc='lower right', framealpha=0.9)
ax2.grid(True, alpha=0.3)
ax2.set_xlim(left=0)
ax2.set_ylim(0, 1)

plt.tight_layout()
plt.show()

# Print cluster statistics
print("\nCluster Survival Statistics:")
print("-" * 60)
for cluster_name, stats in cluster_survival_stats.items():
    median_surv = stats['median_survival']
    median_str = f"{median_surv:.1f} months" if median_surv is not None else "Not reached"
    print(f"{cluster_name}:")
    print(f"  Samples: {stats['n_samples']}, Events: {stats['n_events']}")
    print(f"  Event rate: {stats['event_rate']:.1%}")
    print(f"  Median survival: {median_str}")

print("\n" + "=" * 60)
print("LOG-RANK TEST RESULTS")
print("=" * 60)
print(f"  Test statistic: {results.test_statistic:.4f}")
print(f"  Degrees of freedom: {len(survival_data['cluster'].unique()) - 1}")
print(f"  P-value: {results.p_value:.4f}")
print(f"  Result: {'Significant' if results.p_value < 0.05 else 'Not significant'} (α=0.05)")
print("=" * 60)

# Cell 8
# === Visualize Biomarker Discovery Results ===
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.35)

# 1. Volcano plot (ANOVA)
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(anova_results['fold_change'], anova_results['-log10_p'],
           alpha=0.3, s=10, color='gray')

# Highlight significant genes
significant = (anova_results['p_value'] < 0.001) & (np.abs(anova_results['fold_change']) > 1)
ax1.scatter(anova_results.loc[significant, 'fold_change'], anova_results.loc[significant, '-log10_p'],
           alpha=0.6, s=20, color='coral')

ax1.axhline(y=-np.log10(0.001), color='red', linestyle='--', alpha=0.5)
ax1.axvline(x=-1, color='red', linestyle='--', alpha=0.5)
ax1.axvline(x=1, color='red', linestyle='--', alpha=0.5)
ax1.set_xlabel('Fold Change', fontsize=10)
ax1.set_ylabel('-log10(p-value)', fontsize=10)
ax1.set_title('Volcano Plot (ANOVA)', fontsize=12, fontweight='bold')
ax1.grid(True, alpha=0.3)

# 2. Top ANOVA genes
ax2 = fig.add_subplot(gs[0, 1])
top_anova = anova_results.head(25)
ax2.barh(range(len(top_anova)), top_anova['f_statistic'].values,
         color='steelblue', alpha=0.7)
ax2.set_yticks(range(len(top_anova)))
ax2.set_yticklabels(top_anova['gene'].values, fontsize=7)
ax2.set_xlabel('F-statistic', fontsize=10)
ax2.set_title('Top 25 Genes by ANOVA F-test', fontsize=12, fontweight='bold')
ax2.invert_yaxis()
ax2.grid(True, alpha=0.3, axis='x')

# 3. Top RF genes
ax3 = fig.add_subplot(gs[0, 2])
top_rf = rf_results.head(25)
ax3.barh(range(len(top_rf)), top_rf['importance'].values,
         color='forestgreen', alpha=0.7)
ax3.set_yticks(range(len(top_rf)))
ax3.set_yticklabels(top_rf['gene'].values, fontsize=7)
ax3.set_xlabel('Feature Importance', fontsize=10)
ax3.set_title('Top 25 Genes by Random Forest', fontsize=12, fontweight='bold')
ax3.invert_yaxis()
ax3.grid(True, alpha=0.3, axis='x')

# 4. Overlap between methods
ax4 = fig.add_subplot(gs[1, 0])
top_anova_set = set(anova_results.head(50)['gene'])
top_rf_set = set(rf_results.head(50)['gene'])

only_anova = len(top_anova_set - top_rf_set)
only_rf = len(top_rf_set - top_anova_set)
both = len(top_anova_set & top_rf_set)

ax4.barh(0, only_anova, label='ANOVA only', color='steelblue', alpha=0.7)
ax4.barh(0, both, left=only_anova, label='Both methods', color='purple', alpha=0.7)
ax4.barh(1, only_rf, label='RF only', color='forestgreen', alpha=0.7)
ax4.barh(1, both, left=only_rf, color='purple', alpha=0.7)

ax4.set_yticks([0, 1])
ax4.set_yticklabels(['Top ANOVA', 'Top RF'])
ax4.set_xlabel('Count', fontsize=10)
ax4.set_title('Overlap Between Methods (Top 50)', fontsize=12, fontweight='bold')
ax4.legend(loc='lower right')

# 5. Cumulative importance
ax5 = fig.add_subplot(gs[1, 1])
cumulative_importance = np.cumsum(rf_results['importance'].values)
cumulative_importance = cumulative_importance / cumulative_importance[-1] * 100
ax5.plot(range(len(cumulative_importance)), cumulative_importance,
         color='coral', linewidth=2)
ax5.axhline(y=80, color='red', linestyle='--', alpha=0.5)
ax5.set_xlabel('Number of Genes', fontsize=10)
ax5.set_ylabel('Cumulative Importance (%)', fontsize=10)
ax5.set_title('Cumulative Feature Importance', fontsize=12, fontweight='bold')
ax5.grid(True, alpha=0.3)

# 6. P-value distribution
ax6 = fig.add_subplot(gs[1, 2])
ax6.hist(anova_results['p_value'], bins=50, color='steelblue',
         alpha=0.7, edgecolor='black')
ax6.set_xlabel('P-value', fontsize=10)
ax6.set_ylabel('Frequency', fontsize=10)
ax6.set_title('P-value Distribution', fontsize=12, fontweight='bold')
ax6.axvline(x=0.05, color='red', linestyle='--', linewidth=2)
ax6.axvline(x=0.001, color='red', linestyle='--', linewidth=2)
ax6.grid(True, alpha=0.3, axis='y')

# 7. Heatmap of top biomarkers across clusters
ax7 = fig.add_subplot(gs[2, :])

# Get consensus biomarkers
consensus_genes = list(top_anova_set & top_rf_set)
if len(consensus_genes) < 20:
    # Combine rankings if overlap is small
    combined_scores = {}
    for _, row in anova_results.iterrows():
        combined_scores[row['gene']] = combined_scores.get(row['gene'], 0) + (len(anova_results) - row['rank'])
    for _, row in rf_results.iterrows():
        combined_scores[row['gene']] = combined_scores.get(row['gene'], 0) + (len(rf_results) - row['rank']) * 2
    top_genes = sorted(combined_scores, key=combined_scores.get, reverse=True)[:30]
else:
    top_genes = consensus_genes

# Create heatmap
heatmap_data = X[list(top_genes)].copy()
heatmap_data['cluster'] = cluster_labels
cluster_means = heatmap_data.groupby('cluster').mean()

# Z-score by row for visualization
cluster_means_z = (cluster_means - cluster_means.mean(axis=1).values.reshape(-1, 1)) / cluster_means.std(axis=1).values.reshape(-1, 1)

sns.heatmap(cluster_means_z.T, cmap='RdYlBu_r', center=0,
            cbar_kws={'label': 'Z-score'}, ax=ax7)
ax7.set_xlabel('Cluster', fontsize=11, fontweight='bold')
ax7.set_ylabel('Gene', fontsize=11, fontweight='bold')
ax7.set_title(f'Expression of Top {len(top_genes)} Biomarker Genes Across Clusters',
             fontsize=12, fontweight='bold')

plt.suptitle('Biomarker Discovery: Differentially Expressed Genes',
            fontsize=16, fontweight='bold')
plt.show()

# Print consensus biomarkers
print("\n" + "=" * 60)
print("CONSENSUS BIOMARKERS")
print("=" * 60)
print(f"\nGenes identified by both ANOVA and Random Forest (top 50):")
for gene in sorted(top_anova_set & top_rf_set):
    anova_rank = anova_results[anova_results['gene'] == gene]['rank'].values[0]
    rf_rank = rf_results[rf_results['gene'] == gene]['rank'].values[0]
    print(f"  {gene}: ANOVA rank {anova_rank}, RF rank {rf_rank}")
print("=" * 60)

# Cell 9
# === Random Forest Feature Importance ===
print("Training Random Forest classifier...")
print("=" * 60)

# Train Random Forest
rf = RandomForestClassifier(
    n_estimators=100,
    max_features='sqrt',
    min_samples_split=2,
    min_samples_leaf=1,
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=RANDOM_STATE
)

rf.fit(X, cluster_labels)

# Extract feature importance
importance = rf.feature_importances_
std = np.std([tree.feature_importances_ for tree in rf.estimators_], axis=0)

# Create results DataFrame
rf_results = pd.DataFrame({
    'gene': X.columns,
    'importance': importance,
    'std': std
})

rf_results['relative_importance'] = rf_results['importance'] / rf_results['importance'].sum() * 100
rf_results = rf_results.sort_values('importance', ascending=False)
rf_results['rank'] = range(1, len(rf_results) + 1)

print(f"\nModel Performance:")
print(f"  Out-of-bag accuracy: {rf.oob_score_:.4f}")
print(f"  Training accuracy: {rf.score(X, cluster_labels):.4f}")

print(f"\nTop 50 Important Genes:")
print("-" * 60)
print(rf_results[['gene', 'importance', 'relative_importance']].head(50).to_string(index=False))

print(f"\n" + "=" * 60)
print("FEATURE IMPORTANCE SUMMARY")
print("=" * 60)
print(f"  Total features: {len(rf_results)}")
print(f"  Features with importance > 0: {np.sum(rf_results['importance'] > 0)}")
print(f"  Top 1% features account for: {rf_results.head(int(len(rf_results)*0.01))['importance'].sum():.2%} of importance")
print(f"  Top 10% features account for: {rf_results.head(int(len(rf_results)*0.1))['importance'].sum():.2%} of importance")
print("=" * 60)

# Cell 10
# === ANOVA F-test for Feature Selection ===
print("Performing ANOVA F-test...")
print("=" * 60)

# Perform ANOVA F-test
f_statistic, p_values = f_classif(X, cluster_labels)

# Create results DataFrame
anova_results = pd.DataFrame({
    'gene': X.columns,
    'f_statistic': f_statistic,
    'p_value': p_values,
    '-log10_p': -np.log10(p_values + 1e-300)  # Avoid log(0)
})

# Calculate fold change between clusters
cluster_means = X.groupby(cluster_labels).mean()
max_mean = cluster_means.max()
min_mean = cluster_means.min()
anova_results['fold_change'] = max_mean.values - min_mean.values

# Adjust for multiple testing (Benjamini-Hochberg FDR)
from scipy.stats import rankdata
n_tests = len(anova_results)
ranks = rankdata(anova_results['p_value'])
anova_results['fdr'] = anova_results['p_value'] * n_tests / ranks
anova_results['fdr'] = np.minimum(anova_results['fdr'], 1.0)  # Cap at 1

# Sort by F-statistic
anova_results = anova_results.sort_values('f_statistic', ascending=False)
anova_results['rank'] = range(1, len(anova_results) + 1)

print(f"\nTop 50 Significant Genes:")
print("-" * 60)
print(anova_results[['gene', 'f_statistic', 'p_value', 'fdr', 'fold_change']].head(50).to_string(index=False))

print(f"\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)
print(f"  Significant genes (p < 0.001): {np.sum(anova_results['p_value'] < 0.001)}")
print(f"  Significant genes (FDR < 0.05): {np.sum(anova_results['fdr'] < 0.05)}")
print(f"  Mean F-statistic: {anova_results['f_statistic'].mean():.2f}")
print("=" * 60)

# Cell 11
# === Perform PCA ===
# If we haven't done PCA yet, do it now
try:
    X_pca
    print("PCA already performed. Using existing results.")
except NameError:
    print("Performing PCA...")
    pca = PCA(n_components=min(50, X.shape[1], X.shape[0]-1), random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    
    # Determine optimal number of clusters using silhouette analysis
    from sklearn.metrics import silhouette_score, calinski_harabasz_score
    
    silhouette_scores = []
    ch_scores = []
    K_range = range(2, 8)
    
    for k in K_range:
        kmeans = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans.fit_predict(X_pca)
        silhouette_scores.append(silhouette_score(X_pca, labels))
        ch_scores.append(calinski_harabasz_score(X_pca, labels))
    
    # Select optimal k (max silhouette score)
    optimal_k = K_range[np.argmax(silhouette_scores)]
    
    # Perform final clustering
    kmeans_final = KMeans(n_clusters=optimal_k, random_state=RANDOM_STATE, n_init=10)
    cluster_labels = kmeans_final.fit_predict(X_pca)
    
    print(f"Optimal number of clusters: {optimal_k}")
    print(f"Silhouette score: {max(silhouette_scores):.4f}")
    
    # Visualize cluster selection metrics
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].plot(K_range, silhouette_scores, marker='o', linewidth=2)
    axes[0].axvline(optimal_k, color='red', linestyle='--', label=f'Optimal k={optimal_k}')
    axes[0].set_xlabel('Number of Clusters')
    axes[0].set_ylabel('Silhouette Score')
    axes[0].set_title('Silhouette Analysis')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(K_range, ch_scores, marker='s', linewidth=2, color='orange')
    axes[1].set_xlabel('Number of Clusters')
    axes[1].set_ylabel('Calinski-Harabasz Score')
    axes[1].set_title('Calinski-Harabasz Index')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# Cell 12
# Perform clustering with optimal k
cluster_labels = clusterer.fit_predict(pc_scores.values, n_clusters=optimal_k)

# Add cluster labels to metadata
metadata_processed['cluster'] = cluster_labels

# Display cluster summary
cluster_summary = clusterer.get_cluster_summary(pc_scores.values)
print("Cluster Summary:")
print(cluster_summary.to_string(index=False))

# Cell 13
# Visualize cluster selection metrics
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Elbow plot
ks = list(clusterer.inertia_scores.keys())
inertias = list(clusterer.inertia_scores.values())

axes[0].plot(ks, inertias, marker='o', color='steelblue', linewidth=2, markersize=8)
axes[0].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal k={optimal_k}')
axes[0].set_xlabel('Number of Clusters (k)', fontsize=11)
axes[0].set_ylabel('Within-Cluster Sum of Squares (WCSS)', fontsize=11)
axes[0].set_title('Elbow Method', fontweight='bold', fontsize=12)
axes[0].legend()
axes[0].grid(alpha=0.3)

# Right: Silhouette scores
silhouette_ks = list(clusterer.silhouette_scores.keys())
silhouette_vals = list(clusterer.silhouette_scores.values())

axes[1].plot(silhouette_ks, silhouette_vals, marker='o', color='coral', linewidth=2, markersize=8)
axes[1].axvline(x=optimal_k, color='red', linestyle='--', alpha=0.7, label=f'Optimal k={optimal_k}')
axes[1].set_xlabel('Number of Clusters (k)', fontsize=11)
axes[1].set_ylabel('Silhouette Score', fontsize=11)
axes[1].set_title('Silhouette Analysis', fontweight='bold', fontsize=12)
axes[1].legend()
axes[1].grid(alpha=0.3)

# Add explanation text
axes[1].text(0.02, 0.98, 
             'Higher = Better separation\nRange: [-1, 1]\n>0.5 = Good structure',
             transform=axes[1].transAxes,
             verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
             fontsize=9)

plt.tight_layout()
plt.savefig('../data/processed/kmeans_cluster_selection.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nCluster selection summary:")
for k in ks:
    sil = clusterer.silhouette_scores.get(k, 'N/A')
    print(f"  k={k}: WCSS={clusterer.inertia_scores[k]:.0f}, Silhouette={sil:.3f}" if sil != 'N/A' else f"  k={k}: WCSS={clusterer.inertia_scores[k]:.0f}")

# Cell 14
# === Import Additional Libraries for Feature Selection ===
from sklearn.feature_selection import f_classif
from sklearn.ensemble import RandomForestClassifier
from lifelines.statistics import multivariate_logrank_test
from lifelines import CoxPHFitter
import warnings
warnings.filterwarnings('ignore')

# === Ensure we have preprocessed data ===
# If final_expression doesn't exist, use the processed data
try:
    X = final_expression
    y = final_metadata['tumor_stage']  # Use tumor stage as initial grouping
except NameError:
    # Fall back to earlier variables
    X = standardized_expression if 'standardized_expression' in locals() else expression_df
    y = metadata_df['tumor_stage']

print(f"Data shape for biomarker discovery: {X.shape}")
print(f"Number of classes: {y.nunique()}")

# Cell 15
# Initialize K-means clusterer
# We'll evaluate k from 2 to 8 clusters
clusterer = KMeansClusterer(
    k_range=(2, 8),
    random_state=RANDOM_STATE,
    n_init=10,        # Multiple restarts to find global optimum
    max_iter=300
)

# Find optimal k using both elbow method and silhouette analysis
optimal_k = clusterer.find_optimal_k(pc_scores.values, method='both')

print(f"Optimal number of clusters: {optimal_k}")

# Cell 16
# Visualize explained variance (Scree plot)
variance_summary = pca_analyzer.get_variance_summary()
n_display = min(20, len(variance_summary))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Left: Scree plot (individual variance)
axes[0].bar(range(1, n_display + 1), 
           variance_summary['Explained_Variance_Ratio'].head(n_display),
           color='steelblue', alpha=0.7)
axes[0].set_xlabel('Principal Component', fontsize=11)
axes[0].set_ylabel('Proportion of Variance Explained', fontsize=11)
axes[0].set_title('Scree Plot', fontweight='bold', fontsize=12)
axes[0].set_xticks(range(1, n_display + 1))
axes[0].grid(axis='y', alpha=0.3)

# Right: Cumulative variance
axes[1].plot(range(1, n_display + 1), 
             variance_summary['Cumulative_Variance'].head(n_display),
             marker='o', color='coral', linewidth=2)
axes[1].axhline(y=0.9, color='red', linestyle='--', alpha=0.5, label='90% threshold')
axes[1].axhline(y=0.95, color='darkred', linestyle='--', alpha=0.5, label='95% threshold')
axes[1].set_xlabel('Principal Component', fontsize=11)
axes[1].set_ylabel('Cumulative Variance Explained', fontsize=11)
axes[1].set_title('Cumulative Explained Variance', fontweight='bold', fontsize=12)
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('../data/processed/pca_variance_explained.png', dpi=300, bbox_inches='tight')
plt.show()

# Report number of components for key variance thresholds
for threshold in [0.80, 0.90, 0.95]:
    n_needed = np.argmax(variance_summary['Cumulative_Variance'] >= threshold) + 1
    print(f"Components needed for {threshold*100:.0f}% variance: {n_needed}")

# Cell 17
# Initialize PCA analyzer
# Keep enough components to explain 95% of variance
pca_analyzer = PCAAnalyzer(n_components=0.95, scale=False, random_state=RANDOM_STATE)

# Fit and transform the expression data
pc_scores = pca_analyzer.fit_transform(expression_processed)

print(f"PCA completed!")
print(f"Original dimensions: {expression_processed.shape}")
print(f"Reduced dimensions: {pc_scores.shape}")
print(f"\nVariance explained by first 10 PCs:")
print(pca_analyzer.get_variance_summary().head(10).to_string(index=False))

# Cell 18
# Visualize preprocessing effects
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Raw expression distribution
axes[0].hist(expression_raw.values.flatten(), bins=50, alpha=0.7, color='steelblue')
axes[0].set_title('Raw Expression', fontweight='bold')
axes[0].set_xlabel('Expression Value')
axes[0].set_ylabel('Frequency')

# Log-transformed distribution
# Apply log2 for visualization
log_data = np.log2(expression_raw + 1)
axes[1].hist(log_data.values.flatten(), bins=50, alpha=0.7, color='coral')
axes[1].set_title('Log2 Transformed', fontweight='bold')
axes[1].set_xlabel('Log2(Expression + 1)')

# Standardized distribution
axes[2].hist(expression_processed.values.flatten(), bins=50, alpha=0.7, color='mediumseagreen')
axes[2].set_title('Standardized (Z-score)', fontweight='bold')
axes[2].set_xlabel('Z-score')
axes[2].axvline(0, color='black', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('../data/processed/preprocessing_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nKey observations:")
print("- Raw: Right-skewed (typical of count data)")
print("- Log2: Symmetric distribution (suitable for linear methods)")
print("- Z-score: Centered at 0, unit variance (ready for PCA/clustering)")

# Cell 19
# Initialize transcriptomics data container
data_container = TranscriptomicsData(expression_raw, metadata_raw)

print("Raw data summary:")
print(f"  Shape: {data_container.expression.shape}")
print(f"  Missing values: {data_container.expression.isna().sum().sum()}")
print(f"  Data type: {data_container.expression.dtypes.unique()[0]}")

# Apply preprocessing pipeline
processed_data = preprocess_pipeline(
    expression_raw,
    metadata_raw,
    filter_missing=False,      # No missing values in synthetic data
    log_transform=True,        # Critical for variance stabilization
    pseudocount=1.0,           # Prevents log(0)
    impute_method='median',    # Robust to outliers
    standardize=True,          # Z-score normalization
    standardize_method='zscore',
    remove_outliers=False,     # Skip for now
    verbose=True
)

# Store processed data for downstream analysis
expression_processed = processed_data.expression
metadata_processed = processed_data.metadata

# Cell 20
# Generate synthetic breast cancer expression dataset
def generate_synthetic_data(n_samples=200, n_genes=1000, n_subtypes=3, random_state=42):
    """
    Generate synthetic gene expression data mimicking breast cancer subtypes.
    
    This creates distinct expression patterns corresponding to:
    - Luminal A (ER+, PR+, HER2-): Better prognosis
    - Luminal B (ER+, PR+, HER2+): Intermediate prognosis
    - Basal/Triple Negative (ER-, PR-, HER2-): Poorer prognosis
    
    Returns:
        tuple: (expression_df, metadata_df)
    """
    np.random.seed(random_state)
    
    # Create subtype-specific expression patterns using cluster centers
    cluster_centers = np.random.randn(n_subtypes, n_genes) * 2
    
    # Add subtype-specific biomarker patterns
    # ESR1 (estrogen receptor) high in luminal subtypes
    cluster_centers[0, :100] += 3   # Luminal A
    cluster_centers[1, :100] += 2   # Luminal B
    
    # HER2 high in HER2-enriched
    cluster_centers[1, 100:200] += 2.5
    
    # Proliferation markers high in Basal
    cluster_centers[2, 200:300] += 3
    
    # Generate expression data
    from sklearn.datasets import make_blobs
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_genes,
        centers=cluster_centers,
        cluster_std=1.5,
        random_state=random_state
    )
    
    # Shift to positive values (RNA-seq counts are non-negative)
    X = X - X.min() + 1
    
    # Create gene names
    gene_names = [f'GENE_{i:04d}' for i in range(n_genes)]
    
    # Add known biomarkers
    gene_names[0] = 'ESR1'      # Estrogen Receptor
    gene_names[1] = 'PGR'       # Progesterone Receptor
    gene_names[2] = 'ERBB2'     # HER2
    gene_names[3] = 'MKI67'     # Proliferation marker
    gene_names[4] = 'CDH1'      # E-cadherin
    
    # Create expression DataFrame
    sample_ids = [f'SAMPLE_{i:04d}' for i in range(n_samples)]
    expression_df = pd.DataFrame(X, index=sample_ids, columns=gene_names)
    
    # Create metadata with survival information
    # Subtype-specific survival characteristics
    base_survival = {0: 3650, 1: 2190, 2: 1095}  # Days: ~10yr, 6yr, 3yr
    hazard_ratios = {0: 1.0, 1: 1.5, 2: 2.5}
    
    survival_times = []
    events = []
    true_subtypes = []
    subtype_names = {0: 'Luminal A', 1: 'Luminal B', 2: 'Basal/TN'}
    
    for i in range(n_samples):
        subtype = y[i]
        true_subtypes.append(subtype_names[subtype])
        
        # Generate survival time with subtype-specific hazard
        base = base_survival[subtype]
        hr = hazard_ratios[subtype]
        
        # Add random variation
        survival_time = abs(np.random.exponential(base / hr))
        survival_times.append(min(survival_time, 3650))  # Cap at 10 years
        
        # Event indicator (censoring ~30% of samples)
        if survival_time < 3000:
            events.append(1)
        else:
            events.append(np.random.choice([0, 1], p=[0.3, 0.7]))
    
    metadata_df = pd.DataFrame({
        'true_subtype': true_subtypes,
        'survival_days': survival_times,
        'event': events,
        'age': np.random.randint(35, 85, n_samples),
        'stage': np.random.choice(['I', 'II', 'III'], n_samples, p=[0.3, 0.5, 0.2])
    }, index=sample_ids)
    
    return expression_df, metadata_df

# Generate the dataset
expression_raw, metadata_raw = generate_synthetic_data(n_samples=200, n_genes=1000)

print("Dataset generated successfully!")
print(f"\nExpression matrix shape: {expression_raw.shape}")
print(f"Metadata shape: {metadata_raw.shape}")
print(f"\nTrue subtype distribution:")
print(metadata_raw['true_subtype'].value_counts())
print(f"\nMemory usage: {expression_raw.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

