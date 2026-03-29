"""
Survival Analysis Helper Module

This module provides utilities for Kaplan-Meier survival analysis and statistical testing
in the context of cancer transcriptomics research.

Author: Bioinformatics Portfolio Project
Created: 2026-03-25
"""

from typing import Optional, Dict, List, Tuple, Union
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from scipy.stats import chi2


class SurvivalAnalyzer:
    """
    A class for performing survival analysis including Kaplan-Meier estimation,
    log-rank testing, and Cox proportional hazards modeling.
    """

    def __init__(self, figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize the SurvivalAnalyzer.

        Args:
            figsize: Default figure size for plots (width, height)
        """
        self.figsize = figsize
        self.km_model = KaplanMeierFitter()
        self.cox_model = CoxPHFitter()
        self._setup_style()

    def _setup_style(self) -> None:
        """Configure plotting style for consistency."""
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 100
        plt.rcParams['savefig.dpi'] = 300
        plt.rcParams['font.family'] = 'DejaVu Sans'

    def plot_kaplan_meier(
        self,
        durations: np.ndarray,
        event_observed: np.ndarray,
        labels: Optional[List[str]] = None,
        groups: Optional[np.ndarray] = None,
        confidence_interval: bool = True,
        ci_show: bool = True,
        ax: Optional[plt.Axes] = None,
        palette: Optional[str] = "Set1",
        title: str = "Kaplan-Meier Survival Curve",
        xlabel: str = "Time (days)",
        ylabel: str = "Survival Probability",
        legend_loc: str = "best",
        at_risk_counts: bool = True,
        **kwargs
    ) -> plt.Axes:
        """
        Plot Kaplan-Meier survival curves for one or more groups.

        Args:
            durations: Array of survival times
            event_observed: Binary array where 1=event occurred, 0=censored
            labels: Optional labels for each group
            groups: Optional group assignments for each sample
            confidence_interval: Whether to calculate confidence intervals
            ci_show: Whether to display confidence intervals on plot
            ax: Optional matplotlib Axes object
            palette: Color palette name
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            legend_loc: Legend location
            at_risk_counts: Whether to show at-risk table
            **kwargs: Additional arguments passed to plot_survival_function

        Returns:
            matplotlib Axes object
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figsize)

        if groups is None:
            # Single group Kaplan-Meier
            self.km_model.fit(
                durations,
                event_observed,
                label=labels[0] if labels else "Survival Curve",
                confidence_interval=confidence_interval
            )
            self.km_model.plot_survival_function(
                ax=ax,
                ci_show=ci_show,
                **kwargs
            )
        else:
            # Multiple groups
            unique_groups = np.unique(groups)
            colors = sns.color_palette(palette, n_colors=len(unique_groups))

            for i, group in enumerate(unique_groups):
                mask = groups == group
                label = labels[i] if labels and i < len(labels) else f"Group {group}"

                self.km_model.fit(
                    durations[mask],
                    event_observed[mask],
                    label=label,
                    confidence_interval=confidence_interval
                )
                self.km_model.plot_survival_function(
                    ax=ax,
                    ci_show=ci_show,
                    color=colors[i],
                    **kwargs
                )

        ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend(loc=legend_loc, framealpha=0.9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)

        # Add at-risk counts table if requested
        if at_risk_counts and groups is not None:
            self._add_at_risk_table(ax, durations, groups)

        plt.tight_layout()
        return ax

    def _add_at_risk_table(
        self,
        ax: plt.Axes,
        durations: np.ndarray,
        groups: np.ndarray
    ) -> None:
        """
        Add at-risk counts table below the survival plot.

        Args:
            ax: Matplotlib Axes object
            durations: Survival times
            groups: Group assignments
        """
        unique_groups = np.sort(np.unique(groups))
        max_time = np.max(durations)

        # Define time points for at-risk table
        n_timepoints = 5
        timepoints = np.linspace(0, max_time, n_timepoints)

        # Calculate at-risk counts
        at_risk_data = []
        for time_point in timepoints:
            row = [f"{int(time_point)}"]
            for group in unique_groups:
                mask = (groups == group) & (durations >= time_point)
                row.append(str(np.sum(mask)))
            at_risk_data.append(row)

        # Create table
        header = ['Time'] + [f'Group {g}' for g in unique_groups]

        # Position table below plot
        table_ypos = -0.25 - 0.03 * len(unique_groups)
        table = ax.table(
            cellText=at_risk_data,
            colLabels=header,
            loc='bottom',
            cellLoc='center',
            bbox=[0, table_ypos, 1, 0.15]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 1.5)

        # Adjust subplot to make room for table
        ax.figure.subplots_adjust(bottom=0.3 + 0.05 * len(unique_groups))

    def perform_logrank_test(
        self,
        durations_a: np.ndarray,
        events_a: np.ndarray,
        durations_b: np.ndarray,
        events_b: np.ndarray,
        label_a: str = "Group A",
        label_b: str = "Group B",
        alpha: float = 0.05
    ) -> Dict[str, Union[float, bool, str]]:
        """
        Perform log-rank test between two groups.

        Args:
            durations_a: Survival times for group A
            events_a: Event indicators for group A
            durations_b: Survival times for group B
            events_b: Event indicators for group B
            label_a: Label for group A
            label_b: Label for group B
            alpha: Significance level

        Returns:
            Dictionary containing test statistics and interpretation
        """
        results = logrank_test(
            durations_a, durations_b,
            event_observed_A=events_a,
            event_observed_B=events_b
        )

        p_value = results.p_value
        test_statistic = results.test_statistic
        is_significant = p_value < alpha

        interpretation = (
            f"Significant difference between {label_a} and {label_b} "
            f"(p={p_value:.4f} < {alpha})"
            if is_significant else
            f"No significant difference between {label_a} and {label_b} "
            f"(p={p_value:.4f} >= {alpha})"
        )

        return {
            'test_statistic': test_statistic,
            'p_value': p_value,
            'is_significant': is_significant,
            'alpha': alpha,
            'interpretation': interpretation,
            'summary': results.summary
        }

    def perform_multivariate_logrank_test(
        self,
        durations: np.ndarray,
        events: np.ndarray,
        groups: np.ndarray,
        alpha: float = 0.05
    ) -> Dict[str, Union[float, bool, str]]:
        """
        Perform multivariate log-rank test across multiple groups.

        Args:
            durations: Survival times for all samples
            events: Event indicators for all samples
            groups: Group assignments for each sample
            alpha: Significance level

        Returns:
            Dictionary containing test statistics and interpretation
        """
        # Convert to pandas Series for lifelines
        durations_series = pd.Series(durations)
        events_series = pd.Series(events)
        groups_series = pd.Series(groups)

        results = multivariate_logrank_test(
            durations_series,
            groups_series,
            events_series
        )

        p_value = results.p_value
        test_statistic = results.test_statistic
        is_significant = p_value < alpha
        degrees_of_freedom = len(np.unique(groups)) - 1

        interpretation = (
            f"Significant difference among groups "
            f"(p={p_value:.4f} < {alpha}, df={degrees_of_freedom})"
            if is_significant else
            f"No significant difference among groups "
            f"(p={p_value:.4f} >= {alpha}, df={degrees_of_freedom})"
        )

        return {
            'test_statistic': test_statistic,
            'p_value': p_value,
            'degrees_of_freedom': degrees_of_freedom,
            'is_significant': is_significant,
            'alpha': alpha,
            'interpretation': interpretation,
            'summary': results.summary
        }

    def fit_cox_model(
        self,
        df: pd.DataFrame,
        duration_col: str,
        event_col: str,
        covariates: Optional[List[str]] = None,
        show_summary: bool = True
    ) -> CoxPHFitter:
        """
        Fit a Cox Proportional Hazards model.

        Args:
            df: DataFrame containing survival data and covariates
            duration_col: Name of column containing survival times
            event_col: Name of column containing event indicators
            covariates: List of covariate column names (uses all numeric except duration/event if None)
            show_summary: Whether to print model summary

        Returns:
            Fitted CoxPHFitter object
        """
        # Prepare data
        model_data = df[[duration_col, event_col]].copy()

        if covariates is None:
            # Use all numeric columns except duration and event
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            covariates = [c for c in numeric_cols if c not in [duration_col, event_col]]

        for cov in covariates:
            if cov in df.columns:
                model_data[cov] = df[cov]

        # Drop rows with missing values
        model_data = model_data.dropna()

        # Fit model
        self.cox_model.fit(
            model_data,
            duration_col=duration_col,
            event_col=event_col
        )

        if show_summary:
            print(self.cox_model.print_summary())

        return self.cox_model

    def get_hazard_ratios(self) -> pd.DataFrame:
        """
        Extract hazard ratios and confidence intervals from fitted Cox model.

        Returns:
            DataFrame with hazard ratios, confidence intervals, and p-values
        """
        if not hasattr(self.cox_model, 'summary_'):
            raise ValueError("Cox model has not been fitted yet.")

        summary = self.cox_model.summary_
        hr_df = pd.DataFrame({
            'Hazard Ratio': np.exp(summary['coef']),
            '95% CI Lower': np.exp(summary['coef'] - 1.96 * summary['se(coef)']),
            '95% CI Upper': np.exp(summary['coef'] + 1.96 * summary['se(coef)']),
            'p-value': summary['p'],
            'Significant': summary['p'] < 0.05
        })

        return hr_df

    def plot_hazard_ratios(
        self,
        hr_df: Optional[pd.DataFrame] = None,
        figsize: Tuple[int, int] = (8, 6),
        title: str = "Hazard Ratios with 95% Confidence Intervals"
    ) -> plt.Axes:
        """
        Create forest plot of hazard ratios.

        Args:
            hr_df: DataFrame from get_hazard_ratios() (uses fitted model if None)
            figsize: Figure size
            title: Plot title

        Returns:
            matplotlib Axes object
        """
        if hr_df is None:
            hr_df = self.get_hazard_ratios()

        fig, ax = plt.subplots(figsize=figsize)

        y_positions = range(len(hr_df))
        hr = hr_df['Hazard Ratio'].values
        ci_lower = hr_df['95% CI Lower'].values
        ci_upper = hr_df['95% CI Upper'].values

        # Plot hazard ratios
        ax.scatter(hr, y_positions, c='red', s=100, zorder=3)

        # Plot confidence intervals
        ax.hlines(
            y_positions,
            ci_lower,
            ci_upper,
            colors='black',
            linewidth=2,
            zorder=2
        )

        # Add reference line at HR=1
        ax.axvline(x=1, color='gray', linestyle='--', linewidth=1, alpha=0.7)

        # Labels
        ax.set_yticks(y_positions)
        ax.set_yticklabels(hr_df.index, fontsize=10)
        ax.set_xlabel('Hazard Ratio (95% CI)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')

        # Add significance markers
        for i, (hr_val, sig) in enumerate(zip(hr, hr_df['Significant'])):
            marker = '*' if sig else ''
            if marker:
                ax.text(hr_val, i, marker,
                       ha='left' if hr_val > 1 else 'right',
                       va='center', fontsize=14, fontweight='bold')

        plt.tight_layout()
        return ax

    def calculate_survival_statistics(
        self,
        durations: np.ndarray,
        events: np.ndarray,
        time_points: Optional[np.ndarray] = None
    ) -> Dict[str, Union[float, np.ndarray]]:
        """
        Calculate common survival statistics.

        Args:
            durations: Survival times
            events: Event indicators
            time_points: Specific time points for survival probability calculation

        Returns:
            Dictionary of survival statistics
        """
        self.km_model.fit(durations, events)

        n_samples = len(durations)
        n_events = np.sum(events)
        n_censored = n_samples - n_events
        median_survival = self.km_model.median_survival_time_

        stats = {
            'n_samples': n_samples,
            'n_events': n_events,
            'n_censored': n_censored,
            'event_rate': n_events / n_samples,
            'median_survival_time': median_survival
        }

        if time_points is not None:
            surv_probs = []
            for t in time_points:
                surv_probs.append(self.km_model.survival_function_at_times(t).values[0])
            stats['survival_probabilities'] = np.array(surv_probs)
            stats['time_points'] = time_points

        return stats


def compare_survival_by_groups(
    survival_data: pd.DataFrame,
    time_col: str,
    event_col: str,
    group_col: str,
    analyzer: Optional[SurvivalAnalyzer] = None,
    figsize: Tuple[int, int] = (12, 6)
) -> Tuple[plt.Axes, Dict]:
    """
    Complete survival analysis comparison across groups with Kaplan-Meier plot
    and statistical testing.

    Args:
        survival_data: DataFrame with survival information
        time_col: Column name for survival time
        event_col: Column name for event indicator
        group_col: Column name for group assignments
        analyzer: Optional SurvivalAnalyzer instance
        figsize: Figure size

    Returns:
        Tuple of (Axes object, test results dictionary)
    """
    if analyzer is None:
        analyzer = SurvivalAnalyzer(figsize=figsize)

    # Extract data
    durations = survival_data[time_col].values
    events = survival_data[event_col].values
    groups = survival_data[group_col].values
    labels = [f"{group_col}={g}" for g in np.unique(groups)]

    # Create plot
    fig, ax = plt.subplots(figsize=figsize)
    analyzer.plot_kaplan_meier(
        durations=durations,
        event_observed=events,
        labels=labels,
        groups=groups,
        ax=ax,
        title=f"Survival Curves by {group_col}",
        at_risk_counts=False  # Skip at-risk table for cleaner plot
    )

    # Perform statistical test
    test_results = analyzer.perform_multivariate_logrank_test(
        durations=durations,
        events=events,
        groups=groups
    )

    # Add test results to plot
    ax.text(
        0.02, 0.98,
        f"Log-rank test: p={test_results['p_value']:.4f}",
        transform=ax.transAxes,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
        fontsize=10
    )

    plt.tight_layout()
    return ax, test_results
