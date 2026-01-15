# backend/extreme_value.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import minimize
from typing import Tuple, Dict, List, Optional
from typing import Dict, List, Optional

class ExtremeValueAnalyzer:
    """Advanced extreme value analysis with multiple threshold selection methods"""
    
    def __init__(self, series: pd.Series, tail_fraction: float = 0.1,
                 confidence_level: float = 0.95):
        self.series = series.dropna().values
        self.series_sorted = np.sort(self.series)
        self.n = len(self.series)
        self.tail_fraction = tail_fraction
        self.confidence_level = confidence_level
        self.z_alpha = stats.norm.ppf(1 - (1 - confidence_level) / 2)
    
    def calculate_threshold(self, percentile: float) -> float:
        """Calculate threshold at given percentile"""
        return np.percentile(self.series, percentile)
    
    def calculate_hill_estimator(self, threshold: float) -> float:
        """Calculate Hill estimator for extreme value index ξ"""
        exceedances = self.series[self.series > threshold]
        k = len(exceedances)
        
        if k < 2:
            return np.nan
        
        xi = np.mean(np.log(exceedances / threshold))
        return xi
    
    def calculate_hill_confidence(self, threshold: float) -> Tuple[float, float]:
        """Calculate confidence interval for Hill estimator"""
        xi = self.calculate_hill_estimator(threshold)
        exceedances = self.series[self.series > threshold]
        k = len(exceedances)
        
        if k < 2:
            return (np.nan, np.nan)
        
        # Asymptotic normality of Hill estimator
        se = xi / np.sqrt(k)
        ci_lower = xi - self.z_alpha * se
        ci_upper = xi + self.z_alpha * se
        
        return (ci_lower, ci_upper)
    
    def plot_mean_excess_function(self) -> go.Figure:
        """Plot mean excess function with optimal threshold indication"""
        thresholds = []
        mean_excesses = []
        std_excesses = []
        
        # Calculate for range of thresholds
        n_points = min(100, self.n // 10)
        threshold_candidates = np.percentile(
            self.series_sorted,
            np.linspace(10, 99, n_points)
        )
        
        for threshold in threshold_candidates:
            exceedances = self.series[self.series > threshold] - threshold
            if len(exceedances) > 0:
                thresholds.append(threshold)
                mean_excesses.append(np.mean(exceedances))
                std_excesses.append(np.std(exceedances))
        
        thresholds = np.array(thresholds)
        mean_excesses = np.array(mean_excesses)
        std_excesses = np.array(std_excesses)
        
        fig = go.Figure()
        
        # Mean excess line
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=mean_excesses,
                mode='lines+markers',
                name='Mean Excess',
                line=dict(color='blue', width=2),
                marker=dict(size=6)
            )
        )
        
        # Confidence bands
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=mean_excesses + 2*std_excesses/np.sqrt(np.arange(1, len(mean_excesses)+1)),
                mode='lines',
                name='+2 SE',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                showlegend=False
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=mean_excesses - 2*std_excesses/np.sqrt(np.arange(1, len(mean_excesses)+1)),
                mode='lines',
                name='-2 SE',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                fillcolor='rgba(128, 128, 128, 0.1)',
                fill='tonexty',
                showlegend=False
            )
        )
        
        # Find region where mean excess is approximately linear
        # (indicating GPD threshold)
        if len(mean_excesses) > 10:
            # Simple linearity detection
            window = len(mean_excesses) // 5
            best_region = None
            best_r2 = -1
            
            for i in range(len(mean_excesses) - window):
                x = thresholds[i:i+window]
                y = mean_excesses[i:i+window]
                
                if len(x) > 2:
                    # Fit linear model
                    A = np.vstack([x, np.ones(len(x))]).T
                    m, c = np.linalg.lstsq(A, y, rcond=None)[0]
                    y_pred = m*x + c
                    ss_res = np.sum((y - y_pred)**2)
                    ss_tot = np.sum((y - np.mean(y))**2)
                    
                    if ss_tot > 0:
                        r2 = 1 - (ss_res / ss_tot)
                        
                        if r2 > best_r2 and m > 0:  # Positive slope for GPD
                            best_r2 = r2
                            best_region = (i, i+window, m, c)
            
            if best_region is not None:
                i, j, m, c = best_region
                optimal_threshold = thresholds[i]
                
                # Highlight optimal region
                fig.add_vrect(
                    x0=thresholds[i], x1=thresholds[j-1],
                    fillcolor="rgba(255, 165, 0, 0.2)",
                    layer="below",
                    line_width=0,
                    annotation_text=f"Optimal Region (R²={best_r2:.3f})",
                    annotation_position="top right"
                )
                
                # Add optimal threshold line
                fig.add_vline(
                    x=optimal_threshold,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Threshold: {optimal_threshold:.4f}",
                    annotation_position="top left"
                )
        
        fig.update_layout(
            title='Mean Excess Function (Threshold Selection)',
            xaxis_title='Threshold u',
            yaxis_title='Mean Excess e(u)',
            template='plotly_white',
            hovermode='x unified',
            showlegend=True
        )
        
        return fig
    
    def plot_hill_estimator(self) -> go.Figure:
        """Plot Hill estimator as function of threshold"""
        k_values = np.arange(5, min(1000, self.n // 2))
        thresholds = self.series_sorted[-k_values]
        hill_estimates = []
        hill_ci_lower = []
        hill_ci_upper = []
        
        for k in k_values:
            threshold = self.series_sorted[-k]
            exceedances = self.series_sorted[-k:]
            xi = np.mean(np.log(exceedances / threshold))
            hill_estimates.append(xi)
            
            # Confidence interval
            if k > 1:
                se = xi / np.sqrt(k)
                hill_ci_lower.append(xi - self.z_alpha * se)
                hill_ci_upper.append(xi + self.z_alpha * se)
            else:
                hill_ci_lower.append(np.nan)
                hill_ci_upper.append(np.nan)
        
        fig = go.Figure()
        
        # Hill estimator line
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=hill_estimates,
                mode='lines',
                name='Hill Estimator',
                line=dict(color='blue', width=2)
            )
        )
        
        # Confidence bands
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=hill_ci_upper,
                mode='lines',
                name='95% CI',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                showlegend=False
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=hill_ci_lower,
                mode='lines',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                fillcolor='rgba(128, 128, 128, 0.1)',
                fill='tonexty',
                showlegend=False
            )
        )
        
        # Add stabilization region indicator
        if len(hill_estimates) > 20:
            # Find region where Hill estimator stabilizes
            window = len(hill_estimates) // 10
            min_std = np.inf
            optimal_idx = -1
            
            for i in range(len(hill_estimates) - window):
                window_std = np.std(hill_estimates[i:i+window])
                if window_std < min_std:
                    min_std = window_std
                    optimal_idx = i
            
            if optimal_idx >= 0:
                optimal_threshold = thresholds[optimal_idx]
                
                fig.add_vrect(
                    x0=thresholds[optimal_idx],
                    x1=thresholds[optimal_idx + window - 1],
                    fillcolor="rgba(0, 255, 0, 0.2)",
                    layer="below",
                    line_width=0,
                    annotation_text=f"Stable Region (σ={min_std:.4f})",
                    annotation_position="top right"
                )
                
                fig.add_vline(
                    x=optimal_threshold,
                    line_dash="dash",
                    line_color="green",
                    annotation_text=f"Threshold: {optimal_threshold:.4f}",
                    annotation_position="top left"
                )
        
        fig.update_layout(
            title='Hill Plot (Threshold Selection)',
            xaxis_title='Threshold u',
            yaxis_title='Hill Estimator ξ',
            template='plotly_white',
            hovermode='x unified',
            showlegend=True
        )
        
        return fig
    
    def plot_parameter_stability(self) -> go.Figure:
        """Plot parameter stability for GPD fitting"""
        k_values = np.arange(10, min(500, self.n // 3))
        thresholds = self.series_sorted[-k_values]
        
        xi_estimates = []
        sigma_estimates = []
        
        for k in k_values:
            threshold = self.series_sorted[-k]
            exceedances = self.series_sorted[-k:] - threshold
            
            # Method of moments estimates for GPD
            if len(exceedances) > 2:
                mean_exceed = np.mean(exceedances)
                var_exceed = np.var(exceedances)
                
                if var_exceed > 0:
                    xi_hat = 0.5 * (mean_exceed**2 / var_exceed + 1)
                    sigma_hat = 0.5 * mean_exceed * (mean_exceed**2 / var_exceed + 1)
                    
                    xi_estimates.append(xi_hat)
                    sigma_estimates.append(sigma_hat)
                else:
                    xi_estimates.append(np.nan)
                    sigma_estimates.append(np.nan)
            else:
                xi_estimates.append(np.nan)
                sigma_estimates.append(np.nan)
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Shape Parameter (ξ) Stability',
                          'Scale Parameter (σ) Stability'),
            vertical_spacing=0.15
        )
        
        # ξ stability plot
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=xi_estimates,
                mode='lines+markers',
                name='ξ estimate',
                line=dict(color='blue', width=2),
                marker=dict(size=4)
            ),
            row=1, col=1
        )
        
        # σ stability plot
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=sigma_estimates,
                mode='lines+markers',
                name='σ estimate',
                line=dict(color='green', width=2),
                marker=dict(size=4)
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            height=600,
            template='plotly_white',
            showlegend=False
        )
        
        fig.update_xaxes(title_text='Threshold u', row=2, col=1)
        fig.update_yaxes(title_text='ξ estimate', row=1, col=1)
        fig.update_yaxes(title_text='σ estimate', row=2, col=1)
        
        return fig
    
    def plot_threshold_selection(self) -> go.Figure:
        """Interactive threshold selection plot"""
        percentiles = np.linspace(90, 99.9, 20)
        thresholds = np.percentile(self.series, percentiles)
        
        n_exceedances = []
        hill_estimates = []
        
        for threshold in thresholds:
            exceedances = self.series[self.series > threshold]
            n_exceedances.append(len(exceedances))
            
            if len(exceedances) > 1:
                hill_estimates.append(np.mean(np.log(exceedances / threshold)))
            else:
                hill_estimates.append(np.nan)
        
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Threshold vs Percentile',
                          'Number of Exceedances',
                          'Hill Estimator'),
            vertical_spacing=0.1
        )
        
        # Threshold vs percentile
        fig.add_trace(
            go.Scatter(
                x=percentiles,
                y=thresholds,
                mode='lines+markers',
                name='Threshold',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Number of exceedances
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=n_exceedances,
                mode='lines+markers',
                name='Exceedances',
                line=dict(color='red', width=2)
            ),
            row=2, col=1
        )
        
        # Hill estimator
        fig.add_trace(
            go.Scatter(
                x=thresholds,
                y=hill_estimates,
                mode='lines+markers',
                name='Hill ξ',
                line=dict(color='green', width=2)
            ),
            row=3, col=1
        )
        
        fig.update_layout(
            height=800,
            template='plotly_white',
            showlegend=False,
            hovermode='x unified'
        )
        
        fig.update_xaxes(title_text='Percentile', row=1, col=1)
        fig.update_xaxes(title_text='Threshold', row=2, col=1)
        fig.update_xaxes(title_text='Threshold', row=3, col=1)
        fig.update_yaxes(title_text='Threshold Value', row=1, col=1)
        fig.update_yaxes(title_text='Number', row=2, col=1)
        fig.update_yaxes(title_text='Hill ξ', row=3, col=1)
        
        return fig
    
    def estimate_optimal_threshold(self, method: str = "mean_excess") -> float:
        """Estimate optimal threshold using specified method"""
        if method == "mean_excess":
            # Use mean excess function linearity
            n_points = 50
            percentiles = np.linspace(50, 99, n_points)
            thresholds = np.percentile(self.series, percentiles)
            
            me_values = []
            for threshold in thresholds:
                exceedances = self.series[self.series > threshold] - threshold
                if len(exceedances) > 0:
                    me_values.append(np.mean(exceedances))
                else:
                    me_values.append(0)
            
            # Find region with most stable slope
            window = n_points // 5
            min_variance = np.inf
            optimal_idx = -1
            
            for i in range(len(me_values) - window):
                window_data = me_values[i:i+window]
                if len(window_data) > 1:
                    variance = np.var(window_data)
                    if variance < min_variance and np.mean(window_data) > 0:
                        min_variance = variance
                        optimal_idx = i
            
            if optimal_idx >= 0:
                return thresholds[optimal_idx + window // 2]
        
        elif method == "hill":
            # Use Hill estimator stability
            k_values = np.arange(10, min(200, self.n // 3))
            thresholds = self.series_sorted[-k_values]
            
            hill_values = []
            for k in k_values:
                threshold = self.series_sorted[-k]
                exceedances = self.series_sorted[-k:]
                if len(exceedances) > 1:
                    hill_values.append(np.mean(np.log(exceedances / threshold)))
                else:
                    hill_values.append(np.nan)
            
            # Find most stable region
            window = len(hill_values) // 10
            min_std = np.inf
            optimal_idx = -1
            
            for i in range(len(hill_values) - window):
                window_data = hill_values[i:i+window]
                if len(window_data[~np.isnan(window_data)]) > 2:
                    std = np.nanstd(window_data)
                    if std < min_std:
                        min_std = std
                        optimal_idx = i
            
            if optimal_idx >= 0:
                return thresholds[optimal_idx + window // 2]
        
        # Default: 95th percentile
        return np.percentile(self.series, 95)
    
    def get_threshold_diagnostics(self, threshold: float) -> Dict:
        """Get comprehensive diagnostics for a given threshold"""
        exceedances = self.series[self.series > threshold]
        n_exceed = len(exceedances)
        
        diagnostics = {
            'threshold': threshold,
            'n_exceedances': n_exceed,
            'exceedance_proportion': n_exceed / self.n,
            'mean_excess': np.mean(exceedances - threshold) if n_exceed > 0 else 0,
            'std_excess': np.std(exceedances - threshold) if n_exceed > 1 else 0,
            'min_exceedance': np.min(exceedances) if n_exceed > 0 else np.nan,
            'max_exceedance': np.max(exceedances) if n_exceed > 0 else np.nan,
            'hill_estimator': self.calculate_hill_estimator(threshold),
            'is_adequate': n_exceed >= 30  # Rule of thumb for GPD fitting
        }
        
        return diagnostics