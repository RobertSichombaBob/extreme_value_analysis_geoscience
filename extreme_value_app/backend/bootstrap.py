# backend/bootstrap.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats, optimize
from scipy.stats import genpareto
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

class BootstrapAnalyzer:
    """Advanced bootstrap analysis for uncertainty quantification"""
    
    def __init__(self, series: pd.Series, threshold: float,
                 n_iterations: int = 1000, confidence_level: float = 0.95):
        self.series = series.dropna().values
        self.threshold = threshold
        self.n_iterations = n_iterations
        self.confidence_level = confidence_level
        self.z_alpha = stats.norm.ppf(1 - (1 - confidence_level) / 2)
        self.bootstrap_results = None
    
    def bootstrap_hill_estimator(self) -> np.ndarray:
        """Bootstrap Hill estimator for extreme value index ξ"""
        exceedances = self.series[self.series > self.threshold]
        n_exceed = len(exceedances)
        
        if n_exceed < 10:
            raise ValueError(f"Insufficient exceedances for bootstrap: {n_exceed} (need at least 10)")
        
        xi_bootstrap = np.zeros(self.n_iterations)
        
        for i in range(self.n_iterations):
            # Resample exceedances with replacement
            sample = np.random.choice(exceedances, size=n_exceed, replace=True)
            xi_bootstrap[i] = np.mean(np.log(sample / self.threshold))
        
        return xi_bootstrap
    
    def bootstrap_gpd_parameters(self) -> Dict[str, np.ndarray]:
        """Bootstrap GPD parameters using multiple estimation methods"""
        exceedances = self.series[self.series > self.threshold] - self.threshold
        n_exceed = len(exceedances)
        
        if n_exceed < 10:
            raise ValueError(f"Insufficient exceedances for GPD bootstrap: {n_exceed} (need at least 10)")
        
        xi_bootstrap = []
        sigma_bootstrap = []
        
        for _ in range(self.n_iterations):
            # Resample exceedances with replacement
            sample = np.random.choice(exceedances, size=n_exceed, replace=True)
            
            try:
                # Try MLE first
                result = self._fit_gpd_mle(sample)
                if result['success']:
                    xi_bootstrap.append(result['xi'])
                    sigma_bootstrap.append(result['sigma'])
                else:
                    # Fall back to method of moments
                    result = self._fit_gpd_moments(sample)
                    if result['success']:
                        xi_bootstrap.append(result['xi'])
                        sigma_bootstrap.append(result['sigma'])
            except:
                continue
        
        return {
            'xi': np.array(xi_bootstrap),
            'sigma': np.array(sigma_bootstrap)
        }
    
    def _fit_gpd_mle(self, exceedances: np.ndarray) -> Dict:
        """Fit GPD using Maximum Likelihood Estimation"""
        n = len(exceedances)
        
        def neg_log_likelihood(params):
            xi, sigma = params
            if sigma <= 0:
                return np.inf
            
            if abs(xi) < 1e-8:  # Exponential case
                ll = -n * np.log(sigma) - np.sum(exceedances) / sigma
            else:
                # Check support condition
                if xi > 0:
                    if np.any(exceedances <= -sigma/xi):
                        return np.inf
                elif xi < 0:
                    if np.any(exceedances >= -sigma/xi):
                        return np.inf
                
                ll = -n * np.log(sigma) - (1/xi + 1) * np.sum(np.log(1 + xi * exceedances / sigma))
            
            return -ll
        
        # Initial guess using method of moments
        mean_exceed = np.mean(exceedances)
        var_exceed = np.var(exceedances)
        
        if var_exceed > 0:
            xi0 = 0.5 * (mean_exceed**2 / var_exceed - 1)
            sigma0 = 0.5 * mean_exceed * (mean_exceed**2 / var_exceed + 1)
        else:
            xi0 = 0.1
            sigma0 = mean_exceed
        
        # Ensure valid initial parameters
        if sigma0 <= 0:
            sigma0 = mean_exceed
        
        # Bounds
        bounds = [(-0.5, 1), (1e-10, None)]
        
        # Optimization
        result = optimize.minimize(
            neg_log_likelihood,
            [xi0, sigma0],
            bounds=bounds,
            method='L-BFGS-B'
        )
        
        if result.success:
            xi_hat, sigma_hat = result.x
            return {
                'success': True,
                'xi': xi_hat,
                'sigma': sigma_hat
            }
        else:
            return {'success': False}
    
    def _fit_gpd_moments(self, exceedances: np.ndarray) -> Dict:
        """Fit GPD using Method of Moments"""
        n = len(exceedances)
        
        mean_exceed = np.mean(exceedances)
        var_exceed = np.var(exceedances)
        
        if var_exceed > 0:
            xi_hat = 0.5 * (mean_exceed**2 / var_exceed - 1)
            sigma_hat = 0.5 * mean_exceed * (mean_exceed**2 / var_exceed + 1)
            
            # Ensure parameters are valid
            if sigma_hat > 0 and xi_hat > -0.5:
                return {
                    'success': True,
                    'xi': xi_hat,
                    'sigma': sigma_hat
                }
        
        return {'success': False}
    
    def bootstrap_return_levels(self, return_periods: np.ndarray) -> Dict:
        """Bootstrap return levels with confidence intervals"""
        exceedances = self.series[self.series > self.threshold] - self.threshold
        n_exceed = len(exceedances)
        n_total = len(self.series)
        
        if n_exceed < 10:
            raise ValueError(f"Insufficient exceedances for bootstrap: {n_exceed} (need at least 10)")
        
        bootstrap_rls = {T: [] for T in return_periods}
        
        for _ in range(self.n_iterations):
            # Resample exceedances with replacement
            sample = np.random.choice(exceedances, size=n_exceed, replace=True)
            
            # Fit GPD to bootstrap sample
            try:
                result = self._fit_gpd_mle(sample)
                if not result['success']:
                    result = self._fit_gpd_moments(sample)
                
                if result['success']:
                    xi = result['xi']
                    sigma = result['sigma']
                    
                    for T in return_periods:
                        # Probability of exceedance
                        p = 1 / T
                        p_threshold = n_exceed / n_total
                        p_cond = p / p_threshold
                        
                        # Calculate return level
                        if abs(xi) < 1e-8:
                            y_T = -sigma * np.log(p_cond)
                        else:
                            y_T = sigma / xi * (p_cond**(-xi) - 1)
                        
                        return_level = self.threshold + y_T
                        bootstrap_rls[T].append(return_level)
            except:
                continue
        
        # Calculate statistics
        return_level_stats = {}
        for T in return_periods:
            if len(bootstrap_rls[T]) > 0:
                stats_dict = {
                    'mean': np.mean(bootstrap_rls[T]),
                    'median': np.median(bootstrap_rls[T]),
                    'std': np.std(bootstrap_rls[T]),
                    '2.5%': np.percentile(bootstrap_rls[T], 2.5),
                    '97.5%': np.percentile(bootstrap_rls[T], 97.5),
                    'samples': bootstrap_rls[T]
                }
                return_level_stats[T] = stats_dict
        
        return return_level_stats
    
    def run_full_analysis(self) -> Dict:
        """Run complete bootstrap analysis"""
        print(f"Running bootstrap analysis with {self.n_iterations} iterations...")
        
        # Bootstrap Hill estimator
        xi_bootstrap = self.bootstrap_hill_estimator()
        
        # Bootstrap GPD parameters
        gpd_bootstrap = self.bootstrap_gpd_parameters()
        
        # Calculate statistics
        alpha = 1 - self.confidence_level
        
        # Basic Hill estimator from original data
        exceedances = self.series[self.series > self.threshold]
        original_hill = np.mean(np.log(exceedances / self.threshold)) if len(exceedances) > 0 else np.nan
        
        results = {
            'xi_bootstrap': xi_bootstrap,
            'gpd_bootstrap': gpd_bootstrap,
            'xi_mean': np.mean(xi_bootstrap),
            'xi_median': np.median(xi_bootstrap),
            'xi_std': np.std(xi_bootstrap),
            'xi_bias': np.mean(xi_bootstrap) - original_hill,
            'xi_skewness': stats.skew(xi_bootstrap),
            'xi_kurtosis': stats.kurtosis(xi_bootstrap),
            'xi_confidence_interval': (
                np.percentile(xi_bootstrap, 100 * alpha/2),
                np.percentile(xi_bootstrap, 100 * (1 - alpha/2))
            ),
            'gpd_xi_mean': np.mean(gpd_bootstrap['xi']),
            'gpd_sigma_mean': np.mean(gpd_bootstrap['sigma']),
            'gpd_xi_std': np.std(gpd_bootstrap['xi']),
            'gpd_sigma_std': np.std(gpd_bootstrap['sigma']),
            'gpd_xi_ci': (
                np.percentile(gpd_bootstrap['xi'], 100 * alpha/2),
                np.percentile(gpd_bootstrap['xi'], 100 * (1 - alpha/2))
            ),
            'gpd_sigma_ci': (
                np.percentile(gpd_bootstrap['sigma'], 100 * alpha/2),
                np.percentile(gpd_bootstrap['sigma'], 100 * (1 - alpha/2))
            ),
            'n_iterations': self.n_iterations,
            'n_exceedances': len(self.series[self.series > self.threshold]),
            'bias_corrected_xi': 2 * original_hill - np.mean(xi_bootstrap)  # Bias correction
        }
        
        self.bootstrap_results = results
        return results
    
    def plot_xi_distribution(self) -> go.Figure:
        """Plot distribution of bootstrap ξ estimates"""
        if self.bootstrap_results is None:
            self.run_full_analysis()
        
        xi_bootstrap = self.bootstrap_results['xi_bootstrap']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Bootstrap Distribution of ξ', 'QQ Plot vs Normal',
                          'Cumulative Distribution', 'Running Statistics'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        # Histogram with KDE
        fig.add_trace(
            go.Histogram(
                x=xi_bootstrap,
                name='Bootstrap ξ',
                nbinsx=50,
                histnorm='probability density',
                marker_color='#1f77b4',
                opacity=0.7,
                showlegend=True
            ),
            row=1, col=1
        )
        
        # Add KDE
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(xi_bootstrap)
        x_vals = np.linspace(np.min(xi_bootstrap), np.max(xi_bootstrap), 1000)
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=kde(x_vals),
                name='KDE',
                line=dict(color='red', width=2),
                showlegend=True
            ),
            row=1, col=1
        )
        
        # Add confidence intervals
        ci = self.bootstrap_results['xi_confidence_interval']
        mean_xi = self.bootstrap_results['xi_mean']
        
        fig.add_vline(
            x=mean_xi,
            line_dash="dash",
            line_color="green",
            annotation_text=f"Mean: {mean_xi:.4f}",
            annotation_position="top right",
            row=1, col=1
        )
        
        fig.add_vrect(
            x0=ci[0], x1=ci[1],
            fillcolor="rgba(255, 165, 0, 0.2)",
            layer="below",
            line_width=0,
            annotation_text=f"{int(self.confidence_level*100)}% CI",
            annotation_position="top left",
            row=1, col=1
        )
        
        # QQ plot against normal distribution
        sorted_xi = np.sort(xi_bootstrap)
        n = len(sorted_xi)
        normal_quantiles = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
        
        fig.add_trace(
            go.Scatter(
                x=normal_quantiles,
                y=sorted_xi,
                mode='markers',
                name='QQ Plot',
                marker=dict(color='blue', size=6),
                showlegend=True
            ),
            row=1, col=2
        )
        
        # Add diagonal line
        min_val = min(normal_quantiles.min(), sorted_xi.min())
        max_val = max(normal_quantiles.max(), sorted_xi.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Normal',
                line=dict(color='red', width=2, dash='dash'),
                showlegend=True
            ),
            row=1, col=2
        )
        
        # Cumulative distribution
        sorted_xi_cdf = np.sort(xi_bootstrap)
        ecdf = np.arange(1, n + 1) / n
        
        fig.add_trace(
            go.Scatter(
                x=sorted_xi_cdf,
                y=ecdf,
                mode='lines',
                name='ECDF',
                line=dict(color='green', width=2),
                showlegend=True
            ),
            row=2, col=1
        )
        
        # Add confidence band (Dvoretzky-Kiefer-Wolfowitz inequality)
        epsilon = np.sqrt(np.log(2/0.05) / (2 * n))
        fig.add_trace(
            go.Scatter(
                x=sorted_xi_cdf,
                y=np.minimum(ecdf + epsilon, 1),
                mode='lines',
                name='95% Confidence Band',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=sorted_xi_cdf,
                y=np.maximum(ecdf - epsilon, 0),
                mode='lines',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                fillcolor='rgba(128, 128, 128, 0.2)',
                fill='tonexty',
                showlegend=False
            ),
            row=2, col=1
        )
        
        # Running statistics
        running_means = np.cumsum(xi_bootstrap) / np.arange(1, len(xi_bootstrap) + 1)
        running_stds = [np.std(xi_bootstrap[:i+1]) for i in range(len(xi_bootstrap))]
        
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(xi_bootstrap)),
                y=running_means,
                mode='lines',
                name='Running Mean',
                line=dict(color='blue', width=2),
                showlegend=True
            ),
            row=2, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(xi_bootstrap)),
                y=running_stds,
                mode='lines',
                name='Running Std',
                line=dict(color='orange', width=2),
                showlegend=True
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            template='plotly_white',
            showlegend=True,
            title_text=f'Bootstrap Analysis of ξ (n={self.n_iterations})'
        )
        
        fig.update_xaxes(title_text='ξ', row=1, col=1)
        fig.update_yaxes(title_text='Density', row=1, col=1)
        fig.update_xaxes(title_text='Normal Quantiles', row=1, col=2)
        fig.update_yaxes(title_text='Bootstrap Quantiles', row=1, col=2)
        fig.update_xaxes(title_text='ξ', row=2, col=1)
        fig.update_yaxes(title_text='Cumulative Probability', row=2, col=1)
        fig.update_xaxes(title_text='Iteration', row=2, col=2)
        fig.update_yaxes(title_text='Value', row=2, col=2)
        
        return fig
    
    def plot_parameter_joint_distribution(self) -> go.Figure:
        """Plot joint distribution of GPD parameters"""
        if self.bootstrap_results is None:
            self.run_full_analysis()
        
        gpd_bootstrap = self.bootstrap_results['gpd_bootstrap']
        xi_samples = gpd_bootstrap['xi']
        sigma_samples = gpd_bootstrap['sigma']
        
        if len(xi_samples) == 0 or len(sigma_samples) == 0:
            fig = go.Figure()
            fig.add_annotation(
                text="No valid bootstrap samples available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Parameter Scatter Plot', 'ξ Marginal Distribution',
                          'σ Marginal Distribution', 'Parameter Correlation'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        # Scatter plot of ξ vs σ
        fig.add_trace(
            go.Scatter(
                x=xi_samples,
                y=sigma_samples,
                mode='markers',
                name='Bootstrap Samples',
                marker=dict(
                    color=xi_samples,
                    colorscale='Viridis',
                    size=6,
                    opacity=0.6,
                    showscale=True,
                    colorbar=dict(title="ξ", x=0.45, y=0.5)
                ),
                hovertemplate='ξ: %{x:.4f}<br>σ: %{y:.4f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add mean point
        mean_xi = np.mean(xi_samples)
        mean_sigma = np.mean(sigma_samples)
        
        fig.add_trace(
            go.Scatter(
                x=[mean_xi],
                y=[mean_sigma],
                mode='markers',
                name='Mean',
                marker=dict(
                    color='red',
                    size=12,
                    symbol='diamond'
                ),
                hovertemplate='Mean ξ: %{x:.4f}<br>Mean σ: %{y:.4f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add confidence ellipse
        if len(xi_samples) > 10:
            from scipy.stats import chi2
            
            # Calculate covariance matrix
            data = np.column_stack([xi_samples, sigma_samples])
            cov = np.cov(data.T)
            
            if np.linalg.matrix_rank(cov) == 2:
                # Eigen decomposition
                eigenvalues, eigenvectors = np.linalg.eig(cov)
                angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
                
                # Chi-squared critical value for 95% confidence
                chi2_val = np.sqrt(chi2.ppf(0.95, 2))
                
                # Generate ellipse
                t = np.linspace(0, 2*np.pi, 100)
                ellipse = np.array([chi2_val * np.sqrt(eigenvalues[0]) * np.cos(t),
                                   chi2_val * np.sqrt(eigenvalues[1]) * np.sin(t)])
                ellipse = eigenvectors.dot(ellipse)
                ellipse += np.array([[mean_xi], [mean_sigma]])
                
                fig.add_trace(
                    go.Scatter(
                        x=ellipse[0, :],
                        y=ellipse[1, :],
                        mode='lines',
                        name='95% Confidence Region',
                        line=dict(color='red', width=2),
                        fill='toself',
                        fillcolor='rgba(255, 0, 0, 0.1)',
                        showlegend=True
                    ),
                    row=1, col=1
                )
        
        # ξ marginal distribution
        fig.add_trace(
            go.Histogram(
                x=xi_samples,
                name='ξ Distribution',
                nbinsx=30,
                histnorm='probability density',
                marker_color='lightblue',
                opacity=0.7,
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Add KDE for ξ
        kde_xi = gaussian_kde(xi_samples)
        x_vals_xi = np.linspace(np.min(xi_samples), np.max(xi_samples), 1000)
        fig.add_trace(
            go.Scatter(
                x=x_vals_xi,
                y=kde_xi(x_vals_xi),
                name='ξ KDE',
                line=dict(color='blue', width=2),
                showlegend=False
            ),
            row=1, col=2
        )
        
        # σ marginal distribution
        fig.add_trace(
            go.Histogram(
                x=sigma_samples,
                name='σ Distribution',
                nbinsx=30,
                histnorm='probability density',
                marker_color='lightgreen',
                opacity=0.7,
                showlegend=False
            ),
            row=2, col=1
        )
        
        # Add KDE for σ
        kde_sigma = gaussian_kde(sigma_samples)
        x_vals_sigma = np.linspace(np.min(sigma_samples), np.max(sigma_samples), 1000)
        fig.add_trace(
            go.Scatter(
                x=x_vals_sigma,
                y=kde_sigma(x_vals_sigma),
                name='σ KDE',
                line=dict(color='green', width=2),
                showlegend=False
            ),
            row=2, col=1
        )
        
        # Parameter correlation plot (lag plot)
        if len(xi_samples) > 1:
            fig.add_trace(
                go.Scatter(
                    x=xi_samples[:-1],
                    y=xi_samples[1:],
                    mode='markers',
                    name='ξ Autocorrelation',
                    marker=dict(color='purple', size=6, opacity=0.6),
                    showlegend=False
                ),
                row=2, col=2
            )
            
            # Add correlation line
            if len(xi_samples) > 2:
                slope, intercept = np.polyfit(xi_samples[:-1], xi_samples[1:], 1)
                x_fit = np.array([np.min(xi_samples), np.max(xi_samples)])
                y_fit = slope * x_fit + intercept
                
                fig.add_trace(
                    go.Scatter(
                        x=x_fit,
                        y=y_fit,
                        mode='lines',
                        name=f'Corr: {slope:.3f}',
                        line=dict(color='red', width=2, dash='dash'),
                        showlegend=True
                    ),
                    row=2, col=2
                )
        
        fig.update_layout(
            height=800,
            template='plotly_white',
            showlegend=True,
            title_text='Joint Distribution of GPD Parameters'
        )
        
        fig.update_xaxes(title_text='ξ', row=1, col=1)
        fig.update_yaxes(title_text='σ', row=1, col=1)
        fig.update_xaxes(title_text='ξ', row=1, col=2)
        fig.update_yaxes(title_text='Density', row=1, col=2)
        fig.update_xaxes(title_text='σ', row=2, col=1)
        fig.update_yaxes(title_text='Density', row=2, col=1)
        fig.update_xaxes(title_text='ξ(t)', row=2, col=2)
        fig.update_yaxes(title_text='ξ(t+1)', row=2, col=2)
        
        return fig
    
    def plot_convergence_diagnostics(self) -> go.Figure:
        """Plot bootstrap convergence diagnostics"""
        if self.bootstrap_results is None:
            self.run_full_analysis()
        
        xi_bootstrap = self.bootstrap_results['xi_bootstrap']
        
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Running Mean', 'Running Standard Error',
                          'Relative Error', 'Batch Means',
                          'Autocorrelation', 'Distribution Comparison'),
            vertical_spacing=0.12,
            horizontal_spacing=0.1
        )
        
        # Running mean
        running_means = np.cumsum(xi_bootstrap) / np.arange(1, len(xi_bootstrap) + 1)
        final_mean = running_means[-1]
        
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(xi_bootstrap)),
                y=running_means,
                mode='lines',
                name='Running Mean',
                line=dict(color='blue', width=2),
                showlegend=False
            ),
            row=1, col=1
        )
        
        fig.add_hline(
            y=final_mean,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Final: {final_mean:.4f}",
            annotation_position="bottom right",
            row=1, col=1
        )
        
        # Running standard error
        running_stds = [np.std(xi_bootstrap[:i+1]) / np.sqrt(i+1) for i in range(len(xi_bootstrap))]
        
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(xi_bootstrap)),
                y=running_stds,
                mode='lines',
                name='Running SE',
                line=dict(color='green', width=2),
                showlegend=False
            ),
            row=1, col=2
        )
        
        # Relative error (standard error / mean)
        relative_error = running_stds / np.abs(running_means)
        
        fig.add_trace(
            go.Scatter(
                x=np.arange(len(xi_bootstrap)),
                y=relative_error,
                mode='lines',
                name='Relative Error',
                line=dict(color='orange', width=2),
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.add_hline(
            y=0.05,
            line_dash="dash",
            line_color="red",
            annotation_text="5% threshold",
            annotation_position="top right",
            row=2, col=1
        )
        
        # Batch means for convergence diagnosis
        n_batches = 20
        batch_size = len(xi_bootstrap) // n_batches
        batch_means = [np.mean(xi_bootstrap[i*batch_size:(i+1)*batch_size]) 
                      for i in range(n_batches)]
        batch_stds = [np.std(xi_bootstrap[i*batch_size:(i+1)*batch_size]) 
                     for i in range(n_batches)]
        
        fig.add_trace(
            go.Scatter(
                x=np.arange(n_batches),
                y=batch_means,
                mode='lines+markers',
                name='Batch Means',
                line=dict(color='purple', width=2),
                marker=dict(size=8),
                error_y=dict(
                    type='data',
                    array=batch_stds,
                    visible=True,
                    thickness=1.5,
                    width=3
                ),
                showlegend=False
            ),
            row=2, col=2
        )
        
        # Autocorrelation function
        from statsmodels.tsa.stattools import acf
        max_lags = min(50, len(xi_bootstrap) // 4)
        acf_vals = acf(xi_bootstrap, nlags=max_lags, fft=True)
        
        fig.add_trace(
            go.Bar(
                x=np.arange(len(acf_vals)),
                y=acf_vals,
                name='ACF',
                marker_color='#ff7f0e',
                showlegend=False
            ),
            row=3, col=1
        )
        
        # Add confidence bands for ACF
        conf_int = 1.96 / np.sqrt(len(xi_bootstrap))
        fig.add_hline(
            y=conf_int,
            line_dash="dash",
            line_color="red",
            row=3, col=1
        )
        
        fig.add_hline(
            y=-conf_int,
            line_dash="dash",
            line_color="red",
            row=3, col=1
        )
        
        # Distribution comparison (QQ plot of batch means vs normal)
        fig.add_trace(
            go.Scatter(
                x=np.sort(batch_means),
                y=np.sort(np.random.normal(np.mean(batch_means), np.std(batch_means), len(batch_means))),
                mode='markers',
                name='Batch Means QQ',
                marker=dict(color='brown', size=8),
                showlegend=False
            ),
            row=3, col=2
        )
        
        # Add diagonal line
        batch_min = min(batch_means)
        batch_max = max(batch_means)
        fig.add_trace(
            go.Scatter(
                x=[batch_min, batch_max],
                y=[batch_min, batch_max],
                mode='lines',
                name='Diagonal',
                line=dict(color='red', width=2, dash='dash'),
                showlegend=False
            ),
            row=3, col=2
        )
        
        # Calculate convergence statistics
        convergence_stats = {
            'relative_error_final': relative_error[-1],
            'mean_converged': relative_error[-1] < 0.05,
            'batch_means_variance_ratio': np.var(batch_means) / (np.var(xi_bootstrap) / n_batches),
            'autocorrelation_lag1': acf_vals[1] if len(acf_vals) > 1 else 0
        }
        
        # Add convergence status annotation
        convergence_text = "✓ Converged" if convergence_stats['mean_converged'] else "⚠️ Not Converged"
        
        fig.add_annotation(
            x=0.5, y=1.05,
            xref="paper", yref="paper",
            text=f"Convergence Status: {convergence_text}",
            showarrow=False,
            font=dict(size=14, color="green" if convergence_stats['mean_converged'] else "orange")
        )
        
        fig.update_layout(
            height=1000,
            template='plotly_white',
            title_text=f'Bootstrap Convergence Diagnostics (n={self.n_iterations})'
        )
        
        fig.update_xaxes(title_text='Iteration', row=1, col=1)
        fig.update_xaxes(title_text='Iteration', row=1, col=2)
        fig.update_xaxes(title_text='Iteration', row=2, col=1)
        fig.update_xaxes(title_text='Batch Number', row=2, col=2)
        fig.update_xaxes(title_text='Lag', row=3, col=1)
        fig.update_xaxes(title_text='Batch Means', row=3, col=2)
        
        fig.update_yaxes(title_text='Mean', row=1, col=1)
        fig.update_yaxes(title_text='Standard Error', row=1, col=2)
        fig.update_yaxes(title_text='Relative Error', row=2, col=1)
        fig.update_yaxes(title_text='Batch Mean ± Std', row=2, col=2)
        fig.update_yaxes(title_text='Autocorrelation', row=3, col=1)
        fig.update_yaxes(title_text='Normal Quantiles', row=3, col=2)
        
        return fig
    
    def plot_return_level_uncertainty(self, return_periods: np.ndarray) -> go.Figure:
        """Plot uncertainty in return levels from bootstrap"""
        if self.bootstrap_results is None:
            self.run_full_analysis()
        
        # Calculate bootstrap return levels
        return_level_stats = self.bootstrap_return_levels(return_periods)
        
        fig = go.Figure()
        
        # Plot mean return levels
        periods = list(return_level_stats.keys())
        means = [return_level_stats[T]['mean'] for T in periods]
        ci_lower = [return_level_stats[T]['2.5%'] for T in periods]
        ci_upper = [return_level_stats[T]['97.5%'] for T in periods]
        
        # Mean line
        fig.add_trace(
            go.Scatter(
                x=periods,
                y=means,
                mode='lines+markers',
                name='Mean Return Level',
                line=dict(color='blue', width=3),
                marker=dict(size=8)
            )
        )
        
        # Confidence intervals
        fig.add_trace(
            go.Scatter(
                x=periods,
                y=ci_upper,
                mode='lines',
                name='95% CI',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                showlegend=False
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=periods,
                y=ci_lower,
                mode='lines',
                line=dict(color='rgba(0,0,0,0.3)', width=1),
                fillcolor='rgba(128, 128, 128, 0.2)',
                fill='tonexty',
                showlegend=False
            )
        )
        
        # Add individual bootstrap samples (subset for clarity)
        n_samples_to_show = min(50, self.n_iterations)
        for i in range(n_samples_to_show):
            sample_levels = []
            for T in periods:
                if len(return_level_stats[T]['samples']) > i:
                    sample_levels.append(return_level_stats[T]['samples'][i])
            
            if len(sample_levels) == len(periods):
                fig.add_trace(
                    go.Scatter(
                        x=periods,
                        y=sample_levels,
                        mode='lines',
                        line=dict(color='rgba(0,0,255,0.05)', width=1),
                        showlegend=False,
                        opacity=0.1
                    )
                )
        
        fig.update_layout(
            title='Bootstrap Uncertainty in Return Levels',
            xaxis_title='Return Period (years)',
            yaxis_title='Return Level',
            template='plotly_white',
            showlegend=True,
            xaxis_type='log',
            hovermode='x unified'
        )
        
        return fig

# Helper function for Gaussian KDE
def gaussian_kde(data):
    """Wrapper for scipy's gaussian_kde with bandwidth optimization"""
    from scipy.stats import gaussian_kde as gkde
    
    # Use Scott's rule for bandwidth selection
    n = len(data)
    if n < 2:
        return lambda x: np.zeros_like(x)
    
    # Silverman's rule of thumb
    bandwidth = 1.06 * np.std(data) * (n ** (-0.2))
    
    return gkde(data, bw_method=bandwidth/np.std(data))