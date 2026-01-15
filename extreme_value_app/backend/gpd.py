# backend/gpd.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats, optimize
from scipy.stats import genpareto
from typing import Dict, Tuple, List, Optional
import warnings
warnings.filterwarnings('ignore')

class GPDFitter:
    """Generalized Pareto Distribution fitting with diagnostics"""
    
    def __init__(self, series: pd.Series, threshold: float,
                 confidence_level: float = 0.95):
        self.series = series.dropna().values
        self.threshold = threshold
        self.confidence_level = confidence_level
        self.z_alpha = stats.norm.ppf(1 - (1 - confidence_level) / 2)
        self.params = None
        self.cov_matrix = None
        
    def fit(self, method: str = 'mle') -> Dict:
        """Fit GPD to exceedances using specified method"""
        exceedances = self.series[self.series > self.threshold] - self.threshold
        n_exceed = len(exceedances)
        
        if n_exceed < 10:
            return {
                'success': False,
                'error': f'Insufficient exceedances: {n_exceed} (need at least 10)'
            }
        
        try:
            if method == 'mle':
                # Maximum likelihood estimation
                def neg_log_likelihood(params):
                    xi, sigma = params
                    if sigma <= 0:
                        return np.inf
                    
                    # Log-likelihood for GPD
                    if abs(xi) < 1e-8:  # Near zero, use exponential limit
                        ll = -n_exceed * np.log(sigma) - np.sum(exceedances) / sigma
                    else:
                        # Check support condition
                        if xi > 0:
                            if np.any(exceedances <= -sigma/xi):
                                return np.inf
                        elif xi < 0:
                            if np.any(exceedances >= -sigma/xi):
                                return np.inf
                        
                        ll = -n_exceed * np.log(sigma) - (1/xi + 1) * np.sum(np.log(1 + xi * exceedances / sigma))
                    
                    return -ll
                
                # Initial guesses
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
                    sigma0 = np.mean(exceedances)
                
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
                    
                    # Calculate standard errors using observed information
                    hessian = self._calculate_hessian(exceedances, xi_hat, sigma_hat)
                    if np.linalg.matrix_rank(hessian) == 2:
                        cov_matrix = np.linalg.inv(hessian)
                        std_xi = np.sqrt(cov_matrix[0, 0])
                        std_sigma = np.sqrt(cov_matrix[1, 1])
                    else:
                        std_xi = std_sigma = np.nan
                        cov_matrix = np.array([[np.nan, np.nan], [np.nan, np.nan]])
                    
                    self.params = {
                        'xi': xi_hat,
                        'sigma': sigma_hat,
                        'threshold': self.threshold
                    }
                    self.cov_matrix = cov_matrix
                    
                    # Goodness of fit
                    gof = self._calculate_goodness_of_fit(exceedances, xi_hat, sigma_hat)
                    
                    # Confidence intervals
                    ci_xi = (
                        xi_hat - self.z_alpha * std_xi,
                        xi_hat + self.z_alpha * std_xi
                    ) if not np.isnan(std_xi) else (np.nan, np.nan)
                    
                    ci_sigma = (
                        sigma_hat - self.z_alpha * std_sigma,
                        sigma_hat + self.z_alpha * std_sigma
                    ) if not np.isnan(std_sigma) else (np.nan, np.nan)
                    
                    return {
                        'success': True,
                        'params': self.params,
                        'cov_matrix': cov_matrix,
                        'standard_errors': {'xi': std_xi, 'sigma': std_sigma},
                        'confidence_intervals': {
                            'xi': ci_xi,
                            'sigma': ci_sigma
                        },
                        'goodness_of_fit': gof,
                        'n_exceedances': n_exceed,
                        'method': method
                    }
                else:
                    return {
                        'success': False,
                        'error': f'Optimization failed: {result.message}'
                    }
            
            elif method == 'pwm':
                # Probability weighted moments method
                sorted_exceed = np.sort(exceedances)
                n = len(sorted_exceed)
                
                # Calculate probability weighted moments
                b0 = np.mean(sorted_exceed)
                b1 = np.mean([(1 - (i+1)/(n+1)) * sorted_exceed[i] for i in range(n)])
                
                # PWM estimates
                xi_hat = 2 - b0/(b0 - 2*b1)
                sigma_hat = 2*b0*b1/(b0 - 2*b1)
                
                self.params = {
                    'xi': xi_hat,
                    'sigma': sigma_hat,
                    'threshold': self.threshold
                }
                
                # Goodness of fit
                gof = self._calculate_goodness_of_fit(exceedances, xi_hat, sigma_hat)
                
                return {
                    'success': True,
                    'params': self.params,
                    'goodness_of_fit': gof,
                    'n_exceedances': n_exceed,
                    'method': method
                }
            
            else:
                return {
                    'success': False,
                    'error': f'Unknown method: {method}'
                }
                
        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }
    
    def _calculate_hessian(self, exceedances: np.ndarray, xi: float, sigma: float) -> np.ndarray:
        """Calculate observed information matrix (Hessian of negative log-likelihood)"""
        n = len(exceedances)
        z = exceedances / sigma
        
        if abs(xi) < 1e-8:  # For exponential case (ξ=0)
            I = np.array([
                [n/(3*sigma**2), -np.sum(z)/(sigma**2)],
                [-np.sum(z)/(sigma**2), n/sigma**2 - 2*np.sum(z)/sigma**3]
            ])
        else:
            # General case for ξ ≠ 0
            # We'll use numerical approximation for the Hessian
            # This is more stable than analytical formulas for edge cases
            
            # Use central finite differences
            def log_likelihood(params):
                xi_val, sigma_val = params
                if sigma_val <= 0:
                    return -np.inf
                
                if abs(xi_val) < 1e-8:
                    return -n * np.log(sigma_val) - np.sum(exceedances) / sigma_val
                else:
                    # Check support condition
                    if xi_val > 0:
                        if np.any(exceedances <= -sigma_val/xi_val):
                            return -np.inf
                    elif xi_val < 0:
                        if np.any(exceedances >= -sigma_val/xi_val):
                            return -np.inf
                    
                    return -n * np.log(sigma_val) - (1/xi_val + 1) * np.sum(np.log(1 + xi_val * exceedances / sigma_val))
            
            # Numerical Hessian using finite differences
            eps = 1e-5
            hessian = np.zeros((2, 2))
            params = [xi, sigma]
            
            for i in range(2):
                for j in range(2):
                    # Create parameter variations
                    params1 = params.copy()
                    params2 = params.copy()
                    params3 = params.copy()
                    params4 = params.copy()
                    
                    params1[i] += eps
                    params1[j] += eps
                    
                    params2[i] += eps
                    params2[j] -= eps
                    
                    params3[i] -= eps
                    params3[j] += eps
                    
                    params4[i] -= eps
                    params4[j] -= eps
                    
                    # Finite difference formula for mixed partial derivatives
                    f11 = log_likelihood(params1)
                    f12 = log_likelihood(params2)
                    f21 = log_likelihood(params3)
                    f22 = log_likelihood(params4)
                    
                    hessian[i, j] = (f11 - f12 - f21 + f22) / (4 * eps * eps)
            
            I = -hessian  # Negative Hessian of log-likelihood = observed information
        
        return I
    
    def _calculate_goodness_of_fit(self, exceedances: np.ndarray, 
                                   xi: float, sigma: float) -> Dict:
        """Calculate goodness of fit statistics for GPD"""
        n = len(exceedances)
        
        # Kolmogorov-Smirnov test
        if abs(xi) < 1e-8:  # Exponential
            cdf_fitted = 1 - np.exp(-exceedances / sigma)
        else:
            cdf_fitted = 1 - (1 + xi * exceedances / sigma)**(-1/xi)
        
        ks_stat, ks_pvalue = stats.kstest(exceedances, lambda x: 
            genpareto.cdf(x, xi, loc=0, scale=sigma) if xi != 0 
            else stats.expon.cdf(x, scale=sigma))
        
        # Anderson-Darling test
        ad_stat, ad_critical, ad_significance = stats.anderson(
            exceedances, 'expon' if abs(xi) < 1e-8 else 'norm'
        )
        
        # Calculate AIC and BIC
        if abs(xi) < 1e-8:
            log_likelihood = -n * np.log(sigma) - np.sum(exceedances) / sigma
        else:
            log_likelihood = -n * np.log(sigma) - (1/xi + 1) * np.sum(
                np.log(1 + xi * exceedances / sigma))
        
        k = 2  # ξ and σ
        aic = 2 * k - 2 * log_likelihood
        bic = k * np.log(n) - 2 * log_likelihood
        
        return {
            'ks_stat': ks_stat,
            'ks_pvalue': ks_pvalue,
            'ad_stat': ad_stat,
            'ad_critical': ad_critical,
            'ad_significance': ad_significance,
            'log_likelihood': log_likelihood,
            'aic': aic,
            'bic': bic,
            'n_parameters': k
        }
    
    def plot_diagnostic_plots(self) -> go.Figure:
        """Create comprehensive diagnostic plots for GPD fit"""
        if self.params is None:
            raise ValueError("GPD not fitted. Call fit() first.")
        
        exceedances = self.series[self.series > self.threshold] - self.threshold
        xi = self.params['xi']
        sigma = self.params['sigma']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Probability Plot', 'Quantile Plot',
                          'Return Level Plot', 'Density Plot'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        # Probability plot
        n = len(exceedances)
        empirical_prob = np.arange(1, n + 1) / (n + 1)
        
        if abs(xi) < 1e-8:
            theoretical_quantiles = -sigma * np.log(1 - empirical_prob)
        else:
            theoretical_quantiles = sigma / xi * ((1 - empirical_prob)**(-xi) - 1)
        
        fig.add_trace(
            go.Scatter(
                x=np.sort(exceedances),
                y=theoretical_quantiles,
                mode='markers',
                name='Probability Plot',
                marker=dict(color='blue', size=8)
            ),
            row=1, col=1
        )
        
        # Add diagonal line
        min_val = min(np.sort(exceedances).min(), theoretical_quantiles.min())
        max_val = max(np.sort(exceedances).max(), theoretical_quantiles.max())
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Fit',
                line=dict(color='red', width=2, dash='dash'),
                showlegend=False
            ),
            row=1, col=1
        )
        
        # Quantile plot (inverse of probability plot)
        theoretical_prob = np.linspace(0.01, 0.99, 100)
        
        if abs(xi) < 1e-8:
            quantiles = -sigma * np.log(1 - theoretical_prob)
        else:
            quantiles = sigma / xi * ((1 - theoretical_prob)**(-xi) - 1)
        
        fig.add_trace(
            go.Scatter(
                x=quantiles,
                y=theoretical_prob,
                mode='lines',
                name='Fitted GPD',
                line=dict(color='green', width=3)
            ),
            row=1, col=2
        )
        
        # Empirical quantiles
        empirical_quantiles = np.quantile(exceedances, theoretical_prob)
        fig.add_trace(
            go.Scatter(
                x=empirical_quantiles,
                y=theoretical_prob,
                mode='markers',
                name='Empirical',
                marker=dict(color='blue', size=6)
            ),
            row=1, col=2
        )
        
        # Return level plot
        return_periods = np.array([2, 5, 10, 20, 50, 100, 200, 500, 1000])
        return_levels = self.calculate_return_levels(return_periods)
        
        fig.add_trace(
            go.Scatter(
                x=return_periods,
                y=return_levels,
                mode='lines+markers',
                name='Return Levels',
                line=dict(color='purple', width=2)
            ),
            row=2, col=1
        )
        
        # Density plot
        x_vals = np.linspace(0, np.percentile(exceedances, 99.9), 1000)
        
        if abs(xi) < 1e-8:
            pdf_vals = stats.expon.pdf(x_vals, scale=sigma)
        else:
            pdf_vals = genpareto.pdf(x_vals, xi, scale=sigma)
        
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=pdf_vals,
                mode='lines',
                name='Fitted GPD',
                line=dict(color='red', width=3)
            ),
            row=2, col=2
        )
        
        # Histogram of exceedances
        fig.add_trace(
            go.Histogram(
                x=exceedances,
                name='Exceedances',
                nbinsx=30,
                histnorm='probability density',
                marker_color='lightblue',
                opacity=0.7,
                showlegend=False
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            template='plotly_white',
            showlegend=True
        )
        
        fig.update_xaxes(title_text='Empirical', row=1, col=1)
        fig.update_yaxes(title_text='Theoretical', row=1, col=1)
        fig.update_xaxes(title_text='Exceedance', row=1, col=2)
        fig.update_yaxes(title_text='Probability', row=1, col=2)
        fig.update_xaxes(title_text='Return Period', type='log', row=2, col=1)
        fig.update_yaxes(title_text='Return Level', row=2, col=1)
        fig.update_xaxes(title_text='Exceedance', row=2, col=2)
        fig.update_yaxes(title_text='Density', row=2, col=2)
        
        return fig
    
    def plot_parameter_stability(self) -> go.Figure:
        """Plot parameter estimates for different thresholds"""
        thresholds = np.percentile(self.series, np.linspace(90, 99.5, 20))
        
        xi_estimates = []
        sigma_estimates = []
        n_exceedances = []
        
        for threshold in thresholds:
            exceedances = self.series[self.series > threshold] - threshold
            n = len(exceedances)
            
            if n >= 10:
                # Method of moments estimates
                mean_exceed = np.mean(exceedances)
                var_exceed = np.var(exceedances)
                
                if var_exceed > 0:
                    xi_hat = 0.5 * (mean_exceed**2 / var_exceed - 1)
                    sigma_hat = 0.5 * mean_exceed * (mean_exceed**2 / var_exceed + 1)
                    
                    xi_estimates.append(xi_hat)
                    sigma_estimates.append(sigma_hat)
                    n_exceedances.append(n)
        
        fig = make_subplots(
            rows=3, cols=1,
            subplot_titles=('Shape Parameter (ξ) vs Threshold',
                          'Scale Parameter (σ) vs Threshold',
                          'Number of Exceedances vs Threshold'),
            vertical_spacing=0.1
        )
        
        # ξ plot
        fig.add_trace(
            go.Scatter(
                x=thresholds[:len(xi_estimates)],
                y=xi_estimates,
                mode='lines+markers',
                name='ξ estimate',
                line=dict(color='blue', width=2)
            ),
            row=1, col=1
        )
        
        # Add current threshold
        fig.add_vline(
            x=self.threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Selected: {self.threshold:.4f}",
            annotation_position="top right",
            row=1, col=1
        )
        
        # σ plot
        fig.add_trace(
            go.Scatter(
                x=thresholds[:len(sigma_estimates)],
                y=sigma_estimates,
                mode='lines+markers',
                name='σ estimate',
                line=dict(color='green', width=2)
            ),
            row=2, col=1
        )
        
        fig.add_vline(
            x=self.threshold,
            line_dash="dash",
            line_color="red",
            row=2, col=1
        )
        
        # Number of exceedances plot
        fig.add_trace(
            go.Scatter(
                x=thresholds[:len(n_exceedances)],
                y=n_exceedances,
                mode='lines+markers',
                name='Exceedances',
                line=dict(color='orange', width=2)
            ),
            row=3, col=1
        )
        
        fig.add_vline(
            x=self.threshold,
            line_dash="dash",
            line_color="red",
            row=3, col=1
        )
        
        fig.update_layout(
            height=900,
            template='plotly_white',
            showlegend=False
        )
        
        fig.update_xaxes(title_text='Threshold', row=3, col=1)
        fig.update_yaxes(title_text='ξ', row=1, col=1)
        fig.update_yaxes(title_text='σ', row=2, col=1)
        fig.update_yaxes(title_text='Count', row=3, col=1)
        
        return fig
    
    def plot_qq_gpd(self) -> go.Figure:
        """Create QQ plot specifically for GPD fit"""
        exceedances = self.series[self.series > self.threshold] - self.threshold
        xi = self.params['xi']
        sigma = self.params['sigma']
        
        sorted_data = np.sort(exceedances)
        n = len(sorted_data)
        
        # Empirical probabilities
        p_empirical = (np.arange(1, n + 1) - 0.5) / n
        
        # Theoretical quantiles from fitted GPD
        if abs(xi) < 1e-8:
            q_theoretical = -sigma * np.log(1 - p_empirical)
        else:
            q_theoretical = sigma / xi * ((1 - p_empirical)**(-xi) - 1)
        
        fig = go.Figure()
        
        # QQ plot
        fig.add_trace(
            go.Scatter(
                x=q_theoretical,
                y=sorted_data,
                mode='markers',
                name='QQ Plot',
                marker=dict(
                    color='rgba(55, 128, 191, 0.7)',
                    size=10,
                    line=dict(width=1, color='DarkSlateGrey')
                ),
                hovertemplate='Theoretical: %{x:.4f}<br>Empirical: %{y:.4f}<extra></extra>'
            )
        )
        
        # Perfect fit line
        min_val = min(q_theoretical.min(), sorted_data.min())
        max_val = max(q_theoretical.max(), sorted_data.max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Fit',
                line=dict(color='red', width=3, dash='dash')
            )
        )
        
        # Add confidence bands (using normal approximation)
        se = np.std(sorted_data) * np.sqrt(
            1/n + (q_theoretical - np.mean(q_theoretical))**2 / 
            np.sum((q_theoretical - np.mean(q_theoretical))**2)
        )
        
        fig.add_trace(
            go.Scatter(
                x=q_theoretical,
                y=sorted_data + 1.96 * se,
                mode='lines',
                name='95% CI',
                line=dict(color='gray', width=1, dash='dot'),
                showlegend=False
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=q_theoretical,
                y=sorted_data - 1.96 * se,
                mode='lines',
                line=dict(color='gray', width=1, dash='dot'),
                fillcolor='rgba(128, 128, 128, 0.2)',
                fill='tonexty',
                showlegend=False
            )
        )
        
        # Calculate R² for the QQ plot
        slope, intercept = np.polyfit(q_theoretical, sorted_data, 1)
        y_pred = slope * q_theoretical + intercept
        ss_res = np.sum((sorted_data - y_pred)**2)
        ss_tot = np.sum((sorted_data - np.mean(sorted_data))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        fig.update_layout(
            title=f'GPD QQ Plot (R² = {r_squared:.4f})',
            xaxis_title='Theoretical Quantiles (GPD)',
            yaxis_title='Empirical Quantiles',
            template='plotly_white',
            showlegend=True,
            hovermode='closest'
        )
        
        return fig
    
    def plot_return_level_plot(self) -> go.Figure:
        """Create return level plot"""
        return_periods = np.array([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000])
        return_levels = self.calculate_return_levels(return_periods)
        
        return self.plot_return_level_curve(return_levels)
    
    def calculate_return_levels(self, return_periods: np.ndarray, 
                               ci_method: str = 'delta') -> List[Dict]:
        """Calculate return levels with confidence intervals"""
        exceedances = self.series[self.series > self.threshold] - self.threshold
        n_total = len(self.series)
        n_exceed = len(exceedances)
        
        xi = self.params['xi']
        sigma = self.params['sigma']
        
        return_levels = []
        
        for T in return_periods:
            # Probability of exceedance
            p = 1 / T
            
            # Probability of exceeding threshold
            p_threshold = n_exceed / n_total
            
            # Conditional probability given threshold exceedance
            p_cond = p / p_threshold
            
            # Calculate return level
            if abs(xi) < 1e-8:
                y_T = -sigma * np.log(p_cond)
            else:
                y_T = sigma / xi * (p_cond**(-xi) - 1)
            
            return_level = self.threshold + y_T
            
            # Calculate confidence intervals
            if ci_method == 'delta' and self.cov_matrix is not None:
                ci = self._delta_method_ci(T, return_level, xi, sigma)
            elif ci_method == 'profile':
                ci = self._profile_likelihood_ci(T, return_level, xi, sigma, exceedances)
            elif ci_method == 'bootstrap':
                ci = self._bootstrap_ci(T, return_level, xi, sigma, exceedances)
            else:
                ci = (np.nan, np.nan)
            
            return_levels.append({
                'return_period': T,
                'return_level': return_level,
                'ci_lower': ci[0],
                'ci_upper': ci[1],
                'exceedance_prob': p
            })
        
        return return_levels
    
    def _delta_method_ci(self, T: float, return_level: float,
                        xi: float, sigma: float) -> Tuple[float, float]:
        """Calculate confidence interval using delta method"""
        if self.cov_matrix is None or np.any(np.isnan(self.cov_matrix)):
            return (np.nan, np.nan)
        
        n_total = len(self.series)
        n_exceed = len(self.series[self.series > self.threshold])
        
        # Calculate gradient of return level function
        p = 1 / T
        p_threshold = n_exceed / n_total
        p_cond = p / p_threshold
        
        if abs(xi) < 1e-8:
            # Exponential case
            grad = np.array([
                -np.log(p_cond),  # d/dσ
                0  # d/dξ (zero for exponential)
            ])
        else:
            grad = np.array([
                (p_cond**(-xi) - 1) / xi,  # d/dσ
                sigma * (1 - p_cond**(-xi) * (1 - xi * np.log(p_cond))) / xi**2  # d/dξ
            ])
        
        # Variance using delta method
        var = grad.T @ self.cov_matrix @ grad
        
        if var > 0:
            se = np.sqrt(var)
            ci_lower = return_level - self.z_alpha * se
            ci_upper = return_level + self.z_alpha * se
            return (ci_lower, ci_upper)
        
        return (np.nan, np.nan)
    
    def _profile_likelihood_ci(self, T: float, return_level: float,
                              xi: float, sigma: float,
                              exceedances: np.ndarray) -> Tuple[float, float]:
        """Calculate confidence interval using profile likelihood"""
        # This is a simplified implementation
        # In practice, this requires solving constrained optimization problems
        
        # For now, return delta method CI
        return self._delta_method_ci(T, return_level, xi, sigma)
    
    def _bootstrap_ci(self, T: float, return_level: float,
                     xi: float, sigma: float,
                     exceedances: np.ndarray) -> Tuple[float, float]:
        """Calculate confidence interval using bootstrap"""
        n_bootstrap = 1000
        bootstrap_rls = []
        
        for _ in range(n_bootstrap):
            # Resample exceedances with replacement
            sample = np.random.choice(exceedances, size=len(exceedances), replace=True)
            
            # Re-estimate parameters
            if len(sample) >= 10:
                mean_exceed = np.mean(sample)
                var_exceed = np.var(sample)
                
                if var_exceed > 0:
                    xi_boot = 0.5 * (mean_exceed**2 / var_exceed - 1)
                    sigma_boot = 0.5 * mean_exceed * (mean_exceed**2 / var_exceed + 1)
                    
                    # Calculate bootstrap return level
                    p = 1 / T
                    p_threshold = len(exceedances) / len(self.series)
                    p_cond = p / p_threshold
                    
                    if abs(xi_boot) < 1e-8:
                        y_T = -sigma_boot * np.log(p_cond)
                    else:
                        y_T = sigma_boot / xi_boot * (p_cond**(-xi_boot) - 1)
                    
                    bootstrap_rls.append(self.threshold + y_T)
        
        if len(bootstrap_rls) > 0:
            ci_lower = np.percentile(bootstrap_rls, 2.5)
            ci_upper = np.percentile(bootstrap_rls, 97.5)
            return (ci_lower, ci_upper)
        
        return (np.nan, np.nan)
    
    def plot_return_level_curve(self, return_levels: List[Dict]) -> go.Figure:
        """Plot return level curve with confidence intervals"""
        periods = [rl['return_period'] for rl in return_levels]
        levels = [rl['return_level'] for rl in return_levels]
        ci_lower = [rl['ci_lower'] for rl in return_levels]
        ci_upper = [rl['ci_upper'] for rl in return_levels]
        
        fig = go.Figure()
        
        # Return level curve
        fig.add_trace(
            go.Scatter(
                x=periods,
                y=levels,
                mode='lines+markers',
                name='Return Level',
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
        
        # Add empirical return periods
        sorted_series = np.sort(self.series)[::-1]
        n = len(sorted_series)
        emp_return_periods = (n + 1) / np.arange(1, min(n, 100) + 1)
        emp_levels = sorted_series[:min(n, 100)]
        
        fig.add_trace(
            go.Scatter(
                x=emp_return_periods,
                y=emp_levels,
                mode='markers',
                name='Empirical',
                marker=dict(color='red', size=6, opacity=0.6)
            )
        )
        
        fig.update_layout(
            title='Return Level Plot',
            xaxis_title='Return Period (years)',
            yaxis_title='Return Level',
            template='plotly_white',
            showlegend=True,
            xaxis_type='log',
            hovermode='x unified'
        )
        
        # Add grid lines for common return periods
        common_periods = [10, 50, 100, 500, 1000]
        for period in common_periods:
            fig.add_vline(
                x=period,
                line_dash="dash",
                line_color="gray",
                opacity=0.3
            )
        
        return fig