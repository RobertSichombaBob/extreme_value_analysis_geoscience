# backend/distributions.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from scipy import stats
from scipy.optimize import curve_fit
from typing import Dict, List, Optional

import warnings
warnings.filterwarnings('ignore')

class DistributionFitter:
    """Advanced distribution fitting with goodness-of-fit tests"""
    
    def __init__(self, series: pd.Series):
        self.series = series.dropna()
        self.results = {}
    
    def fit_distribution(self, dist_name: str) -> Dict:
        """Fit a specific distribution to data"""
        data = self.series.values
        
        try:
            if dist_name == 'normal':
                params = stats.norm.fit(data)
                dist = stats.norm(*params)
                
            elif dist_name == 'lognormal':
                # Fit lognormal (floc=0 to fix location at 0)
                shape, loc, scale = stats.lognorm.fit(data, floc=0)
                params = (shape, loc, scale)
                dist = stats.lognorm(*params)
                
            elif dist_name == 'exponential':
                loc, scale = stats.expon.fit(data)
                params = (loc, scale)
                dist = stats.expon(*params)
                
            elif dist_name == 'weibull':
                c, loc, scale = stats.weibull_min.fit(data, floc=0)
                params = (c, loc, scale)
                dist = stats.weibull_min(*params)
                
            elif dist_name == 'gamma':
                a, loc, scale = stats.gamma.fit(data, floc=0)
                params = (a, loc, scale)
                dist = stats.gamma(*params)
                
            elif dist_name == 'pareto':
                # Pareto type II (Lomax) distribution
                b, loc, scale = stats.pareto.fit(data)
                params = (b, loc, scale)
                dist = stats.pareto(*params)
                
            elif dist_name == 'gumbel':
                loc, scale = stats.gumbel_r.fit(data)
                params = (loc, scale)
                dist = stats.gumbel_r(*params)
                
            elif dist_name == 't':
                # Student's t-distribution
                df, loc, scale = stats.t.fit(data)
                params = (df, loc, scale)
                dist = stats.t(*params)
                
            else:
                raise ValueError(f"Unsupported distribution: {dist_name}")
            
            # Goodness-of-fit tests
            ks_stat, ks_pvalue = stats.kstest(data, dist.cdf)
            
            # Calculate AIC and BIC
            log_likelihood = np.sum(dist.logpdf(data))
            k = len(params)
            n = len(data)
            aic = 2 * k - 2 * log_likelihood
            bic = k * np.log(n) - 2 * log_likelihood
            
            return {
                'dist_name': dist_name,
                'params': params,
                'distribution': dist,
                'ks_stat': ks_stat,
                'ks_pvalue': ks_pvalue,
                'aic': aic,
                'bic': bic,
                'log_likelihood': log_likelihood,
                'success': True
            }
            
        except Exception as e:
            return {
                'dist_name': dist_name,
                'params': None,
                'distribution': None,
                'ks_stat': np.nan,
                'ks_pvalue': np.nan,
                'aic': np.inf,
                'bic': np.inf,
                'log_likelihood': -np.inf,
                'success': False,
                'error': str(e)
            }
    
    def fit_multiple_distributions(self, dist_names: List[str]) -> Dict:
        """Fit multiple distributions and compare"""
        results = {}
        
        for dist_name in dist_names:
            result = self.fit_distribution(dist_name)
            results[dist_name] = result
        
        # Sort by AIC
        sorted_results = dict(sorted(
            results.items(),
            key=lambda x: x[1]['aic'] if not np.isnan(x[1]['aic']) else np.inf
        ))
        
        self.results = sorted_results
        return sorted_results
    
    def plot_qq_plot_interactive(self, dist_name: str) -> go.Figure:
        """Create interactive QQ plot"""
        if dist_name not in self.results:
            self.fit_distribution(dist_name)
        
        result = self.results[dist_name]
        
        if not result['success']:
            fig = go.Figure()
            fig.add_annotation(
                text=f"Failed to fit {dist_name} distribution",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        data = np.sort(self.series.values)
        n = len(data)
        
        # Theoretical quantiles
        prob = (np.arange(1, n + 1) - 0.5) / n
        theo_quantiles = result['distribution'].ppf(prob)
        
        # Fit line
        z = np.polyfit(theo_quantiles, data, 1)
        fit_line = np.poly1d(z)
        
        fig = go.Figure()
        
        # QQ plot points
        fig.add_trace(
            go.Scatter(
                x=theo_quantiles,
                y=data,
                mode='markers',
                name='Data',
                marker=dict(
                    color='rgba(55, 128, 191, 0.7)',
                    size=8,
                    line=dict(width=1, color='DarkSlateGrey')
                ),
                hovertemplate='Theoretical: %{x:.4f}<br>Empirical: %{y:.4f}<extra></extra>'
            )
        )
        
        # Perfect fit line
        min_val = min(theo_quantiles.min(), data.min())
        max_val = max(theo_quantiles.max(), data.max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Fit',
                line=dict(color='red', width=2, dash='dash')
            )
        )
        
        # Actual fit line
        x_line = np.linspace(min_val, max_val, 100)
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=fit_line(x_line),
                mode='lines',
                name='Best Fit',
                line=dict(color='green', width=2)
            )
        )
        
        # Add confidence bands (using normal approximation)
        se = np.std(data) * np.sqrt(1/n + (theo_quantiles - np.mean(theo_quantiles))**2 / np.sum((theo_quantiles - np.mean(theo_quantiles))**2))
        upper = data + 1.96 * se
        lower = data - 1.96 * se
        
        fig.add_trace(
            go.Scatter(
                x=theo_quantiles,
                y=upper,
                mode='lines',
                name='95% CI',
                line=dict(width=0),
                showlegend=False
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=theo_quantiles,
                y=lower,
                mode='lines',
                line=dict(width=0),
                fillcolor='rgba(128, 128, 128, 0.2)',
                fill='tonexty',
                showlegend=False
            )
        )
        
        ks_info = f"KS: {result['ks_stat']:.4f} (p={result['ks_pvalue']:.4f})"
        
        fig.update_layout(
            title=f'QQ Plot - {dist_name.capitalize()} Distribution<br><sup>{ks_info}</sup>',
            xaxis_title='Theoretical Quantiles',
            yaxis_title='Empirical Quantiles',
            template='plotly_white',
            showlegend=True,
            hovermode='closest'
        )
        
        # Add diagonal line equation annotation
        fig.add_annotation(
            x=0.02, y=0.98,
            xref="paper", yref="paper",
            text=f"Slope: {z[0]:.4f}<br>Intercept: {z[1]:.4f}",
            showarrow=False,
            bgcolor="white",
            bordercolor="black",
            borderwidth=1
        )
        
        return fig
    
    def plot_density_comparison_interactive(self, dist_names: List[str]) -> go.Figure:
        """Compare fitted densities with histogram"""
        fig = go.Figure()
        
        # Histogram
        fig.add_trace(
            go.Histogram(
                x=self.series.values,
                name='Histogram',
                nbinsx=50,
                histnorm='probability density',
                marker_color='lightgray',
                opacity=0.7,
                showlegend=True
            )
        )
        
        # Add KDE
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(self.series.values)
        x_vals = np.linspace(self.series.min(), self.series.max(), 1000)
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=kde(x_vals),
                name='Kernel Density',
                line=dict(color='black', width=2),
                showlegend=True
            )
        )
        
        # Add fitted distributions
        colors = px.colors.qualitative.Set2
        
        for i, dist_name in enumerate(dist_names):
            if dist_name not in self.results:
                self.fit_distribution(dist_name)
            
            result = self.results[dist_name]
            
            if result['success']:
                x_vals = np.linspace(self.series.min(), self.series.max(), 1000)
                pdf_vals = result['distribution'].pdf(x_vals)
                
                fig.add_trace(
                    go.Scatter(
                        x=x_vals,
                        y=pdf_vals,
                        name=f'{dist_name.capitalize()} Fit',
                        line=dict(color=colors[i % len(colors)], width=2),
                        showlegend=True
                    )
                )
        
        fig.update_layout(
            title='Density Comparison',
            xaxis_title='Value',
            yaxis_title='Density',
            template='plotly_white',
            showlegend=True,
            barmode='overlay'
        )
        
        fig.update_traces(opacity=0.6)  # Make histogram more transparent
        
        return fig
    
    def plot_pp_plot(self, dist_name: str) -> go.Figure:
        """Create P-P (Probability-Probability) plot"""
        if dist_name not in self.results:
            self.fit_distribution(dist_name)
        
        result = self.results[dist_name]
        
        if not result['success']:
            fig = go.Figure()
            fig.add_annotation(
                text=f"Failed to fit {dist_name} distribution",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
            return fig
        
        data = np.sort(self.series.values)
        n = len(data)
        
        # Empirical CDF
        ecdf = np.arange(1, n + 1) / n
        
        # Theoretical CDF from fitted distribution
        tcdf = result['distribution'].cdf(data)
        
        fig = go.Figure()
        
        # P-P plot
        fig.add_trace(
            go.Scatter(
                x=ecdf,
                y=tcdf,
                mode='markers',
                name='P-P Plot',
                marker=dict(
                    color='rgba(55, 128, 191, 0.7)',
                    size=8,
                    line=dict(width=1, color='DarkSlateGrey')
                )
            )
        )
        
        # Perfect fit diagonal
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode='lines',
                name='Perfect Fit',
                line=dict(color='red', width=2, dash='dash')
            )
        )
        
        # Add confidence bands (Kolmogorov-Smirnov)
        alpha = 0.05
        d_critical = np.sqrt(-0.5 * np.log(alpha / 2) / n)
        
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[d_critical, 1 + d_critical],
                mode='lines',
                name=f'{int((1-alpha)*100)}% KS Band',
                line=dict(color='gray', width=1, dash='dot'),
                fillcolor='rgba(128, 128, 128, 0.1)',
                fill='tonexty'
            )
        )
        
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[-d_critical, 1 - d_critical],
                mode='lines',
                line=dict(color='gray', width=1, dash='dot'),
                showlegend=False,
                fill='tonexty'
            )
        )
        
        fig.update_layout(
            title=f'P-P Plot - {dist_name.capitalize()} Distribution',
            xaxis_title='Empirical Probability',
            yaxis_title='Theoretical Probability',
            template='plotly_white',
            showlegend=True,
            hovermode='closest'
        )
        
        return fig