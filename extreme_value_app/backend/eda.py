# backend/eda.py
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
from scipy import stats
from typing import Dict, List, Optional

from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import warnings
warnings.filterwarnings('ignore')

class ExploratoryAnalyzer:
    """Comprehensive exploratory data analysis"""
    
    def __init__(self, series: pd.Series):
        self.series = series.dropna()
        self.results = {}
    
    def get_comprehensive_statistics(self) -> Dict:
        """Get comprehensive statistical summary"""
        data = self.series.values
        
        return {
            'count': len(data),
            'mean': np.mean(data),
            'std': np.std(data),
            'variance': np.var(data),
            'skewness': stats.skew(data),
            'kurtosis': stats.kurtosis(data),
            'median': np.median(data),
            'min': np.min(data),
            'max': np.max(data),
            'q1': np.percentile(data, 25),
            'q3': np.percentile(data, 75),
            'iqr': np.percentile(data, 75) - np.percentile(data, 25),
            'mad': np.mean(np.abs(data - np.mean(data))),
            'cv': np.std(data) / np.mean(data) if np.mean(data) != 0 else np.nan
        }
    
    def plot_interactive_distribution(self) -> go.Figure:
        """Create interactive distribution plot"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Histogram with KDE', 'Empirical CDF', 
                          'Box Plot', 'Violin Plot'),
            vertical_spacing=0.15,
            horizontal_spacing=0.1
        )
        
        # Histogram with KDE
        fig.add_trace(
            go.Histogram(
                x=self.series, 
                name='Histogram',
                nbinsx=50,
                histnorm='probability density',
                marker_color='#1f77b4',
                opacity=0.7
            ),
            row=1, col=1
        )
        
        # Add KDE
        kde_x = np.linspace(self.series.min(), self.series.max(), 1000)
        kde_y = stats.gaussian_kde(self.series)(kde_x)
        fig.add_trace(
            go.Scatter(
                x=kde_x, y=kde_y,
                name='KDE',
                line=dict(color='red', width=2)
            ),
            row=1, col=1
        )
        
        # Empirical CDF
        sorted_data = np.sort(self.series)
        ecdf = np.arange(1, len(sorted_data) + 1) / len(sorted_data)
        fig.add_trace(
            go.Scatter(
                x=sorted_data, y=ecdf,
                name='ECDF',
                mode='lines',
                line=dict(color='green', width=2)
            ),
            row=1, col=2
        )
        
        # Box plot
        fig.add_trace(
            go.Box(
                y=self.series,
                name='Box Plot',
                boxpoints='outliers',
                marker_color='#ff7f0e'
            ),
            row=2, col=1
        )
        
        # Violin plot
        fig.add_trace(
            go.Violin(
                y=self.series,
                name='Violin Plot',
                box_visible=True,
                line_color='#2ca02c',
                meanline_visible=True,
                fillcolor='lightseagreen',
                opacity=0.6
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            height=800,
            showlegend=True,
            title_text="Distribution Analysis",
            template='plotly_white'
        )
        
        return fig
    
    def plot_time_series(self) -> go.Figure:
        """Plot time series if index is datetime"""
        fig = go.Figure()
        
        if isinstance(self.series.index, pd.DatetimeIndex):
            fig.add_trace(
                go.Scatter(
                    x=self.series.index,
                    y=self.series.values,
                    mode='lines',
                    name='Time Series',
                    line=dict(color='blue', width=1)
                )
            )
            
            # Add rolling statistics
            window = min(30, len(self.series) // 10)
            rolling_mean = self.series.rolling(window=window).mean()
            rolling_std = self.series.rolling(window=window).std()
            
            fig.add_trace(
                go.Scatter(
                    x=self.series.index,
                    y=rolling_mean,
                    mode='lines',
                    name=f'Rolling Mean ({window})',
                    line=dict(color='red', width=2)
                )
            )
            
            fig.add_trace(
                go.Scatter(
                    x=self.series.index,
                    y=rolling_mean + 2*rolling_std,
                    mode='lines',
                    name='+2σ',
                    line=dict(color='gray', width=1, dash='dash'),
                    showlegend=False
                )
            )
            
            fig.add_trace(
                go.Scatter(
                    x=self.series.index,
                    y=rolling_mean - 2*rolling_std,
                    mode='lines',
                    name='-2σ',
                    line=dict(color='gray', width=1, dash='dash'),
                    fill='tonexty',
                    fillcolor='rgba(128, 128, 128, 0.1)',
                    showlegend=False
                )
            )
        else:
            # Plot against index if not datetime
            fig.add_trace(
                go.Scatter(
                    x=np.arange(len(self.series)),
                    y=self.series.values,
                    mode='lines',
                    name='Series',
                    line=dict(color='blue', width=1)
                )
            )
        
        fig.update_layout(
            title='Time Series Plot',
            xaxis_title='Index',
            yaxis_title='Value',
            template='plotly_white',
            hovermode='x unified'
        )
        
        return fig
    
    def plot_boxplot_with_outliers(self) -> go.Figure:
        """Enhanced box plot with outlier detection"""
        # Calculate outliers using IQR method
        q1 = self.series.quantile(0.25)
        q3 = self.series.quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        
        outliers = self.series[(self.series < lower_bound) | (self.series > upper_bound)]
        
        fig = go.Figure()
        
        # Main box plot
        fig.add_trace(
            go.Box(
                y=self.series,
                name='All Data',
                boxpoints='suspectedoutliers',
                marker=dict(
                    color='rgb(8,81,156)',
                    outliercolor='rgba(219, 64, 82, 0.6)',
                    line=dict(outliercolor='rgba(219, 64, 82, 1.0)',
                             outlierwidth=2)
                ),
                line_color='rgb(8,81,156)'
            )
        )
        
        # Add outlier information
        outlier_text = f"Outliers: {len(outliers)} ({len(outliers)/len(self.series):.2%})"
        
        fig.update_layout(
            title=f'Box Plot with Outlier Detection<br><sup>{outlier_text}</sup>',
            yaxis_title='Value',
            template='plotly_white',
            showlegend=False
        )
        
        return fig
    
    def plot_acf_pacf(self, lags: int = 50) -> go.Figure:
        """Plot ACF and PACF"""
        from statsmodels.tsa.stattools import acf, pacf
        
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Autocorrelation Function (ACF)', 
                          'Partial Autocorrelation Function (PACF)')
        )
        
        # Calculate ACF and PACF
        acf_vals = acf(self.series, nlags=lags, fft=True)
        pacf_vals = pacf(self.series, nlags=lags)
        
        # Confidence intervals
        conf_int = 1.96 / np.sqrt(len(self.series))
        
        # ACF plot
        lags_range = np.arange(lags + 1)
        fig.add_trace(
            go.Bar(
                x=lags_range,
                y=acf_vals,
                name='ACF',
                marker_color='#1f77b4'
            ),
            row=1, col=1
        )
        
        # Add confidence bands
        fig.add_trace(
            go.Scatter(
                x=lags_range,
                y=[conf_int] * len(lags_range),
                mode='lines',
                name='95% CI',
                line=dict(color='red', dash='dash'),
                showlegend=False
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=lags_range,
                y=[-conf_int] * len(lags_range),
                mode='lines',
                line=dict(color='red', dash='dash'),
                showlegend=False
            ),
            row=1, col=1
        )
        
        # PACF plot
        fig.add_trace(
            go.Bar(
                x=lags_range,
                y=pacf_vals,
                name='PACF',
                marker_color='#2ca02c'
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=lags_range,
                y=[conf_int] * len(lags_range),
                mode='lines',
                line=dict(color='red', dash='dash'),
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=lags_range,
                y=[-conf_int] * len(lags_range),
                mode='lines',
                line=dict(color='red', dash='dash'),
                showlegend=False
            ),
            row=2, col=1
        )
        
        fig.update_layout(
            height=600,
            showlegend=False,
            template='plotly_white'
        )
        
        fig.update_xaxes(title_text='Lag', row=1, col=1)
        fig.update_xaxes(title_text='Lag', row=2, col=1)
        fig.update_yaxes(title_text='Correlation', row=1, col=1)
        fig.update_yaxes(title_text='Correlation', row=2, col=1)
        
        return fig
    
    def plot_log_log_ccdf(self) -> go.Figure:
        """Plot log-log complementary CDF for heavy-tail diagnosis"""
        sorted_data = np.sort(self.series)[::-1]  # Sort descending
        n = len(sorted_data)
        
        # Complementary CDF: P(X > x)
        ccdf = np.arange(1, n + 1) / n
        
        fig = go.Figure()
        
        # Log-log plot
        fig.add_trace(
            go.Scatter(
                x=np.log(sorted_data),
                y=np.log(ccdf),
                mode='markers',
                name='Log-Log CCDF',
                marker=dict(
                    color='rgba(55, 128, 191, 0.7)',
                    size=8,
                    line=dict(width=1, color='DarkSlateGrey')
                )
            )
        )
        
        # Add linear fit for tail (top 10%)
        tail_fraction = 0.1
        tail_idx = int(n * tail_fraction)
        x_tail = np.log(sorted_data[:tail_idx])
        y_tail = np.log(ccdf[:tail_idx])
        
        if len(x_tail) > 2:
            slope, intercept = np.polyfit(x_tail, y_tail, 1)
            
            # Calculate tail index (alpha = -slope)
            tail_index = -slope
            
            fig.add_trace(
                go.Scatter(
                    x=x_tail,
                    y=slope * x_tail + intercept,
                    mode='lines',
                    name=f'Tail Fit (α={tail_index:.2f})',
                    line=dict(color='red', width=3, dash='dash')
                )
            )
        
        fig.update_layout(
            title='Log-Log Complementary CDF (Heavy-Tail Diagnosis)',
            xaxis_title='log(x)',
            yaxis_title='log(P(X > x))',
            template='plotly_white',
            showlegend=True
        )
        
        return fig
    
    def plot_mean_excess(self, max_threshold_fraction: float = 0.9) -> go.Figure:
        """Plot mean excess function for threshold selection"""
        sorted_data = np.sort(self.series)
        n = len(sorted_data)
        
        thresholds = []
        mean_excesses = []
        
        # Calculate mean excess for different thresholds
        for i in range(int(n * 0.1), int(n * max_threshold_fraction), max(1, n // 100)):
            threshold = sorted_data[i]
            exceedances = sorted_data[i:] - threshold
            mean_excess = np.mean(exceedances) if len(exceedances) > 0 else 0
            
            thresholds.append(threshold)
            mean_excesses.append(mean_excess)
        
        fig = go.Figure()
        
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
        
        # Add horizontal line for exponential distribution
        if len(mean_excesses) > 0:
            mean_val = np.mean(mean_excesses)
            fig.add_hline(
                y=mean_val,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Mean: {mean_val:.4f}",
                annotation_position="bottom right"
            )
        
        fig.update_layout(
            title='Mean Excess Function',
            xaxis_title='Threshold',
            yaxis_title='Mean Excess',
            template='plotly_white',
            hovermode='x unified'
        )
        
        return fig