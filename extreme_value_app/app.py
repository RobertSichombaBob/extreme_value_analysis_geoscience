# app.py - Main Streamlit Application (Corrected for st.metric)
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import seaborn as sns
from scipy import stats
from typing import Dict, Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')

# Import backend modules
from backend.data_loader import load_dataset, DataValidator
from backend.eda import ExploratoryAnalyzer
from backend.distributions import DistributionFitter
from backend.extreme_value import ExtremeValueAnalyzer
from backend.bootstrap import BootstrapAnalyzer
from backend.gpd import GPDFitter
from backend.utils import save_results, create_report

# Page configuration
st.set_page_config(
    page_title="Advanced Extreme Value Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.8rem;
        font-weight: 600;
        color: #2ca02c;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .info-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
        margin: 1rem 0;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
</style>
""", unsafe_allow_html=True)

class ExtremeValueAnalysisApp:
    """Main application class for Extreme Value Analysis"""
    
    def __init__(self):
        self.data = None
        self.series = None
        self.results = {}
        self.threshold_percentile = 95.0
        self.bootstrap_iterations = 1000
        self.tail_fraction = 0.1
        self.confidence_level = 0.95
        self.initialize_session_state()
        
    def initialize_session_state(self):
        """Initialize session state variables"""
        if 'analysis_complete' not in st.session_state:
            st.session_state.analysis_complete = False
        if 'gpd_fitted' not in st.session_state:
            st.session_state.gpd_fitted = False
        if 'current_tab' not in st.session_state:
            st.session_state.current_tab = "📈 EDA"
    
    def run(self):
        """Run the main application"""
        # Header
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown('<h1 class="main-header">📊 Advanced Extreme Value Analysis</h1>', unsafe_allow_html=True)
            st.markdown("""
            <div class="info-box">
                <strong>PhD-Level Extreme Value Theory Application</strong><br>
                Perform sophisticated analysis of extreme events using state-of-the-art statistical methods.
                Includes robust threshold selection, uncertainty quantification, and return level estimation.
            </div>
            """, unsafe_allow_html=True)
        
        # Sidebar
        self.render_sidebar()
        
        # Main content
        if self.data is not None and self.series is not None:
            self.render_main_content()
    
    def render_sidebar(self):
        """Render the sidebar with upload and configuration options"""
        with st.sidebar:
            st.markdown("## 📂 Data Configuration")
            
            # File upload
            uploaded_file = st.file_uploader(
                "Upload Dataset",
                type=["csv", "xlsx", "txt", "parquet"],
                help="Supported formats: CSV, Excel, TXT, Parquet"
            )
            
            if uploaded_file:
                try:
                    self.data = load_dataset(uploaded_file)
                    validator = DataValidator(self.data)
                    
                    if not validator.has_numeric_columns():
                        st.error("Dataset contains no numeric columns!")
                        return
                    
                    # Column selection with statistics
                    numeric_cols = validator.get_numeric_columns()
                    selected_col = st.selectbox(
                        "Select Analysis Column",
                        numeric_cols,
                        help="Choose a numeric column for extreme value analysis"
                    )
                    
                    if selected_col:
                        self.series = self.data[selected_col].dropna()
                        
                        # Display column statistics
                        col_stats = validator.get_column_statistics(selected_col)
                        
                        st.markdown("### 📊 Column Statistics")
                        metrics_cols = st.columns(3)
                        with metrics_cols[0]:
                            st.metric("Count", f"{col_stats['count']:,}")
                        with metrics_cols[1]:
                            st.metric("Mean", f"{col_stats['mean']:.4f}")
                        with metrics_cols[2]:
                            st.metric("Std", f"{col_stats['std']:.4f}")
                        
                        # Data cleaning options
                        st.markdown("### 🔧 Data Cleaning")
                        clean_method = st.selectbox(
                            "Handle zeros/negatives",
                            ["none", "log_transform", "shift_positive", "remove"],
                            help="How to handle non-positive values for log-based analyses"
                        )
                        
                        if clean_method:
                            self.series = validator.clean_series(
                                self.series, 
                                method=clean_method
                            )
                        
                        # Analysis configuration
                        st.markdown("### ⚙️ Analysis Parameters")
                        self.threshold_percentile = st.slider(
                            "Initial Threshold Percentile",
                            90.0, 99.9, 95.0, 0.1,
                            help="Percentile for initial threshold selection"
                        )
                        
                        self.bootstrap_iterations = st.slider(
                            "Bootstrap Iterations",
                            100, 10000, 1000, 100,
                            help="Number of bootstrap samples for uncertainty estimation"
                        )
                        
                        # Advanced options
                        with st.expander("Advanced Options"):
                            self.tail_fraction = st.slider(
                                "Tail Fraction for Analysis",
                                0.01, 0.3, 0.1, 0.01,
                                help="Fraction of data to consider as extreme tail"
                            )
                            
                            self.confidence_level = st.slider(
                                "Confidence Level",
                                0.8, 0.99, 0.95, 0.01,
                                help="Confidence level for intervals"
                            )
                    
                except Exception as e:
                    st.error(f"Error loading data: {str(e)}")
            
            # Add sample datasets
            st.markdown("---")
            st.markdown("### 🎯 Quick Start")
            if st.button("Load Sample Dataset (NASDAQ Returns)"):
                self.load_sample_data()
    
    def load_sample_data(self):
        """Load a sample dataset for demonstration"""
        try:
            # Generate realistic financial returns data with heavy tails
            np.random.seed(42)
            n = 5000
            # Generate mixture of normal and student-t for heavy tails
            normal_returns = np.random.normal(0, 0.01, int(n*0.7))
            student_returns = stats.t.rvs(df=3, scale=0.02, size=int(n*0.3))
            returns = np.concatenate([normal_returns, student_returns])
            np.random.shuffle(returns)
            
            dates = pd.date_range('2010-01-01', periods=n, freq='D')
            self.data = pd.DataFrame({
                'Date': dates,
                'Return': returns,
                'Volume': np.random.lognormal(10, 1, n)
            })
            self.series = self.data['Return'].copy()
            st.success("Sample dataset loaded successfully!")
        except Exception as e:
            st.error(f"Error loading sample: {str(e)}")
    
    def render_main_content(self):
        """Render the main analysis content"""
        # Store current tab in session state
        if 'current_tab' not in st.session_state:
            st.session_state.current_tab = "📈 EDA"
        
        # Create tabs
        tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
            "📈 EDA", "📊 Distributions", "⚡ Extreme Value", 
            "🎯 GPD Analysis", "📉 Return Levels", "📄 Report"
        ])
        
        # Update current tab based on which one is clicked
        if tab1:
            st.session_state.current_tab = "📈 EDA"
        if tab2:
            st.session_state.current_tab = "📊 Distributions"
        if tab3:
            st.session_state.current_tab = "⚡ Extreme Value"
        if tab4:
            st.session_state.current_tab = "🎯 GPD Analysis"
        if tab5:
            st.session_state.current_tab = "📉 Return Levels"
        if tab6:
            st.session_state.current_tab = "📄 Report"
        
        # Render the appropriate tab
        with tab1:
            self.render_eda_tab()
        
        with tab2:
            self.render_distributions_tab()
        
        with tab3:
            self.render_extreme_value_tab()
        
        with tab4:
            self.render_gpd_tab()
        
        with tab5:
            self.render_return_levels_tab()
        
        with tab6:
            self.render_report_tab()
    
    def render_eda_tab(self):
        """Render Exploratory Data Analysis tab"""
        st.markdown('<h2 class="sub-header">Exploratory Data Analysis</h2>', unsafe_allow_html=True)
        
        analyzer = ExploratoryAnalyzer(self.series)
        
        # Summary statistics in cards
        stats_dict = analyzer.get_comprehensive_statistics()
        cols = st.columns(5)
        stat_keys = ['mean', 'std', 'skewness', 'kurtosis', 'median']
        stat_labels = ['Mean', 'Std Dev', 'Skewness', 'Kurtosis', 'Median']
        
        for col, key, label in zip(cols, stat_keys, stat_labels):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>{label}</h3>
                    <p style="font-size: 1.5rem; margin: 0;">{stats_dict[key]:.4f}</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Distribution plots
        st.markdown("#### Distribution Overview")
        fig = analyzer.plot_interactive_distribution()
        st.plotly_chart(fig, use_container_width=True, key="eda_tab_distribution_overview")
        
        # Time series plot
        st.markdown("#### Time Series Analysis")
        fig = analyzer.plot_time_series()
        st.plotly_chart(fig, use_container_width=True, key="eda_tab_time_series")
        
        # Advanced diagnostics in columns
        st.markdown("#### Advanced Diagnostics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### Box Plot with Outliers")
            fig = analyzer.plot_boxplot_with_outliers()
            st.plotly_chart(fig, use_container_width=True, key="eda_tab_boxplot")
        
        with col2:
            st.markdown("##### Autocorrelation")
            fig = analyzer.plot_acf_pacf()
            st.plotly_chart(fig, use_container_width=True, key="eda_tab_acf_pacf")
        
        # Heavy-tailed diagnostics
        st.markdown("#### Heavy-Tailed Diagnostics")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("##### Log-Log Plot (CCDF)")
            fig = analyzer.plot_log_log_ccdf()
            st.plotly_chart(fig, use_container_width=True, key="eda_tab_log_log_ccdf")
        
        with col2:
            st.markdown("##### Mean Excess Plot")
            fig = analyzer.plot_mean_excess()
            st.plotly_chart(fig, use_container_width=True, key="eda_tab_mean_excess")
    
    def render_distributions_tab(self):
        """Render Distribution Fitting & Goodness-of-Fit tab"""
        st.markdown('<h2 class="sub-header">Distribution Fitting & Goodness-of-Fit</h2>', unsafe_allow_html=True)
        
        fitter = DistributionFitter(self.series)
        
        # Fit multiple distributions
        distributions_to_fit = ['normal', 'lognormal', 'exponential', 'weibull', 'gamma', 'pareto']
        fit_results = fitter.fit_multiple_distributions(distributions_to_fit)
        
        # Display fit results
        st.markdown("#### Distribution Fit Results")
        
        # Create comparison table
        comparison_df = pd.DataFrame([
            {
                'Distribution': dist,
                'AIC': results['aic'],
                'BIC': results['bic'],
                'KS Statistic': results['ks_stat'],
                'KS p-value': results['ks_pvalue'],
                'Parameters': str(results['params'])
            }
            for dist, results in fit_results.items()
        ])
        
        st.dataframe(
            comparison_df.style.format({
                'AIC': '{:.2f}',
                'BIC': '{:.2f}',
                'KS Statistic': '{:.4f}',
                'KS p-value': '{:.4f}'
            }).background_gradient(subset=['AIC', 'BIC'], cmap='RdYlGn_r'),
            use_container_width=True,
            key="distributions_tab_comparison_table"
        )
        
        # Interactive QQ Plots
        st.markdown("#### QQ Plots Comparison")
        
        selected_dist = st.selectbox(
            "Select Distribution for QQ Plot",
            distributions_to_fit,
            index=1  # Default to lognormal
        )
        
        if selected_dist:
            fig = fitter.plot_qq_plot_interactive(selected_dist)
            st.plotly_chart(fig, use_container_width=True, key=f"distributions_tab_qq_plot_{selected_dist}")
        
        # Density Comparison Plot
        st.markdown("#### Density Comparison")
        fig = fitter.plot_density_comparison_interactive(list(fit_results.keys())[:4])
        st.plotly_chart(fig, use_container_width=True, key="distributions_tab_density_comparison")
        
        # P-P Plots
        st.markdown("#### Probability-Probability (P-P) Plots")
        col1, col2 = st.columns(2)
        
        with col1:
            fig = fitter.plot_pp_plot('lognormal')
            st.plotly_chart(fig, use_container_width=True, key="distributions_tab_pp_plot_lognormal")
        
        with col2:
            fig = fitter.plot_pp_plot('pareto')
            st.plotly_chart(fig, use_container_width=True, key="distributions_tab_pp_plot_pareto")
    
    def render_extreme_value_tab(self):
        """Render Extreme Value Analysis tab"""
        st.markdown('<h2 class="sub-header">Extreme Value Analysis</h2>', unsafe_allow_html=True)
        
        analyzer = ExtremeValueAnalyzer(
            self.series,
            tail_fraction=self.tail_fraction,
            confidence_level=self.confidence_level
        )
        
        # Threshold selection methods
        st.markdown("#### Threshold Selection Methods")
        
        method = st.radio(
            "Select Threshold Method",
            ["Mean Excess", "Hill Plot", "Stability Plot", "Fixed Percentile"],
            horizontal=True
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            if method == "Mean Excess":
                fig = analyzer.plot_mean_excess_function()
            elif method == "Hill Plot":
                fig = analyzer.plot_hill_estimator()
            elif method == "Stability Plot":
                fig = analyzer.plot_parameter_stability()
            else:
                fig = analyzer.plot_threshold_selection()
            
            st.plotly_chart(fig, use_container_width=True, key=f"extreme_value_tab_threshold_{method}")
        
        with col2:
            # Calculate threshold
            if method == "Fixed Percentile":
                threshold = analyzer.calculate_threshold(self.threshold_percentile)
            else:
                threshold = analyzer.estimate_optimal_threshold(method)
            
            st.markdown(f"##### Selected Threshold: **{threshold:.6f}**")
            
            # Threshold diagnostics
            diagnostics = analyzer.get_threshold_diagnostics(threshold)
            
            st.metric("Exceedances Count", f"{diagnostics['n_exceedances']:,}")
            st.metric("Exceedance Proportion", f"{diagnostics['exceedance_proportion']:.4%}")
            st.metric("Mean Excess", f"{diagnostics['mean_excess']:.6f}")
            
            # Hill estimator
            hill_xi = analyzer.calculate_hill_estimator(threshold)
            st.metric("Hill Estimator (ξ)", f"{hill_xi:.4f}")
            
            # Confidence interval for Hill estimator
            hill_ci = analyzer.calculate_hill_confidence(threshold)
            st.metric(
                "Hill 95% CI", 
                f"({hill_ci[0]:.4f}, {hill_ci[1]:.4f})"
            )
        
        # Bootstrap analysis
        st.markdown("#### Bootstrap Uncertainty Analysis")
        
        if st.button("Run Bootstrap Analysis", type="primary"):
            with st.spinner("Running bootstrap analysis (this may take a moment)..."):
                bootstrap_analyzer = BootstrapAnalyzer(
                    self.series,
                    threshold=threshold,
                    n_iterations=self.bootstrap_iterations,
                    confidence_level=self.confidence_level
                )
                
                try:
                    bootstrap_results = bootstrap_analyzer.run_full_analysis()
                    
                    # Display bootstrap results
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown("##### ξ Distribution")
                        fig = bootstrap_analyzer.plot_xi_distribution()
                        st.plotly_chart(fig, use_container_width=True, key="extreme_value_tab_bootstrap_xi_distribution")
                    
                    with col2:
                        st.markdown("##### Bootstrap Statistics")
                        st.metric("Mean ξ", f"{bootstrap_results['xi_mean']:.4f}")
                        st.metric("Std ξ", f"{bootstrap_results['xi_std']:.4f}")
                        st.metric("Bias", f"{bootstrap_results['xi_bias']:.6f}")
                    
                    with col3:
                        st.markdown("##### Confidence Intervals")
                        ci = bootstrap_results['xi_confidence_interval']
                        st.metric(
                            f"{int(self.confidence_level*100)}% CI",
                            f"({ci[0]:.4f}, {ci[1]:.4f})"
                        )
                        
                        # Save results
                        self.results['bootstrap'] = bootstrap_results
                        st.success("Bootstrap analysis complete!")
                except Exception as e:
                    st.error(f"Bootstrap analysis failed: {str(e)}")
    
    def render_gpd_tab(self):
        """Render GPD Analysis tab"""
        st.markdown('<h2 class="sub-header">Generalized Pareto Distribution Analysis</h2>', unsafe_allow_html=True)
        
        # Get threshold from previous analysis or allow manual input
        threshold = st.number_input(
            "GPD Threshold",
            value=float(np.percentile(self.series, 95)),
            format="%.6f"
        )
        
        gpd_fitter = GPDFitter(
            self.series,
            threshold=threshold,
            confidence_level=self.confidence_level
        )
        
        # Fit GPD
        if st.button("Fit GPD Model", type="primary"):
            with st.spinner("Fitting GPD model..."):
                try:
                    gpd_results = gpd_fitter.fit()
                    
                    if gpd_results['success']:
                        self.results['gpd'] = gpd_results
                        st.session_state.gpd_fitted = True
                        
                        # Display results
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("##### GPD Parameters")
                            params = gpd_results['params']
                            st.metric("ξ (shape)", f"{params['xi']:.4f}")
                            st.metric("σ (scale)", f"{params['sigma']:.6f}")
                            st.metric("Threshold", f"{params['threshold']:.6f}")
                            
                            # Parameter confidence intervals
                            if 'confidence_intervals' in gpd_results:
                                ci = gpd_results['confidence_intervals']
                                st.markdown("##### 95% Confidence Intervals")
                                st.write(f"ξ: ({ci['xi'][0]:.4f}, {ci['xi'][1]:.4f})")
                                st.write(f"σ: ({ci['sigma'][0]:.6f}, {ci['sigma'][1]:.6f})")
                        
                        with col2:
                            st.markdown("##### Goodness of Fit")
                            gof = gpd_results['goodness_of_fit']
                            st.metric("AIC", f"{gof['aic']:.2f}")
                            st.metric("BIC", f"{gof['bic']:.2f}")
                            st.metric("KS p-value", f"{gof['ks_pvalue']:.4f}")
                            
                            if gof['ks_pvalue'] > 0.05:
                                st.success("GPD provides adequate fit (KS p-value > 0.05)")
                            else:
                                st.warning("GPD fit may be inadequate (KS p-value ≤ 0.05)")
                        
                        # Diagnostic plots
                        st.markdown("##### GPD Diagnostic Plots")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            fig = gpd_fitter.plot_diagnostic_plots()
                            st.plotly_chart(fig, use_container_width=True, key="gpd_tab_gpd_diagnostic_plots")
                        
                        with col2:
                            fig = gpd_fitter.plot_parameter_stability()
                            st.plotly_chart(fig, use_container_width=True, key="gpd_tab_gpd_parameter_stability")
                        
                        st.success("GPD model fitted successfully!")
                    else:
                        st.error(f"GPD fitting failed: {gpd_results['error']}")
                except Exception as e:
                    st.error(f"Error fitting GPD: {str(e)}")
        
        # If GPD is already fitted, show additional options
        if st.session_state.gpd_fitted and 'gpd' in self.results:
            st.markdown("#### Model Diagnostics")
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = gpd_fitter.plot_qq_gpd()
                st.plotly_chart(fig, use_container_width=True, key="gpd_tab_gpd_qq_plot")
            
            with col2:
                fig = gpd_fitter.plot_return_level_plot()
                st.plotly_chart(fig, use_container_width=True, key="gpd_tab_gpd_return_level_plot")
    
    def render_return_levels_tab(self):
        """Render Return Levels tab"""
        st.markdown('<h2 class="sub-header">Return Level Estimation</h2>', unsafe_allow_html=True)
        
        if not st.session_state.gpd_fitted:
            st.warning("Please fit a GPD model first in the 'GPD Analysis' tab.")
            return
        
        gpd_params = self.results['gpd']['params']
        
        # Return level calculation
        st.markdown("#### Calculate Return Levels")
        
        col1, col2 = st.columns(2)
        
        with col1:
            return_periods_input = st.text_input(
                "Return Periods (comma-separated)",
                "10, 50, 100, 500, 1000"
            )
            
            try:
                periods = [float(p.strip()) for p in return_periods_input.split(',')]
            except:
                periods = [10, 50, 100, 500, 1000]
        
        with col2:
            method = st.selectbox(
                "Confidence Interval Method",
                ["delta", "profile", "bootstrap", "none"]
            )
        
        if st.button("Calculate Return Levels"):
            gpd_fitter = GPDFitter(
                self.series,
                threshold=gpd_params['threshold'],
                confidence_level=self.confidence_level
            )
            
            try:
                return_levels = gpd_fitter.calculate_return_levels(
                    periods,
                    ci_method=method
                )
                
                # Display results
                results_df = pd.DataFrame(return_levels)
                st.dataframe(
                    results_df.style.format({
                        'return_level': '{:.6f}',
                        'ci_lower': '{:.6f}',
                        'ci_upper': '{:.6f}'
                    }),
                    use_container_width=True,
                    key="return_levels_tab_return_levels_table"
                )
                
                # Plot return levels
                fig = gpd_fitter.plot_return_level_curve(return_levels)
                st.plotly_chart(fig, use_container_width=True, key="return_levels_tab_return_level_curve")
                
                # Save to results
                self.results['return_levels'] = return_levels
                
                # Export options
                st.markdown("#### Export Results")
                
                csv = results_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download CSV",
                    data=csv,
                    file_name="return_levels.csv",
                    mime="text/csv"
                )
                
            except Exception as e:
                st.error(f"Error calculating return levels: {str(e)}")
    
    def render_report_tab(self):
        """Render comprehensive report tab"""
        st.markdown('<h2 class="sub-header">Comprehensive Analysis Report</h2>', unsafe_allow_html=True)
        
        if st.button("Generate Full Report", type="primary"):
            with st.spinner("Generating comprehensive report..."):
                try:
                    report = create_report(
                        series=self.series,
                        results=self.results,
                        confidence_level=self.confidence_level
                    )
                    
                    st.markdown("### Executive Summary")
                    st.markdown(report['executive_summary'])
                    
                    st.markdown("### Key Findings")
                    for finding in report['key_findings']:
                        st.markdown(f"- {finding}")
                    
                    st.markdown("### Recommendations")
                    for rec in report['recommendations']:
                        st.markdown(f"- {rec}")
                    
                    # Export full report
                    st.markdown("### Export Report")
                    
                    if st.button("📄 Download Summary"):
                        # Create a simple text report
                        report_text = f"""Extreme Value Analysis Report
===================================

Executive Summary:
{report['executive_summary']}

Key Findings:
{chr(10).join(f'- {f}' for f in report['key_findings'])}

Recommendations:
{chr(10).join(f'- {r}' for r in report['recommendations'])}

Analysis Date: {report['timestamp']}
Confidence Level: {self.confidence_level}
"""
                        
                        st.download_button(
                            label="Download Text Report",
                            data=report_text,
                            file_name="eva_report.txt",
                            mime="text/plain"
                        )
                        
                except Exception as e:
                    st.error(f"Error generating report: {str(e)}")

def main():
    """Main function to run the app"""
    app = ExtremeValueAnalysisApp()
    app.run()

if __name__ == "__main__":
    main()