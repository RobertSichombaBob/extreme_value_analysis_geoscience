# backend/utils.py
import numpy as np
import pandas as pd
import json
from typing import Dict, Any, List
from datetime import datetime
import plotly.io as pio

def save_results(results: Dict[str, Any], filename: str = None) -> str:
    """Save analysis results to JSON file"""
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"eva_results_{timestamp}.json"
    
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    serializable_results = convert_to_serializable(results)
    
    with open(filename, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    return filename

def create_report(series: pd.Series, results: Dict[str, Any],
                 confidence_level: float = 0.95) -> Dict[str, Any]:
    """Create comprehensive analysis report"""
    report = {
        'timestamp': datetime.now().isoformat(),
        'data_summary': {
            'n_observations': len(series),
            'mean': float(np.mean(series)),
            'std': float(np.std(series)),
            'skewness': float(pd.Series(series).skew()),
            'kurtosis': float(pd.Series(series).kurtosis()),
            'min': float(np.min(series)),
            'max': float(np.max(series)),
            'q1': float(np.percentile(series, 25)),
            'median': float(np.median(series)),
            'q3': float(np.percentile(series, 75))
        },
        'confidence_level': confidence_level,
        'key_findings': [],
        'recommendations': []
    }
    
    # Add key findings based on analysis results
    if 'gpd' in results:
        gpd_params = results['gpd']['params']
        report['gpd_parameters'] = {
            'threshold': gpd_params['threshold'],
            'shape_parameter_xi': gpd_params['xi'],
            'scale_parameter_sigma': gpd_params['sigma']
        }
        
        # Interpret ξ value
        xi = gpd_params['xi']
        if xi > 0:
            report['key_findings'].append(
                f"Heavy-tailed distribution detected (ξ = {xi:.4f} > 0). "
                "Extreme events are more likely than in light-tailed distributions."
            )
        elif xi < 0:
            report['key_findings'].append(
                f"Light-tailed distribution detected (ξ = {xi:.4f} < 0). "
                "Extreme events are less likely than in heavy-tailed distributions."
            )
        else:
            report['key_findings'].append(
                "Exponential-tailed distribution detected (ξ ≈ 0). "
                "Extreme events follow an exponential pattern."
            )
    
    if 'return_levels' in results:
        return_levels = results['return_levels']
        
        # Find 100-year return level
        for rl in return_levels:
            if abs(rl['return_period'] - 100) < 1:
                report['key_findings'].append(
                    f"100-year return level: {rl['return_level']:.4f} "
                    f"(95% CI: [{rl['ci_lower']:.4f}, {rl['ci_upper']:.4f}])"
                )
                break
    
    if 'bootstrap' in results:
        bootstrap_results = results['bootstrap']
        xi_ci = bootstrap_results['xi_confidence_interval']
        report['key_findings'].append(
            f"Hill estimator ξ: {bootstrap_results['xi_mean']:.4f} "
            f"(95% CI: [{xi_ci[0]:.4f}, {xi_ci[1]:.4f}])"
        )
    
    # Add recommendations
    report['recommendations'].append(
        "Consider using multiple threshold selection methods for robust analysis."
    )
    
    report['recommendations'].append(
        "Validate model assumptions using diagnostic plots before making predictions."
    )
    
    if 'gpd' in results and results['gpd']['params']['xi'] > 0.3:
        report['recommendations'].append(
            "High ξ value suggests very heavy tails. Consider alternative models "
            "like Fréchet distribution or using Bayesian methods for uncertainty."
        )
    
    report['recommendations'].append(
        "For risk management, consider worst-case scenarios beyond estimated "
        "return levels, especially for heavy-tailed distributions."
    )
    
    # Executive summary
    report['executive_summary'] = (
        f"Extreme Value Analysis completed on {len(series):,} observations. "
        f"Mean: {np.mean(series):.4f}, Std: {np.std(series):.4f}. "
    )
    
    if 'gpd' in results:
        report['executive_summary'] += (
            f"GPD fitted with ξ = {results['gpd']['params']['xi']:.4f}. "
        )
    
    return report

def export_plotly_figure(fig, filename: str, format: str = 'png',
                        width: int = 1200, height: int = 800) -> str:
    """Export Plotly figure to file"""
    if format == 'png':
        pio.write_image(fig, filename, width=width, height=height)
    elif format == 'html':
        fig.write_html(filename)
    elif format == 'pdf':
        pio.write_image(fig, filename, format='pdf', width=width, height=height)
    else:
        raise ValueError(f"Unsupported format: {format}")
    
    return filename

def calculate_risk_metrics(return_levels: List[Dict], 
                          value_at_risk: float = None) -> Dict[str, Any]:
    """Calculate risk metrics from return levels"""
    metrics = {}
    
    # Convert return levels to DataFrame for easier calculation
    df = pd.DataFrame(return_levels)
    
    if not df.empty:
        # Calculate expected shortfall (average of worst cases)
        if 'return_level' in df.columns:
            metrics['max_return_level'] = float(df['return_level'].max())
            metrics['min_return_level'] = float(df['return_level'].min())
        
        # Calculate Value at Risk if specified
        if value_at_risk is not None:
            # Find return period corresponding to VaR
            var_level = value_at_risk
            above_var = df[df['return_level'] >= var_level]
            
            if not above_var.empty:
                metrics['var_return_period'] = float(above_var['return_period'].iloc[0])
                metrics['var_exceedance_prob'] = float(1 / metrics['var_return_period'])
        
        # Calculate risk ratios
        if len(df) >= 2:
            hundred_year = df[df['return_period'] == 100]
            ten_year = df[df['return_period'] == 10]
            
            if not hundred_year.empty and not ten_year.empty:
                risk_ratio = (hundred_year['return_level'].iloc[0] / 
                             ten_year['return_level'].iloc[0])
                metrics['risk_ratio_100_to_10'] = float(risk_ratio)
    
    return metrics