# extreme_value_analysis_geoscience
The Extreme Value Analysis App is a fully automated, general-purpose software tool for performing extreme value theory (EVT) analysis on any numeric dataset. Originally developed for diamond mining datasets, this tool has been generalized to handle any dataset with numeric columns, making it suitable for geoscientific, financial, environmental, or engineering applications.

Extreme events often drive critical outcomes, from mining profits to natural disasters. Standard statistical models often fail to accurately capture these extremes. This app implements state-of-the-art EVT methodologies, providing a turnkey solution for:

Analyzing the tail behavior of datasets

Estimating extreme value indices (ξ)

Predicting probabilities of extreme events

Visualizing return periods and distributions

All calculations and plots are fully automated, interactive, and reproducible, with a Streamlit frontend for ease of use.

Features

Upload Any Dataset: CSV, Excel, or TXT formats

Interactive Column Selection: Analyze any numeric column

Exploratory Data Analysis (EDA):

Summary statistics (mean, variance, median, quartiles)

Histograms with multiple bin options

Boxplots and outlier analysis

Distribution Diagnostics:

QQ plots for Normal, Lognormal, Exponential, Pareto

Lognormal fitting overlay on histograms

Extreme Value Analysis:

Threshold selection using top percentiles

Hill estimator for extreme value index ξ

Bootstrap uncertainty quantification

Generalized Pareto Distribution (GPD) fitting

Predict probabilities of exceeding extreme values

Streamlit Frontend:

Interactive plots and inputs

Upload, analyze, and visualize in one-click workflow
