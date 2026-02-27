# Masterarbeit-Ruiyi-Wang
This is the code for the analysis that is written in the Master thesis with the title "Addressing Missingness in Longitudinal Data: Performance of Advanced Statistical Methods under the MNAR Scenario"



## Introduction
This simulation study evaluates statistical techniques for addressing Missing Not At Random (MNAR) data in longitudinal clinical trials. We assess the efficacy of several methodologies in recovering genuine treatment effects using simulated data from 1,000 patients measured at five time periods, under diverse missingness causes. The package executes and contrasts Complete Case Analysis, Multiple Imputation (MICE), Selection Models, Pattern Mixture Models, and Last Observation Carried Forward (LOCF), offering a thorough framework for technique assessment via bias, efficiency, coverage, and sensitivity studies.


## Table of Contents
### 1. Setup & Data Generation
- Load required packages

- Simulate longitudinal dataset (1000 patients, 5 timepoints)

- Generate Gaussian and binary outcomes with random intercepts

### 2. Missing Data Mechanisms
- Case 1: Response Missingness - Outcome MNAR

- Case 2: Covariate Missingness - Time-varying covariates MNAR

- Case 3: Patient-specific Missingness - Individual missing patterns

- Case 4: Dropout - Permanent dropout MNAR

### 3. Methods Implemented
- Complete Case Analysis - Deletes missing rows

- Multiple Imputation (MICE) - 50-500 imputations with 2l.pan

- Selection Model - Joint outcome & missingness (brms + XGBoost)

- Pattern Mixture Model - Stratified by missing pattern

- LOCF - Last observation carried forward

### 4. Analysis Pipeline
- Fit GLMMs on each imputed dataset

- Pool results using Rubin's rules

- Calculate bias, efficiency, coverage, RMSE

- Score methods (40% bias, 30% efficiency, 20% coverage, 10% RMSE)

### 5. Sensitivity Analyses
- Delta-adjustment - Tipping point analysis for MNAR strength

- Bootstrap stability - Simulated sampling variability

### 6. Visualization
- Treatment effect forest plot

- Bias heatmap

- Method ranking chart

- Bias-variance tradeoff bubble plot

- Coverage vs efficiency dual-axis plot
 
- Top 3 methods comparison

### 7. Output
- CSV files with all metrics

- RData saved models

- Publication-ready plots

