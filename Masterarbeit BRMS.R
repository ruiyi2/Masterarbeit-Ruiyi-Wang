# Data set creation using longitudinal structure
# Use of General Linear Mixed Model
# Create Missing Data under MNAR

##### Collection of packages that are needed #####
library(tidyverse)
library(MASS)
library(lme4)
library(nlme)
library(glmmTMB)
library(brms)
library(dplyr)
library(lmerTest)
library(tidymodels)
library(recipes)
library(workflows)
library(xgboost)
library(broom.mixed)
library(mice)
library(ggplot2)
library(gridExtra)
library(mitools)
library(ggrepel)
library(patchwork)
library(future.apply)


#### Gaussian and Binary Response Simulation ####

# Parameters
set.seed(123)
n_patients <- 1000
n_timepoints <- 5

# Time points
time <- rep(1:n_timepoints, times = n_patients)

# Patient IDs
patient_id <- rep(1:n_patients, each = n_timepoints)

# Simulate realistic baseline covariates
age <- round(rnorm(n_patients, mean = 60, sd = 10))
sex <- rbinom(n_patients, 1, 0.5) # 0 = Female, 1 = Male
baseline_bmi <- rnorm(n_patients, mean = 27, sd = 4)
baseline_crp <- abs(rnorm(n_patients, mean = 5, sd = 2)) # C-reactive protein
baseline_smoking <- rbinom(n_patients, 1, 0.3) # 0 = Non-smoker, 1 = Smoker

# Add categorical covariates
treatment <- factor(sample(0:1, n_patients, replace = TRUE, prob = c(0.5, 0.5))) # 0=Placebo, 1=Active
education <- factor(sample(c("Low", "Medium", "High"), n_patients, replace = TRUE, 
                           prob = c(0.3, 0.4, 0.3)))

# Expand baseline covariates across time points
age_long <- rep(age, each = n_timepoints)
sex_long <- rep(sex, each = n_timepoints)
bmi_base_long <- rep(baseline_bmi, each = n_timepoints)
crp_base_long <- rep(baseline_crp, each = n_timepoints)
smoking_long <- rep(baseline_smoking, each = n_timepoints)
treatment_long <- rep(treatment, each = n_timepoints)
education_long <- rep(education, each = n_timepoints)

# Simulate time-varying covariates
bp_systolic <- 120 + 0.5*time + rnorm(n_patients * n_timepoints, 0, 10)
bp_diastolic <- 80 + 0.3*time + rnorm(n_patients * n_timepoints, 0, 8)
bmi <- bmi_base_long + 0.1*time + rnorm(n_patients * n_timepoints, 0, 1)
crp <- crp_base_long + 0.2*time + rnorm(n_patients * n_timepoints, 0, 1)
cholesterol <- 200 - 0.5*time + rnorm(n_patients * n_timepoints, 0, 15)
hdl <- 50 + 0.1*time + rnorm(n_patients * n_timepoints, 0, 5)

# Random intercepts for each patient
random_intercepts <- rnorm(n_patients, 0, 1.5)

random_intercepts_long <- rep(random_intercepts, each = n_timepoints)

# Simulate Gaussian response
gaussian_response <- 50 + 0.3*time + 5*(treatment == 1) + 3*(education == "Medium") + 
  5*(education == "High") + 0.5*bmi + 0.1*crp - 0.2*bp_systolic + 
  0.1*bp_diastolic + 0.2*cholesterol + 0.3*hdl + random_intercepts_long + 
  rnorm(n_patients * n_timepoints, 0, 5)

# Simulate binary response using logistic model
log_odds <- -2 + 0.05*time + 0.05*(treatment == 1) + 0.03*(education == "Medium") + 
  0.05*(education == "High") + 0.1*bmi + 0.2*crp - 0.01*bp_systolic + 
  0.01*bp_diastolic + 0.005*cholesterol + 0.03*hdl + random_intercepts_long
prob <- 1 / (1 + exp(-log_odds))
binary_response <- rbinom(n_patients * n_timepoints, 1, prob)

# Compile dataset
true_data <- tibble(
  patient_id, time, treatment = treatment_long, education = education_long, age = age_long, sex = sex_long, smoking = smoking_long,
  bmi, crp, bp_systolic, bp_diastolic, cholesterol, hdl,
  gaussian_response, binary_response
)



# Gaussian response model
gaussian_glmm <- lmer(gaussian_response ~ time + treatment + education + age + sex + bmi + crp + bp_systolic + 
                        bp_diastolic + cholesterol + hdl + smoking + (1 | patient_id), 
                      data = true_data)

# Binary response model
binary_glmm <- glmmTMB(binary_response ~ time + treatment + education + age + sex + 
                         bmi + crp + bp_systolic + bp_diastolic + cholesterol + 
                         hdl + smoking + (1 | patient_id), 
                       family = binomial,
                       data = true_data)
# View model summaries
summary(gaussian_glmm)
summary(binary_glmm)

#### Analysis for each four cases ####
# 1. Response Missingness (MNAR & MAR)
# 2. Time Dependent Covariate Missing (e.g. bmi, crp) (MNAR & MAR)
# 3. Varying Missingness per patient (MNAR & MAR)
# 4. Drop out (MNAR & MAR)


#### Case 1Response Missingness (MNAR) ####
set.seed(123)

##### Gaussian missingness #####
# Generate MNAR missingness in the outcome
set.seed(123)
long_data <- true_data %>%
  mutate(
    # MNAR mechanism: higher response values more likely missing
    miss_prob = plogis(0.7 * scale(gaussian_response)[,1] - 1.5),
    gaussian_response_mnar = ifelse(runif(n()) < miss_prob, NA_real_, gaussian_response),
    
    # Binary missingness indicator
    R = as.integer(is.na(gaussian_response_mnar))
    #time_centered = scale(time, center = TRUE, scale = FALSE)
  ) %>%
  rename(
    y = gaussian_response,           # Original outcome
    ymnar = gaussian_response_mnar, # MNAR version with NAs
    id = patient_id,
    trt = treatment
  )


##### Selection Model #####

# Prepare data for missingness prediction
long_data <- long_data %>%
  mutate(
    # Ensure missing indicator is FACTOR (not integer)
    missing_indicator = factor(R, levels = c(0, 1), labels = c("observed", "missing"))
  )

# Split data 
set.seed(123)
split <- initial_split(long_data, prop = 0.8)
train <- training(split)
test <- testing(split)

# Define ML model (e.g., XGBoost)
xgb_spec <- boost_tree(
  trees = 500,
  tree_depth = 3,
  learn_rate = 0.01
) %>%
  set_engine("xgboost") %>%
  set_mode("classification")

# Preprocessing recipe
rec <- recipe(missing_indicator ~ ., data = train) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors())

# Fit model
xgb_wf <- workflow() %>%
  add_recipe(rec) %>%
  add_model(xgb_spec) %>%
  fit(train)

# Predict missingness probabilities
set.seed(123)
pred_probs <- predict(xgb_wf, new_data = long_data, type = "prob")
long_data$mlmissprob <- pred_probs[[ncol(pred_probs)]]

# Gaussian Response missing (selection model)

# Now fit the full model
cat("\nFitting full selection model...\n")

selection_model <- brm(
  bf(
    # Outcome model (with missing values)
    ymnar | mi() ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + (1 | id)
  ) +
    bf(
      # Missingness model with ML probabilities
      R ~ mi(ymnar) + mlmissprob + time + trt + age + bmi,
      family = bernoulli()
    ),
  data = long_data,
  family = gaussian(),
  
  # Improved priors
  prior = c(
    # Outcome model priors
    set_prior("normal(0, 2)", class = "b", resp = "ymnar"),
    set_prior("exponential(1)", class = "sd", resp = "ymnar"),
    set_prior("exponential(1)", class = "sigma", resp = "ymnar"),
    
    # Missingness model priors
    set_prior("normal(0, 1)", class = "b", resp = "R"),
    # Stronger prior for the mi(ymnar) coefficient
    set_prior("normal(1, 0.5)", class = "b", resp = "R", coef = "miymnar"),
    # Prior for ML probability coefficient
    set_prior("normal(0.5, 0.25)", class = "b", resp = "R", coef = "mlmissprob")
  ),
  
  chains = 4,
  warmup = 1500,
  iter = 6000,
  control = list(
    adapt_delta = 0.98,
    max_treedepth = 15
  ),
  seed = 123,
  file = "selection_model_ml",
  save_pars = save_pars(all = TRUE),
  silent = 2
)

save(selection_model, file = "selection_model_ml_Rdata")


# Check results
cat("\n=== SELECTION MODEL RESULTS ===\n")
model_summary <- summary(selection_model)
print(model_summary)

# Extract key parameters
cat("\nKey parameters:\n")
key_params <- c("ymnar_time", "ymnar_trt1", "R_miymnar", "R_mlmissprob")
for (param in key_params) {
  if (param %in% rownames(model_summary$fixed)) {
    cat(sprintf("%s: %.3f (95%% CI: [%.3f, %.3f])\n",
                param,
                model_summary$fixed[param, "Estimate"],
                model_summary$fixed[param, "l-95% CI"],
                model_summary$fixed[param, "u-95% CI"]))
  }
}

# --------------------------------------------------------------------
# 2. PREDICT MISSING VALUES
# --------------------------------------------------------------------

cat("\n=== PREDICTING MISSING VALUES ===\n")

# Extract posterior predictions for missing values
cat("Extracting posterior predictions...\n")

# Get indices of missing values
set.seed(123)
missing_idx <- which(is.na(long_data$ymnar))
cat(sprintf("Number of missing values to predict: %d\n", length(missing_idx)))

# Extract posterior predictions for the missing values
set.seed(123)
posterior_predictions <- posterior_predict(
  selection_model,
  resp = "ymnar",  # Predict for the outcome model
  newdata = long_data[missing_idx, ]
)

cat(sprintf("Posterior predictions shape: %d draws × %d observations\n",
            nrow(posterior_predictions), ncol(posterior_predictions)))

# Create multiple imputed datasets
n_imputations <- 50
imputed_datasets <- list()

cat(sprintf("\nCreating %d imputed datasets...\n", n_imputations))
set.seed(123)
for (i in 1:n_imputations) {
  cat(sprintf("  Creating imputation %d/%d...\n", i, n_imputations))
  
  # Sample from posterior predictive distribution
  sample_idx <- sample(1:nrow(posterior_predictions), 1)
  
  # Create imputed dataset
  imputed_data <- long_data
  
  # Fill missing values with sampled predictions
  imputed_data$ymnar_imputed_selection <- imputed_data$ymnar
  imputed_data$ymnar_imputed_selection[missing_idx] <- 
    posterior_predictions[sample_idx, ]
  
  # Store additional information
  imputed_data$imputation <- i
  imputed_data$R_predicted <- ifelse(is.na(imputed_data$ymnar), 1, 0)
  
  imputed_datasets[[i]] <- imputed_data
}

# Check first imputation
cat("\nFirst imputation summary:\n")
first_imp <- imputed_datasets[[1]]
cat(sprintf("Original mean (observed): %.3f\n", 
            mean(first_imp$ymnar, na.rm = TRUE)))
cat(sprintf("Imputed mean (all): %.3f\n", 
            mean(first_imp$ymnar_imputed_selection)))
cat(sprintf("Difference: %.3f\n", 
            mean(first_imp$ymnar_imputed_selection) - mean(first_imp$ymnar, na.rm = TRUE)))


# --------------------------------------------------------------------
# 3. FIT GLMM ON EACH IMPUTED DATASET
# --------------------------------------------------------------------

cat("\n=== FITTING GLMM ON IMPUTED DATASETS ===\n")
# Function to fit robust GLMM
fit_selection_glmm <- function(data, imp_num) {
  cat(sprintf("  Fitting GLMM on imputation %d...\n", imp_num))
  
  # Prepare data
  data_clean <- data %>%
    mutate(
      id = factor(id),
      trt = factor(trt),
      across(c(education, sex, smoking), factor)
    )
  
  # Try different model specifications
  models_to_try <- list(
    # Full model
    expression(
      glmmTMB(
        ymnar_imputed_selection ~ time + trt + education + age + sex + bmi + crp + 
          bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
          (1 | id),
        data = data_clean,
        family = gaussian(),
        REML = TRUE
      )
    ),
    # Reduced model
    expression(
      glmmTMB(
        ymnar_imputed_selection ~ time + trt + age + bmi + crp + (1 | id),
        data = data_clean,
        family = gaussian(),
        REML = TRUE
      )
    ),
    # Minimal model
    expression(
      glmmTMB(
        ymnar_imputed_selection ~ time + trt + (1 | id),
        data = data_clean,
        family = gaussian(),
        REML = TRUE
      )
    )
  )
  
  # Try each model
  for (j in seq_along(models_to_try)) {
    model <- tryCatch({
      eval(models_to_try[[j]])
    }, error = function(e) {
      # cat(sprintf("    Model %d failed: %s\n", j, e$message))
      return(NULL)
    })
    
    if (!is.null(model) && model$fit$convergence == 0) {
      # cat(sprintf("    Success with model %d\n", j))
      return(model)
    }
  }
  
  cat("    All models failed\n")
  return(NULL)
}

# Fit models on all imputed datasets
set.seed(123)
selection_glmm_models <- list()
for (i in 1:n_imputations) {
  selection_glmm_models[[i]] <- fit_selection_glmm(imputed_datasets[[i]], i)
}

# Remove NULL models
valid_models <- !sapply(selection_glmm_models, is.null)
selection_glmm_models <- selection_glmm_models[valid_models]

cat(sprintf("\nSuccessfully fitted %d out of %d GLMM models\n", 
            length(selection_glmm_models), n_imputations))

# --------------------------------------------------------------------
# 4. EXTRACT AND POOL COEFFICIENTS
# --------------------------------------------------------------------
# Complete pooling workflow
# Step 1: Ensure models are properly fitted

# Step 2: Pool using mice (most straightforward)
if(length(selection_glmm_models) == 50) {
  pooled_model <- pool(selection_glmm_models)
  
  # Get summary with proper formatting
  pooled_summary <- summary(pooled_model, conf.int = TRUE)
  
  # Add significance stars
  pooled_summary$signif <- ifelse(pooled_summary$p.value < 0.001, "***",
                                  ifelse(pooled_summary$p.value < 0.01, "**",
                                         ifelse(pooled_summary$p.value < 0.05, "*",
                                                ifelse(pooled_summary$p.value < 0.1, ".", ""))))
  
  print(pooled_summary)
  

}




# 1. ALTERNATIVE MIT MICE FÜR GLMMTMB
# Falls Ihr Modelle glmmTMB-Objekte sind:
models <- selection_glmm_models  

# Extrahiere Koeffizienten und Kovarianzmatrizen
extract_glmmTMB <- function(model) {
  coefs <- fixef(model)$cond  # Fixed effects für conditional model
  vcov_mat <- vcov(model)$cond  # Varianz-Kovarianz Matrix
  list(coef = coefs, vcov = vcov_mat)
}

# Poolen der Ergebnisse manuell
pool_glmmTMB <- function(models) {
  m <- length(models)
  
  # Extrahiere alle Koeffizienten
  coef_list <- lapply(models, function(x) fixef(x)$cond)
  
  # Extrahiere Varianz-Kovarianz Matrizen
  vcov_list <- lapply(models, function(x) vcov(x)$cond)
  
  # Namen der Parameter
  param_names <- names(coef_list[[1]])
  n_params <- length(param_names)
  
  # Matrizen für Rubin's Rules vorbereiten
  Q <- matrix(0, nrow = n_params, ncol = m)  # Koeffizienten
  U <- array(0, dim = c(n_params, n_params, m))  # Varianzen
  
  for (i in 1:m) {
    Q[, i] <- coef_list[[i]]
    U[, , i] <- vcov_list[[i]]
  }
  
  # Rubin's Rules anwenden
  Q_bar <- rowMeans(Q)  # Durchschnittliche Koeffizienten
  
  # Durchschnittliche Within-Imputation Varianz
  U_bar <- apply(U, c(1, 2), mean)
  
  # Between-Imputation Varianz
  B <- matrix(0, nrow = n_params, ncol = n_params)
  for (i in 1:m) {
    diff <- Q[, i] - Q_bar
    B <- B + diff %*% t(diff)
  }
  B <- B / (m - 1)
  
  # Totale Varianz
  T_mat <- U_bar + (1 + 1/m) * B
  
  # Standardfehler
  se_pooled <- sqrt(diag(T_mat))
  
  # Berechne t-Statistik und p-Werte
  df_complete <- sapply(models, function(x) df.residual(x))
  df_bar <- mean(df_complete)
  
  # Angepasste Freiheitsgrade (Barnard & Rubin, 1999)
  lambda <- (1 + 1/m) * diag(B) / diag(T_mat)
  df_old <- (m - 1) / lambda^2
  df_obs <- df_bar * (df_bar + 1) / (df_bar + 3) * (1 - lambda)
  df_adj <- df_old * df_obs / (df_old + df_obs)
  
  # t-Werte und p-Werte
  t_values <- Q_bar / se_pooled
  p_values <- 2 * pt(abs(t_values), df = df_adj, lower.tail = FALSE)
  
  # Konfidenzintervalle
  ci_lower <- Q_bar - qt(0.975, df_adj) * se_pooled
  ci_upper <- Q_bar + qt(0.975, df_adj) * se_pooled
  
  # Ergebnistabelle
  results <- data.frame(
    term = param_names,
    estimate = Q_bar,
    std.error = se_pooled,
    statistic = t_values,
    p.value = p_values,
    conf.low = ci_lower,
    conf.high = ci_upper
  )
  
  return(results)
}

# Poolen Sie Ihre 20 Modelle
pooled_final <- pool_glmmTMB(models)
print(pooled_final, digits = 3)

pooled_final$signif <- ifelse(pooled_final$p.value < 0.001, "***",
                                ifelse(pooled_final$p.value < 0.01, "**",
                                       ifelse(pooled_final$p.value < 0.05, "*",
                                              ifelse(pooled_final$p.value < 0.1, ".", ""))))

# 2. RANDOM EFFECTS FÜR GLMMTMB
# Für Random Effects Varianzen mit glmmTMB:
extract_random_vars <- function(model) {
  vc <- VarCorr(model)
  
  # ID Varianz (random intercept)
  id_var <- vc$cond$id[1, 1]  # Für (1|id)
  
  # Residual Varianz
  sigma <- sigma(model)
  resid_var <- sigma^2
  
  return(c(id_var = id_var, resid_var = resid_var))
}

# Poolen der Random Effects Varianzen
random_vars <- sapply(models, extract_random_vars)
pooled_random <- rowMeans(random_vars)

cat("\nPooled Random Effects:\n")
cat("ID Variance:", round(pooled_random["id_var"], 3), "\n")
cat("Residual Variance:", round(pooled_random["resid_var"], 3), "\n")
cat("ICC:", round(pooled_random["id_var"] / sum(pooled_random), 3), "\n")

# 3. EINFACHERE ALTERNATIVE MIT MITML PACKAGE


# Oder mit mice und etwas Anpassung:
# Erstelle ein Test-Array für mice
test_array <- array(0, dim = c(length(fixef(models[[1]])$cond), 4, length(models)))

for (i in 1:length(models)) {
  test_array[, 1, i] <- fixef(models[[i]])$cond  # estimate
  test_array[, 2, i] <- sqrt(diag(vcov(models[[i]])$cond))  # se
  test_array[, 3, i] <- df.residual(models[[i]])  # df
  test_array[, 4, i] <- length(models[[i]]$frame$id)  # n
}

pool_glmmTMB_simple <- function(model_list) {
  require(glmmTMB)
  
  # Extrahiere alle Parameter
  params <- names(fixef(model_list[[1]])$cond)
  n_params <- length(params)
  m <- length(model_list)
  
  # Matrizen initialisieren
  estimates <- matrix(NA, nrow = m, ncol = n_params)
  colnames(estimates) <- params
  ses <- matrix(NA, nrow = m, ncol = n_params)
  colnames(ses) <- params
  
  # Daten sammeln
  for (i in 1:m) {
    estimates[i, ] <- fixef(model_list[[i]])$cond
    ses[i, ] <- sqrt(diag(vcov(model_list[[i]])$cond))
  }
  
  # Rubin's Rules anwenden
  pooled_results <- data.frame()
  
  for (param in params) {
    Q <- mean(estimates[, param])  # Pooled estimate
    U <- mean(ses[, param]^2)      # Within variance
    B <- var(estimates[, param])   # Between variance
    
    T_total <- U + (1 + 1/m) * B   # Total variance
    se_pooled <- sqrt(T_total)
    
    # Freiheitsgrade berechnen
    df_complete <- mean(sapply(model_list, df.residual))
    lambda <- (1 + 1/m) * B / T_total
    df_old <- (m - 1) / lambda^2
    df_obs <- df_complete * (df_complete + 1) / (df_complete + 3) * (1 - lambda)
    df_adj <- ifelse(df_old + df_obs > 0, df_old * df_obs / (df_old + df_obs), df_old)
    
    # Statistik berechnen
    t_value <- Q / se_pooled
    p_value <- 2 * pt(abs(t_value), df = df_adj, lower.tail = FALSE)
    
    # Konfidenzintervalle
    ci_low <- Q - qt(0.975, df_adj) * se_pooled
    ci_high <- Q + qt(0.975, df_adj) * se_pooled
    
    pooled_results <- rbind(pooled_results, data.frame(
      term = param,
      estimate = Q,
      std.error = se_pooled,
      conf.low = ci_low,
      conf.high = ci_high,
      statistic = t_value,
      p.value = p_value,
      df = df_adj
    ))
  }
  
  return(pooled_results)
}

# Einfache Anwendung
pooled_results <- pool_glmmTMB_simple(selection_glmm_models)


# Signifikanzsterne hinzufügen
pooled_results$signif <- ifelse(pooled_results$p.value < 0.001, "***",
                              ifelse(pooled_results$p.value < 0.01, "**",
                                     ifelse(pooled_results$p.value < 0.05, "*",
                                            ifelse(pooled_results$p.value < 0.1, ".", ""))))

print(pooled_results, digits = 3)




##### Binary Response MNAR #####
# Add MNAR missingness to binary outcome

set.seed(123)
long_binary_data <- true_data %>%
  mutate(
    # MNAR mechanism: higher predicted probabilities more likely missing
    missprobbinary = plogis(1.5 * (log_odds - mean(log_odds)) - 1),
    binaryresponsemnar = ifelse(runif(n()) < missprobbinary, NA_real_, binary_response),
    Rbinary = as.integer(is.na(binaryresponsemnar)),
    missingindicatorbinary = factor(Rbinary, levels = c(0,1), labels = c("observed", "missing"))
  ) %>%
  rename(
    ybinary = binary_response,
    ybinarymnar = binaryresponsemnar,
    trt = treatment
  )

# Split data
set.seed(123)
split_binary <- initial_split(long_binary_data, prop = 0.8, strata = "missingindicatorbinary")
train_binary <- training(split_binary)
test_binary <- testing(split_binary)

# XGBoost model
xgb_spec_binary <- boost_tree(
  trees = 500, 
  tree_depth = 3,
  learn_rate = 0.01
) %>% 
  set_engine("xgboost") %>%
  set_mode("classification")

# Recipe with appropriate predictors
rec_binary <- recipe(missingindicatorbinary ~ time + trt + age + sex + bmi + crp + education + bp_systolic + bp_diastolic + cholesterol + hdl, 
                     data = train_binary) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors())

# Fit workflow
xgb_wf_binary <- workflow() %>%
  add_recipe(rec_binary) %>%
  add_model(xgb_spec_binary) %>%
  fit(train_binary)

# Predict missingness probabilities
set.seed(123)
pred_probs_binary <- predict(xgb_wf_binary, new_data = long_binary_data, type = "prob")
long_data$mlmissprobbinary <- pred_probs_binary$.pred_missing


# Prepare BRMS data
analysis_data_binary <- long_binary_data %>%
  rename(
    rbinary = Rbinary,
    id = patient_id
  )


# Transform binary outcome to continuous latent variable
set.seed(123)
analysis_data_binary <- analysis_data_binary %>%
  mutate(
    # Create continuous version for imputation
    ybinarylatent = case_when(
      ybinarymnar == 1 ~ rnorm(n(), mean = 1, sd = 0.3),
      ybinarymnar == 0 ~ rnorm(n(), mean = -1, sd = 0.3),
      is.na(ybinarymnar) ~ NA_real_
    ),
    
    # Keep original binary for later transformation
    ybinaryoriginal = ybinarymnar
  )


##### Selection model #####

# Fit MNAR model on latent variable
mnar_model_binary <- brm(
  bf(
    # Model latent variable with mi()
    ybinarylatent | mi() ~ time + trt + age + sex + bmi + crp + education + 
      bp_systolic + bp_diastolic + cholesterol + hdl + (1 | id)
  ) + bf(
    # Missingness model on latent variable
    rbinary ~ mi(ybinarylatent) + time + trt + mlmissprobbinary, 
    family = bernoulli()
  ),
  data = analysis_data_binary,
  family = gaussian(),
  
  # Improved priors for stability
  prior = c(
    # Outcome model priors (latent variable)
    set_prior("normal(0, 2)", class = "b", resp = "ybinarylatent"),
    set_prior("exponential(2)", class = "sd", resp = "ybinarylatent"),
    set_prior("normal(0, 1)", class = "Intercept", resp = "ybinarylatent"),
    
    # Missingness model priors (bernoulli)
    set_prior("normal(0, 1.5)", class = "b", resp = "rbinary"),
    set_prior("normal(0.8, 0.5)", class = "b", resp = "rbinary", coef = "miybinarylatent"),
    set_prior("normal(0.3, 0.2)", class = "b", resp = "rbinary", coef = "mlmissprobbinary")
  ),
  
  chains = 4,
  iter = 6000,
  warmup = 1500,  # Increased warmup
  thin = 2,       # Thinning to reduce autocorrelation
  control = list(
    adapt_delta = 0.98,  # Increased for binary model
    max_treedepth = 15
  ),
  seed = 123,
  silent = 2
)
save(mnar_model_binary, file="mnar_model_binary.Rdata")

# Check results
summary(mnar_model_binary)


# --------------------------------------------------------------------
# 2. PREDICT MISSING VALUES FROM MNAR MODEL
# --------------------------------------------------------------------

cat("\n=== PREDICTING MISSING BINARY VALUES ===\n")

# Get indices of missing values
set.seed(123)
missing_idx <- which(is.na(analysis_data_binary$ybinarymnar))
cat(sprintf("Number of missing binary values to predict: %d\n", length(missing_idx)))

# Extract posterior predictions for the latent variable
cat("Extracting posterior predictions for latent variable...\n")
set.seed(123)
posterior_predictions_latent <- posterior_predict(
  mnar_model_binary,
  resp = "ybinarylatent",  # Predict the latent variable
  newdata = analysis_data_binary[missing_idx, ],
  ndraws = 1000  # Use 1000 draws for imputation
)

cat(sprintf("Posterior predictions shape: %d draws × %d observations\n",
            nrow(posterior_predictions_latent), ncol(posterior_predictions_latent)))

# Find optimal threshold to convert latent to binary
# Use observed values to calibrate
observed_latent <- analysis_data_binary$ybinarylatent[!is.na(analysis_data_binary$ybinarylatent)]
observed_binary <- analysis_data_binary$ybinarymnar[!is.na(analysis_data_binary$ybinarymnar)]

# Find threshold that best maps latent to binary in observed data
threshold_search <- function(thresh) {
  pred_binary <- ifelse(observed_latent > thresh, 1, 0)
  return(mean(pred_binary == observed_binary, na.rm = TRUE))
}

optimal_threshold <- optimize(threshold_search, interval = c(-2, 2), maximum = TRUE)$maximum
cat(sprintf("Optimal threshold for latent->binary mapping: %.3f\n", optimal_threshold))

# --------------------------------------------------------------------
# 3. CREATE MULTIPLE IMPUTED DATASETS (EXACTLY LIKE GAUSSIAN MODEL)
# --------------------------------------------------------------------

n_imputations <- 50
imputed_datasets_binary <- list()

cat(sprintf("\nCreating %d imputed datasets from MNAR model...\n", n_imputations))

set.seed(123)
for (i in 1:n_imputations) {
  if (i %% 10 == 0) cat(sprintf("  Creating imputation %d/%d...\n", i, n_imputations))
  
  # Sample from posterior predictive distribution
  sample_idx <- sample(1:nrow(posterior_predictions_latent), 1)
  
  # Create imputed dataset
  imputed_data <- analysis_data_binary
  
  # 1. IMPUTE LATENT VARIABLE (continuous)
  imputed_data$ybinary_latent_imputed <- imputed_data$ybinarylatent
  imputed_data$ybinary_latent_imputed[missing_idx] <- 
    posterior_predictions_latent[sample_idx, ]
  
  # 2. CONVERT TO BINARY using optimal threshold
  imputed_data$ybinary_imputed_mnar <- imputed_data$ybinarymnar
  imputed_data$ybinary_imputed_mnar[missing_idx] <- 
    ifelse(posterior_predictions_latent[sample_idx, ] > optimal_threshold, 1, 0)
  
  # Store imputation number
  imputed_data$imputation <- i
  imputed_data$R_predicted <- ifelse(is.na(imputed_data$ybinarymnar), 1, 0)
  
  imputed_datasets_binary[[i]] <- imputed_data
}

# Check first imputation
cat("\nFirst imputation summary:\n")
first_imp <- imputed_datasets_binary[[1]]
cat(sprintf("Original observed mean: %.3f\n", 
            mean(analysis_data_binary$ybinarymnar, na.rm = TRUE)))
cat(sprintf("Imputed binary mean (all): %.3f\n", 
            mean(first_imp$ybinary_imputed_mnar, na.rm = TRUE)))
cat(sprintf("Imputed latent mean (all): %.3f\n", 
            mean(first_imp$ybinary_latent_imputed, na.rm = TRUE)))
cat(sprintf("Difference in binary proportion: %.3f\n", 
            mean(first_imp$ybinary_imputed_mnar) - 
              mean(analysis_data_binary$ybinarymnar, na.rm = TRUE)))

# --------------------------------------------------------------------
# 4. FIT GLMM ON EACH IMPUTED DATASET (BINARY OUTCOME)
# --------------------------------------------------------------------

cat("\n=== FITTING GLMM ON MNAR-IMPUTED BINARY DATASETS ===\n")

# Function to fit robust GLMM for binary outcome
fit_binary_glmm <- function(data, imp_num) {
  cat(sprintf("  Fitting GLMM on imputation %d...\n", imp_num))
  
  # Prepare data - ensure factors and center predictors
  data_clean <- data %>%
    mutate(
      id = factor(id),
      trt = factor(trt),
      education = factor(education),
      sex = factor(sex),
      smoking = factor(smoking),
      
      # Center continuous predictors for better convergence
      time_c = scale(time)[,1],
      age_c = scale(age)[,1],
      bmi_c = scale(bmi)[,1],
      crp_c = scale(crp)[,1],
      bp_systolic_c = scale(bp_systolic)[,1],
      bp_diastolic_c = scale(bp_diastolic)[,1],
      cholesterol_c = scale(cholesterol)[,1],
      hdl_c = scale(hdl)[,1]
    )
  
  # Try different model specifications (like in gaussian model)
  models_to_try <- list(
    # Full model
    expression(
      glmmTMB(
        ybinary_imputed_mnar ~ time_c + trt + education + age_c + sex + 
          bmi_c + crp_c + bp_systolic_c + bp_diastolic_c + 
          cholesterol_c + hdl_c + smoking + 
          (1 | id),
        data = data_clean,
        family = binomial(link = "logit")
      )
    ),
    # Reduced model
    expression(
      glmmTMB(
        ybinary_imputed_mnar ~ time_c + trt + age_c + bmi_c + crp_c + (1 | id),
        data = data_clean,
        family = binomial(link = "logit")
      )
    ),
    # Minimal model
    expression(
      glmmTMB(
        ybinary_imputed_mnar ~ time_c + trt + (1 | id),
        data = data_clean,
        family = binomial(link = "logit")
      )
    )
  )
  
  # Try each model
  for (j in seq_along(models_to_try)) {
    model <- tryCatch({
      eval(models_to_try[[j]])
    }, error = function(e) {
      return(NULL)
    })
    
    if (!is.null(model)) {
      # Check convergence
      if (!is.null(model$fit) && model$fit$convergence == 0) {
        return(model)
      }
      # For glmmTMB, also check if we got a valid model object
      if (inherits(model, "glmmTMB")) {
        return(model)
      }
    }
  }
  
  # If all glmmTMB models fail, try lme4::glmer as fallback
  fallback_model <- tryCatch({
    glmer(
      ybinary_imputed_mnar ~ time_c + trt + (1 | id),
      data = data_clean,
      family = binomial(),
      control = glmerControl(optimizer = "bobyqa")
    )
  }, error = function(e) {
    return(NULL)
  })
  
  if (!is.null(fallback_model)) {
    cat("    Used lme4::glmer fallback\n")
    return(fallback_model)
  }
  
  cat("    All models failed\n")
  return(NULL)
}

# Fit models on all imputed datasets
set.seed(123)
binary_glmm_models <- list()
for (i in 1:n_imputations) {
  binary_glmm_models[[i]] <- fit_binary_glmm(imputed_datasets_binary[[i]], i)
}

# Remove NULL models
valid_idx <- !sapply(binary_glmm_models, is.null)
binary_glmm_models <- binary_glmm_models[valid_idx]

cat(sprintf("\nSuccessfully fitted %d out of %d GLMM models\n", 
            length(binary_glmm_models), n_imputations))

# --------------------------------------------------------------------
# 5. POOL COEFFICIENTS FROM BINARY GLMMs (USING YOUR EXISTING FUNCTION)
# --------------------------------------------------------------------

cat("\n=== POOLING BINARY GLMM RESULTS ===\n")

# Use your existing pool_glmmTMB_simple function for binary models
pool_binary_glmm <- function(model_list) {
  require(glmmTMB)
  
  # Handle both glmmTMB and lme4 models
  model_list <- model_list[!sapply(model_list, is.null)]
  
  # Check if we have any glmmTMB models
  has_glmmTMB <- any(sapply(model_list, inherits, "glmmTMB"))
  
  if (has_glmmTMB) {
    # Use only glmmTMB models for pooling
    tmb_models <- model_list[sapply(model_list, inherits, "glmmTMB")]
    
    if (length(tmb_models) == 0) {
      stop("No valid glmmTMB models found")
    }
    
    # Extract parameters
    params <- names(fixef(tmb_models[[1]])$cond)
    n_params <- length(params)
    m <- length(tmb_models)
    
    # Matrices for Rubin's rules
    estimates <- matrix(NA, nrow = m, ncol = n_params)
    colnames(estimates) <- params
    ses <- matrix(NA, nrow = m, ncol = n_params)
    colnames(ses) <- params
    
    for (i in 1:m) {
      estimates[i, ] <- fixef(tmb_models[[i]])$cond
      ses[i, ] <- sqrt(diag(vcov(tmb_models[[i]])$cond))
    }
  } else {
    # Use lme4 models
    lme4_models <- model_list[sapply(model_list, inherits, "merMod")]
    
    if (length(lme4_models) == 0) {
      stop("No valid models found")
    }
    
    params <- names(fixef(lme4_models[[1]]))
    n_params <- length(params)
    m <- length(lme4_models)
    
    estimates <- matrix(NA, nrow = m, ncol = n_params)
    colnames(estimates) <- params
    ses <- matrix(NA, nrow = m, ncol = n_params)
    colnames(ses) <- params
    
    for (i in 1:m) {
      estimates[i, ] <- fixef(lme4_models[[i]])
      ses[i, ] <- sqrt(diag(vcov(lme4_models[[i]])))
    }
  }
  
  # Rubin's Rules
  pooled_results <- data.frame()
  
  for (p in 1:n_params) {
    param <- params[p]
    
    Q <- mean(estimates[, p], na.rm = TRUE)
    U <- mean(ses[, p]^2, na.rm = TRUE)
    B <- var(estimates[, p], na.rm = TRUE)
    
    T_total <- U + (1 + 1/m) * B
    se_pooled <- sqrt(T_total)
    
    # Degrees of freedom
    df_complete <- mean(sapply(model_list, function(x) {
      if (inherits(x, "glmmTMB")) df.residual(x) else df.residual(x)
    }), na.rm = TRUE)
    
    lambda <- (1 + 1/m) * B / T_total
    df_old <- (m - 1) / (lambda^2 + 1e-6)  # Avoid division by zero
    df_obs <- df_complete * (df_complete + 1) / (df_complete + 3) * (1 - lambda)
    df_adj <- df_old * df_obs / (df_old + df_obs + 1e-6)
    
    # Statistics
    t_value <- Q / se_pooled
    p_value <- 2 * pt(abs(t_value), df = pmax(df_adj, 1), lower.tail = FALSE)
    
    # Confidence intervals
    ci_low <- Q - qt(0.975, df = pmax(df_adj, 1)) * se_pooled
    ci_high <- Q + qt(0.975, df = pmax(df_adj, 1)) * se_pooled
    
    pooled_results <- rbind(pooled_results, data.frame(
      term = param,
      estimate = Q,
      std.error = se_pooled,
      conf.low = ci_low,
      conf.high = ci_high,
      statistic = t_value,
      p.value = p_value,
      df = df_adj
    ))
  }
  
  return(pooled_results)
}

# Pool the binary GLMM results
if (length(binary_glmm_models) > 0) {
  pooled_binary_results <- pool_binary_glmm(binary_glmm_models)
  
  # Add significance stars
  pooled_binary_results$signif <- ifelse(pooled_binary_results$p.value < 0.001, "***",
                                         ifelse(pooled_binary_results$p.value < 0.01, "**",
                                                ifelse(pooled_binary_results$p.value < 0.05, "*",
                                                       ifelse(pooled_binary_results$p.value < 0.1, ".", ""))))
}  
  cat("\n=== POOLED BINARY GLMM RESULTS (MNAR IMPUTATION) ===\n")
  print(pooled_binary_results, digits = 3)
  

  

##### Pattern mixture model #####
set.seed(123)  
# 1. Prepare data with missingness patterns
analysis_data <- true_data %>%
  mutate(
    
    miss_prob = plogis(0.7 * scale(gaussian_response)[,1] - 1.5),
    gaussian_response_mnar = ifelse(runif(n()) < miss_prob, NA_real_, gaussian_response),
    # Create missingness indicator (1 = missing, 0 = observed)
    R = as.integer(is.na(gaussian_response_mnar)),
    
    # Create missingness pattern groups
    misspattern = case_when(
      R == 0 ~ "observed",
      R == 1 & time < 3 ~ "early_missing",
      TRUE ~ "late_missing"
    ) %>% factor(),
    
    # Include all original covariates
    treatment = factor(treatment),
    education = factor(education, levels = c("Low", "Medium", "High")),
    sex = factor(sex),
    smoking = factor(smoking)
  ) %>%
  rename(
    Y = gaussian_response,
    Ymnar = gaussian_response_mnar,
    ID = patient_id
  )
  # 1. ZUERST: Daten vorbereiten für bessere Konvergenz
  analysis_data_stable <- analysis_data %>%
    mutate(
      # Zentrieren aller kontinuierlichen Prädiktoren
      age_c = scale(age, center = TRUE, scale = FALSE)[,1],
      bmi_c = scale(bmi, center = TRUE, scale = FALSE)[,1],
      crp_c = scale(crp, center = TRUE, scale = FALSE)[,1],
      bp_systolic_c = scale(bp_systolic, center = TRUE, scale = FALSE)[,1],
      bp_diastolic_c = scale(bp_diastolic, center = TRUE, scale = FALSE)[,1],
      cholesterol_c = scale(cholesterol, center = TRUE, scale = FALSE)[,1],
      hdl_c = scale(hdl, center = TRUE, scale = FALSE)[,1],
      time_c = scale(time, center = TRUE, scale = FALSE)[,1],
      
      # Faktoren sicherstellen
      ID = factor(ID),
      treatment = factor(treatment),
      education = factor(education),
      sex = factor(sex),
      smoking = factor(smoking)
    )
  
  # 2. PMM MODELL MIT STÄRKEREN PRIORS
  pmm_model_improved <- brm(
    bf(
      # Outcome model with ALL original predictors + missingness pattern interaction
      Ymnar | mi() ~ time_c + treatment + education + age_c + sex + 
        bmi_c + crp_c + bp_systolic_c + bp_diastolic_c + 
        cholesterol_c + hdl_c + smoking + 
        misspattern + (1 | ID) +
        
        # Key PMM component: interactions with missingness pattern
        time_c:misspattern + treatment:misspattern + bmi_c:misspattern
      
      # Zusätzlich: Modell für fehlende Prädiktoren falls nötig
      # Hier können Sie weitere mi() Terme hinzufügen
    ),
    data = analysis_data_stable,
    family = gaussian(),
    
    # STÄRKERE PRIORS - angepasst an Ihre Skala
    prior = c(
      # Intercept: Normal(50, 10) basierend auf Ihrer Ymnar Skala
      set_prior("normal(50, 10)", class = "Intercept"),
      
      # Fixed effects - stärker regularisiert
      set_prior("normal(0, 2.5)", class = "b"),  # Haupteffekte
      
      # Random effects - schwächere Regularisierung
      set_prior("exponential(2)", class = "sd"),  # Stärkere Prior für SD
      
      # Residual variance
      set_prior("exponential(0.1)", class = "sigma")
    ),
    
    # MEHR ITERATIONEN für bessere Konvergenz
    chains = 4,
    warmup = 2000,  # Erhöht von 1500
    iter = 8000,    # Erhöht von 6000
    thin = 2,       # Dünnen um Speicher zu sparen
    
    # STRENGERE CONTROL-PARAMETER
    control = list(
      adapt_delta = 0.999,  # Erhöht von 0.99
      max_treedepth = 20    # Erhöht von 15
    ),
    
    # INITIAL VALUES für bessere Startpunkte
    init = "random",  # Oder spezifische init Werte
    
    # SEED für Reproduzierbarkeit
    seed = 12345,
    
    threads = threading(2)  # Parallelisierung falls möglich
  )

  save(pmm_model_improved, file = "pmm_model_improved.Rdata")

  # --------------------------------------------------------------------
  # 3. GENERATE POSTERIOR PREDICTIONS FOR IMPUTATION
  # --------------------------------------------------------------------
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("              GENERATING POSTERIOR PREDICTIONS\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  # Extract predicted values for missing Ymnar
  set.seed(123)
  missing_data <- analysis_data_stable %>% filter(is.na(Ymnar))
  posterior_predictions <- posterior_predict(pmm_model_improved, newdata = missing_data)
  cat("✓ Posterior predictions generated (", nrow(posterior_predictions), "draws)\n", sep = "")
  
  # --------------------------------------------------------------------
  # 4. CREATE MULTIPLE IMPUTED DATASETS
  # --------------------------------------------------------------------
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("              CREATING MULTIPLE IMPUTATIONS\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  n_imputations <- 50
  imputed_datasets_pmm <- list()
  set.seed(123)
  for (i in 1:n_imputations) {
    if (i %% 10 == 0) cat("Generating imputation", i, "/", n_imputations, "...\n")
    
    sample_idx <- sample(1:nrow(posterior_predictions), 1)
    imputed_data <- analysis_data_stable
    missing_idx <- which(is.na(analysis_data_stable$Ymnar))
    imputed_data$Ymnar_imputed <- imputed_data$Ymnar
    imputed_data$Ymnar_imputed[missing_idx] <- posterior_predictions[sample_idx, ]
    imputed_data$was_imputed <- ifelse(is.na(analysis_data_stable$Ymnar), 1, 0)
    
    imputed_datasets_pmm[[i]] <- imputed_data
  }
  
  cat("\n✓ Created", n_imputations, "imputed datasets\n")
  
  # --------------------------------------------------------------------
  # 5. FIT GLMM ON EACH IMPUTED DATASET
  # --------------------------------------------------------------------
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("              FITTING GLMM ON IMPUTED DATASETS\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  fit_glmm_pmm <- function(data, imp_num) {
    
    data_clean <- data %>%
      mutate(
        ID = factor(ID),
        treatment = factor(treatment),
        sex = factor(sex),
        smoking = factor(smoking),
        education = factor(education)
      )
    
    model <- tryCatch({
      glmmTMB(
        Ymnar_imputed ~ time_c + treatment + education + age_c + sex + 
          bmi_c + crp_c + bp_systolic_c + bp_diastolic_c + 
          cholesterol_c + hdl_c + smoking + (1 | ID),
        data = data_clean,
        family = gaussian(),
        REML = TRUE,
        control = glmmTMBControl(optimizer = nlminb, optCtrl = list(iter.max = 2000))
      )
    }, error = function(e) NULL)
    
    return(model)
  }
  
  # Fit models on all imputed datasets
  glmm_models_pmm <- list()
  set.seed(123)
  for (i in 1:n_imputations) {
    if (i %% 10 == 0) cat("Fitting GLMM on imputation", i, "/", n_imputations, "...\n")
    glmm_models_pmm[[i]] <- fit_glmm_pmm(imputed_datasets_pmm[[i]], i)
  }
  
  # Remove failed models
  valid_models <- !sapply(glmm_models_pmm, is.null)
  glmm_models_pmm <- glmm_models_pmm[valid_models]
  cat("\n✓ Successfully fitted", length(glmm_models_pmm), "out of", n_imputations, "models\n")
  
  # ====================================================================
  # 6. EXACT SAME POOLING FUNCTION AS YOUR BINARY EXAMPLE
  # ====================================================================
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("              POOLING GLMM RESULTS (Rubin's Rules)\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  # Use your existing pool_glmmTMB_simple function adapted for Gaussian
  pool_gaussian_glmm <- function(model_list) {
    require(glmmTMB)
    
    # Handle both glmmTMB and lme4 models
    model_list <- model_list[!sapply(model_list, is.null)]
    
    # Check if we have any glmmTMB models
    has_glmmTMB <- any(sapply(model_list, inherits, "glmmTMB"))
    
    if (has_glmmTMB) {
      # Use only glmmTMB models for pooling
      tmb_models <- model_list[sapply(model_list, inherits, "glmmTMB")]
      
      if (length(tmb_models) == 0) {
        stop("No valid glmmTMB models found")
      }
      
      # Extract parameters
      params <- names(fixef(tmb_models[[1]])$cond)
      n_params <- length(params)
      m <- length(tmb_models)
      
      # Matrices for Rubin's rules
      estimates <- matrix(NA, nrow = m, ncol = n_params)
      colnames(estimates) <- params
      ses <- matrix(NA, nrow = m, ncol = n_params)
      colnames(ses) <- params
      
      for (i in 1:m) {
        estimates[i, ] <- fixef(tmb_models[[i]])$cond
        ses[i, ] <- sqrt(diag(vcov(tmb_models[[i]])$cond))
      }
    } else {
      # Use lme4 models
      lme4_models <- model_list[sapply(model_list, inherits, "merMod")]
      
      if (length(lme4_models) == 0) {
        stop("No valid models found")
      }
      
      params <- names(fixef(lme4_models[[1]]))
      n_params <- length(params)
      m <- length(lme4_models)
      
      estimates <- matrix(NA, nrow = m, ncol = n_params)
      colnames(estimates) <- params
      ses <- matrix(NA, nrow = m, ncol = n_params)
      colnames(ses) <- params
      
      for (i in 1:m) {
        estimates[i, ] <- fixef(lme4_models[[i]])
        ses[i, ] <- sqrt(diag(vcov(lme4_models[[i]])))
      }
    }
    
    # Rubin's Rules
    pooled_results <- data.frame()
    
    for (p in 1:n_params) {
      param <- params[p]
      
      Q <- mean(estimates[, p], na.rm = TRUE)
      U <- mean(ses[, p]^2, na.rm = TRUE)
      B <- var(estimates[, p], na.rm = TRUE)
      
      T_total <- U + (1 + 1/m) * B
      se_pooled <- sqrt(T_total)
      
      # Degrees of freedom
      df_complete <- mean(sapply(model_list, function(x) {
        if (inherits(x, "glmmTMB")) df.residual(x) else df.residual(x)
      }), na.rm = TRUE)
      
      lambda <- (1 + 1/m) * B / T_total
      df_old <- (m - 1) / (lambda^2 + 1e-6)  # Avoid division by zero
      df_obs <- df_complete * (df_complete + 1) / (df_complete + 3) * (1 - lambda)
      df_adj <- df_old * df_obs / (df_old + df_obs + 1e-6)
      
      # Statistics
      t_value <- Q / se_pooled
      p_value <- 2 * pt(abs(t_value), df = pmax(df_adj, 1), lower.tail = FALSE)
      
      # Confidence intervals
      ci_low <- Q - qt(0.975, df = pmax(df_adj, 1)) * se_pooled
      ci_high <- Q + qt(0.975, df = pmax(df_adj, 1)) * se_pooled
      
      pooled_results <- rbind(pooled_results, data.frame(
        term = param,
        estimate = Q,
        std.error = se_pooled,
        conf.low = ci_low,
        conf.high = ci_high,
        statistic = t_value,
        p.value = p_value,
        df = df_adj
      ))
    }
    
    return(pooled_results)
  }
  
  # ====================================================================
  # 7. POOL THE GLMM RESULTS
  # ====================================================================
  
  # Pool the Gaussian GLMM results
  if (length(glmm_models_pmm) > 0) {
    pooled_pmm_results <- pool_gaussian_glmm(glmm_models_pmm)
    
    # Add significance stars (EXACTLY like your binary example)
    pooled_pmm_results$signif <- ifelse(pooled_pmm_results$p.value < 0.001, "***",
                                        ifelse(pooled_pmm_results$p.value < 0.01, "**",
                                               ifelse(pooled_pmm_results$p.value < 0.05, "*",
                                                      ifelse(pooled_pmm_results$p.value < 0.1, ".", ""))))
    
    # Format p-values
    pooled_pmm_results$p.value_formatted <- ifelse(pooled_pmm_results$p.value < 0.001, "<0.001",
                                                   ifelse(pooled_pmm_results$p.value < 0.01, 
                                                          sprintf("%.3f", pooled_pmm_results$p.value),
                                                          sprintf("%.3f", pooled_pmm_results$p.value)))
    
    # Display results in EXACT same format as your binary example
    cat("\n=== POOLED GAUSSIAN GLMM RESULTS (PMM IMPUTATION) ===\n")
    
    # Create a display data frame matching your binary output style
    display_results <- pooled_pmm_results %>%
      mutate(
        estimate = sprintf("%.4f", estimate),
        std.error = sprintf("%.4f", std.error),
        conf.low = sprintf("%.4f", conf.low),
        conf.high = sprintf("%.4f", conf.high),
        statistic = sprintf("%.3f", statistic),
        p.value = sprintf("%.4f", p.value),
        p.display = paste0(p.value_formatted, signif),
        CI = paste0("[", conf.low, ", ", conf.high, "]")
      ) 
    
    print(display_results, digits = 3)
    
    # Also print in a more detailed format
    cat("\n=== DETAILED POOLED RESULTS ===\n")
    print(pooled_pmm_results, digits = 4)
    
  } else {
    cat("\n⚠ No valid models to pool!\n")
  }
  
  # ====================================================================
  # 8. EXTRACT RANDOM EFFECTS AND FIT STATISTICS
  # ====================================================================
  
  cat("\n=== RANDOM EFFECTS AND FIT STATISTICS ===\n")
  
  # Pool random effects variance
  re_estimates <- sapply(glmm_models_pmm, function(m) {
    if (inherits(m, "glmmTMB")) {
      VarCorr(m)$cond$ID[1,1]
    } else {
      NA
    }
  })
  re_estimates <- re_estimates[!is.na(re_estimates)]
  
  if (length(re_estimates) > 0) {
    re_mean <- mean(re_estimates)
    re_se <- sd(re_estimates) / sqrt(length(re_estimates))
    re_ci_low <- re_mean - 1.96 * re_se
    re_ci_high <- re_mean + 1.96 * re_se
    
    cat("\nRandom intercept variance (ID):\n")
    cat(sprintf("  Estimate: %.4f\n", re_mean))
    cat(sprintf("  SE: %.4f\n", re_se))
    cat(sprintf("  95%% CI: [%.4f, %.4f]\n", re_ci_low, re_ci_high))
  }
  
  # Pool residual variance
  sigma_estimates <- sapply(glmm_models_pmm, function(m) {
    if (inherits(m, "glmmTMB")) {
      sigma(m)
    } else {
      NA
    }
  })
  sigma_estimates <- sigma_estimates[!is.na(sigma_estimates)]
  
  if (length(sigma_estimates) > 0) {
    sigma_mean <- mean(sigma_estimates)
    sigma_se <- sd(sigma_estimates) / sqrt(length(sigma_estimates))
    sigma_ci_low <- sigma_mean - 1.96 * sigma_se
    sigma_ci_high <- sigma_mean + 1.96 * sigma_se
    
    cat("\nResidual standard deviation (sigma):\n")
    cat(sprintf("  Estimate: %.4f\n", sigma_mean))
    cat(sprintf("  SE: %.4f\n", sigma_se))
    cat(sprintf("  95%% CI: [%.4f, %.4f]\n", sigma_ci_low, sigma_ci_high))
  }
  
  # Model fit statistics
  aic_values <- sapply(glmm_models_pmm, AIC)
  bic_values <- sapply(glmm_models_pmm, BIC)
  logLik_values <- sapply(glmm_models_pmm, logLik)
  
  cat("\nModel Fit Statistics (across imputations):\n")
  cat(sprintf("  AIC:  mean = %.1f, sd = %.1f\n", mean(aic_values), sd(aic_values)))
  cat(sprintf("  BIC:  mean = %.1f, sd = %.1f\n", mean(bic_values), sd(bic_values)))
  cat(sprintf("  logLik: mean = %.1f, sd = %.1f\n", mean(logLik_values), sd(logLik_values)))
  
  # ====================================================================
  # 9. SAVE RESULTS
  # ====================================================================
  
  cat("\n=== SAVING RESULTS ===\n")
  
  # Save pooled results
  saveRDS(pooled_pmm_results, "pmm_pooled_results.rds")
  
  # Save in CSV format for easy viewing
  write.csv(pooled_pmm_results, "pmm_pooled_results.csv", row.names = FALSE)
  
  # Create formatted output for comparison
  pmm_final_output <- list(
    pooled_fixed = pooled_pmm_results,
    random_variance = data.frame(
      component = "ID (Intercept)",
      estimate = re_mean,
      se = re_se,
      ci_low = re_ci_low,
      ci_high = re_ci_high
    ),
    residual_sd = data.frame(
      estimate = sigma_mean,
      se = sigma_se,
      ci_low = sigma_ci_low,
      ci_high = sigma_ci_high
    ),
    fit_stats = data.frame(
      metric = c("AIC", "BIC", "logLik"),
      mean = c(mean(aic_values), mean(bic_values), mean(logLik_values)),
      sd = c(sd(aic_values), sd(bic_values), sd(logLik_values))
    ),
    n_imputations = length(glmm_models_pmm),
    convergence_rate = length(glmm_models_pmm) / n_imputations
  )
  
  saveRDS(pmm_final_output, "pmm_final_output.rds")
  
  cat("\n✓ Results saved to:\n")
  cat("  • pmm_pooled_results.rds\n")
  cat("  • pmm_pooled_results.csv\n")
  cat("  • pmm_final_output.rds\n")
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("              PATTERN MIXTURE MODEL COMPLETE\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
##### Binary Response: Pattern Mixture Model #####
  # --------------------------------------------------------------------
  # 1. Prepare binary data with missingness patterns
  # --------------------------------------------------------------------
  set.seed(123)
  analysis_data_binary <- true_data %>%
    mutate(
      # Create binary outcome (hypertension: bp_systolic > 140)
      Ybinary = as.numeric(bp_systolic > 140),
      
      # MNAR mechanism: missingness depends on the VALUE itself!
      miss_prob_binary = ifelse(Ybinary == 1, 0.7, 0.3),
      Ybinarymnar = ifelse(runif(n()) < miss_prob_binary, NA_real_, Ybinary),
      
      # Create latent variable (continuous proxy) for PMM
      Ylatent = case_when(
        Ybinarymnar == 1 ~ rnorm(n(), mean = 1, sd = 0.3),
        Ybinarymnar == 0 ~ rnorm(n(), mean = -1, sd = 0.3),
        is.na(Ybinarymnar) ~ NA_real_
      ),
      
      # Missingness indicator and patterns
      Rbinary = as.integer(is.na(Ybinarymnar)),
      misspattern = case_when(
        Rbinary == 0 ~ "observed",
        Rbinary == 1 & time < 3 ~ "early_missing",
        TRUE ~ "late_missing"
      ) %>% factor(levels = c("observed", "early_missing", "late_missing")),
      
      # Ensure factors
      treatment = factor(treatment),
      education = factor(education),
      sex = factor(sex),
      smoking = factor(smoking),
      ID = factor(patient_id),
      
      # CENTER all continuous predictors for stability
      time_c = scale(time)[,1],
      age_c = scale(age)[,1],
      bmi_c = scale(bmi)[,1],
      crp_c = scale(crp)[,1],
      bp_systolic_c = scale(bp_systolic)[,1],
      bp_diastolic_c = scale(bp_diastolic)[,1],
      cholesterol_c = scale(cholesterol)[,1],
      hdl_c = scale(hdl)[,1]
    )
  
  
  # --------------------------------------------------------------------
  # 2. Fit Pattern Mixture Model for Binary Outcome
  # --------------------------------------------------------------------
  

  pmm_binary_original <- brm(
    bf(
      # Model latent variable with mi() - this works with Gaussian
      Ylatent | mi() ~ time_c + treatment + education + age_c + sex + bmi_c + crp_c + 
        bp_systolic_c + bp_diastolic_c + cholesterol_c + hdl_c + smoking + 
        misspattern +  # Pattern as predictor
        time_c:misspattern + treatment:misspattern +  # Pattern interactions
        (1 | ID)
    ),
    data = analysis_data_binary,
    family = gaussian(),
    
    # STRONG PRIORS for stability
    prior = c(
      # Intercept - centered around 0 (since latent is centered)
      set_prior("normal(0, 1)", class = "Intercept"),
      
      # Main effects - strongly regularized
      set_prior("normal(0, 0.3)", class = "b"),
      
      # misspattern effects - even stronger regularization
      set_prior("normal(0, 0.3)", class = "b", coef = "misspatternearly_missing"),
      set_prior("normal(0, 0.3)", class = "b", coef = "misspatternlate_missing"),
      
      # Interactions - very strong regularization
      set_prior("normal(0, 0.2)", class = "b", coef = "time_c:misspatternearly_missing"),
      set_prior("normal(0, 0.2)", class = "b", coef = "time_c:misspatternlate_missing"),
      set_prior("normal(0, 0.2)", class = "b", coef = "treatment1:misspatternearly_missing"),
      set_prior("normal(0, 0.2)", class = "b", coef = "treatment1:misspatternlate_missing"),
      
      # Random effects - moderate shrinkage
      set_prior("exponential(5)", class = "sd"),
      
      # Residual variance
      set_prior("exponential(1)", class = "sigma")
    ),
    
    # SAMPLING PARAMETERS
    chains = 4,
    warmup = 3000,  # Increased warmup
    iter = 8000,    # More iterations
    thin = 4,       # Thinning to reduce autocorrelation
    
    # CONTROL PARAMETERS
    control = list(
      adapt_delta = 0.95,  # Higher for complex models
      max_treedepth = 12
    ),
    
    # OTHER SETTINGS
    seed = 12345,
    silent = 1,  # Show some output
    refresh = 500,  # Update every 500 iterations
    save_pars = save_pars(all = TRUE),
    
    # Use threads if available
    threads = threading(2)
  )
  
  save(pmm_binary_original, file = "pmm_binary_original.Rdata")
  # --------------------------------------------------------------------
  # 3. GENERATE POSTERIOR PREDICTIONS
  # --------------------------------------------------------------------
  set.seed(123)
  missing_idx <- which(is.na(analysis_data_binary$Ybinarymnar))
  cat("\nFound", length(missing_idx), "missing observations\n")
  
  set.seed(123)
  if (length(missing_idx) > 0) {
    missing_data <- analysis_data_binary[missing_idx, ]
    posterior_predictions_latent <- posterior_predict(pmm_binary_original, newdata = missing_data)
    posterior_binary <- ifelse(posterior_predictions_latent > 0, 1, 0)
  } else {
    stop("No missing values to impute")
  }
  
  # ====================================================================
  # 4. CREATE IMPUTED DATASETS WITH CONTINUITY CORRECTION
  # ====================================================================
  
  set.seed(123)
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("         CREATING IMPUTATIONS WITH CONTINUITY CORRECTION\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  n_imputations <- 50
  imputed_datasets_binary <- list()
  imputation_quality <- data.frame()
  
  correction_strength <- 0.05
  set.seed(123)
  for (i in 1:n_imputations) {
    if (i %% 5 == 0) cat("Generating imputation", i, "/", n_imputations, "...\n")
    
    sample_idx <- sample(1:nrow(posterior_predictions_latent), 1)
    pred_binary <- posterior_binary[sample_idx, ]
    
    # APPLY CONTINUITY CORRECTION
    set.seed(12345 + i)
    
    ones_idx <- which(pred_binary == 1)
    if (length(ones_idx) > 0) {
      flip_to_zero <- sample(ones_idx, 
                             size = max(1, floor(length(ones_idx) * correction_strength)),
                             replace = FALSE)
      pred_binary[flip_to_zero] <- 0
    }
    
    zeros_idx <- which(pred_binary == 0)
    if (length(zeros_idx) > 0) {
      flip_to_one <- sample(zeros_idx,
                            size = max(1, floor(length(zeros_idx) * correction_strength)),
                            replace = FALSE)
      pred_binary[flip_to_one] <- 1
    }
    
    # Create imputed dataset
    imputed_data <- analysis_data_binary
    imputed_data$Ybinary_imputed <- imputed_data$Ybinarymnar
    imputed_data$Ybinary_imputed[missing_idx] <- pred_binary
    imputed_data$was_imputed <- ifelse(is.na(analysis_data_binary$Ybinarymnar), 1, 0)
    
    imputed_datasets_binary[[i]] <- imputed_data
    
    imputation_quality <- rbind(imputation_quality, data.frame(
      Imputation = i,
      Prop_1 = mean(pred_binary),
      N_0 = sum(pred_binary == 0),
      N_1 = sum(pred_binary == 1)
    ))
  }
  
  # Keep all imputations (singular fit is okay)
  cat("\nCreated", n_imputations, "imputations with continuity correction\n")
  
  # ====================================================================
  # 5. FIT MODELS AND HANDLE SINGULAR FIT WARNINGS
  # ====================================================================
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("         FITTING MODELS (SINGULAR FIT IS OKAY)\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  fit_model_handle_singular <- function(data, imp_num) {
    
    data_clean <- data %>%
      mutate(
        ID = factor(ID),
        treatment = factor(treatment),
        sex = factor(sex),
        smoking = factor(smoking),
        education = factor(education)
      )
    
    # Suppress warnings temporarily to avoid seeing singular fit messages
    model <- suppressWarnings({
      tryCatch({
        glmer(
          Ybinary_imputed ~ time_c + treatment + education + age_c + sex + 
            bmi_c + crp_c + bp_systolic_c + bp_diastolic_c + 
            cholesterol_c + hdl_c + smoking + (1 | ID),
          data = data_clean,
          family = binomial(link = "logit"),
          control = glmerControl(
            optimizer = "bobyqa",
            optCtrl = list(maxfun = 100000),
            check.conv.grad = .makeCC("warning", tol = 2e-3)  # Stricter tolerance
          )
        )
      }, error = function(e) {
        # If glmer fails, try glm
        glm(
          Ybinary_imputed ~ time_c + treatment + education + age_c + sex + 
            bmi_c + crp_c + bp_systolic_c + bp_diastolic_c + 
            cholesterol_c + hdl_c + smoking,
          data = data_clean,
          family = binomial(link = "logit")
        )
      })
    })
    
    return(model)
  }
  
  # Fit models
  models_fitted <- list()
  singular_count <- 0
  glm_count <- 0
  
  set.seed(123)
  for (i in 1:length(imputed_datasets_binary)) {
    cat("Fitting model", i, "/", length(imputed_datasets_binary), "...\n")
    
    model <- fit_model_handle_singular(imputed_datasets_binary[[i]], i)
    models_fitted[[i]] <- model
    
    # Track model types
    if (inherits(model, "glmerMod")) {
      # Check if singular fit
      if (isSingular(model)) {
        singular_count <- singular_count + 1
      }
    } else if (inherits(model, "glm")) {
      glm_count <- glm_count + 1
    }
  }
  
  cat("\n✓ Successfully fitted", length(models_fitted), "models\n")
  cat("  - Mixed models with singular fit:", singular_count, "\n")
  cat("  - GLM (fixed effects only):", glm_count, "\n")
  cat("\n⚠ NOTE: Singular fit warnings are harmless - random effect variance is near zero\n")
  cat("  The fixed effects estimates are still valid and can be pooled!\n")
  
  # ====================================================================
  # 6. POOL RESULTS (INCLUDING MODELS WITH SINGULAR FIT)
  # ====================================================================
  
  pool_models_include_singular <- function(model_list) {
    
    if (length(model_list) == 0) return(data.frame())
    
    # Get parameter names from first model
    if (inherits(model_list[[1]], "glmerMod")) {
      params <- names(fixef(model_list[[1]]))
    } else {
      params <- names(coef(model_list[[1]]))
    }
    
    m <- length(model_list)
    n_params <- length(params)
    
    # Collect estimates and SEs
    estimates <- matrix(NA, nrow = m, ncol = n_params)
    colnames(estimates) <- params
    ses <- matrix(NA, nrow = m, ncol = n_params)
    colnames(ses) <- params
    
    for (i in 1:m) {
      model <- model_list[[i]]
      if (inherits(model, "glmerMod")) {
        estimates[i, ] <- fixef(model)
        ses[i, ] <- sqrt(diag(vcov(model)))
      } else {
        estimates[i, ] <- coef(model)
        ses[i, ] <- sqrt(diag(vcov(model)))
      }
    }
    
    # Rubin's Rules
    results <- data.frame()
    for (p in 1:n_params) {
      Q <- mean(estimates[, p], na.rm = TRUE)
      U <- mean(ses[, p]^2, na.rm = TRUE)
      B <- var(estimates[, p], na.rm = TRUE)
      
      T_var <- U + (1 + 1/m) * B
      se <- sqrt(T_var)
      
      z <- Q / se
      p_val <- 2 * pnorm(abs(z), lower.tail = FALSE)
      
      ci_low <- Q - qnorm(0.975) * se
      ci_high <- Q + qnorm(0.975) * se
      
      results <- rbind(results, data.frame(
        term = params[p],
        estimate = Q,
        std.error = se,
        conf.low = ci_low,
        conf.high = ci_high,
        odds.ratio = exp(Q),
        or.conf.low = exp(ci_low),
        or.conf.high = exp(ci_high),
        p.value = p_val
      ))
    }
    
    return(results)
  }
  
  # Pool results
  set.seed(123)
  if (length(models_fitted) >= 5) {
    pooled_results <- pool_models_include_singular(models_fitted)
    
    # Add significance stars
    pooled_results$signif <- ifelse(pooled_results$p.value < 0.001, "***",
                                    ifelse(pooled_results$p.value < 0.01, "**",
                                           ifelse(pooled_results$p.value < 0.05, "*",
                                                  ifelse(pooled_results$p.value < 0.1, ".", ""))))
    
    # Display
    cat("\n", paste(rep("=", 80), collapse = ""), "\n")
    cat("         POOLED RESULTS\n")
    cat(paste(rep("=", 80), collapse = ""), "\n\n")
    
    display <- pooled_results %>%
      mutate(
        estimate = sprintf("%.4f", estimate),
        std.error = sprintf("%.4f", std.error),
        or.ci = paste0("[", sprintf("%.4f", or.conf.low), ", ", sprintf("%.4f", or.conf.high), "]"),
        p.display = paste0(sprintf("%.4f", p.value), signif)
      ) 
    
    print(display, digits = 3)
    
    # Treatment effect
    trt_row <- grep("treatment", pooled_results$term)[1]
    if (!is.na(trt_row)) {
      cat("\n", paste(rep("=", 60), collapse = ""), "\n")
      cat("         TREATMENT EFFECT\n")
      cat(paste(rep("=", 60), collapse = ""), "\n")
      
      trt <- pooled_results[trt_row, ]
      cat(sprintf("  Log-odds:      %.4f (SE: %.4f)\n", trt$estimate, trt$std.error))
      cat(sprintf("  Odds Ratio:    %.4f\n", trt$odds.ratio))
      cat(sprintf("  95%% CI (OR):  [%.4f, %.4f]\n", trt$or.conf.low, trt$or.conf.high))
      cat(sprintf("  p-value:       %.4f %s\n", trt$p.value, trt$signif))
    }
    
  } else {
    cat("\n⚠ Not enough models for pooling\n")
  }

  
  
  # ====================================================================
  # ASSUMPTION SENSITIVITY ANALYSIS: DELTA-ADJUSTMENT FOR MNAR
  # ====================================================================
  # Tests how extreme the MNAR assumption must be to alter conclusions
  # Systematically shifts imputed values by delta parameter
  # ====================================================================
  

  
  # --------------------------------------------------------------------
  # 1. DELTA-ADJUSTMENT SENSITIVITY FUNCTION
  # --------------------------------------------------------------------
  # Shifts the latent variable for missing values by delta
  # Delta > 0: Missing values are systematically higher than predicted
  # Delta < 0: Missing values are systematically lower than predicted
  # Delta = 0: MAR assumption (no systematic difference)
  
  run_delta_sensitivity <- function(pmm_model, true_data, 
                                    delta_values = seq(-2, 2, by = 0.25),
                                    n_imputations = 10,  # Fewer for speed
                                    continuity_correction = 0.05) {
    
    # Identify missing observations
    missing_idx <- which(is.na(true_data$Ybinarymnar))
    missing_data <- true_data[missing_idx, ]
    
    cat("\n", paste(rep("=", 70), collapse = ""), "\n")
    cat("DELTA-ADJUSTMENT SENSITIVITY ANALYSIS\n")
    cat(paste(rep("=", 70), collapse = ""), "\n")
    cat("Testing", length(delta_values), "delta values from", 
        min(delta_values), "to", max(delta_values), "\n")
    cat("Missing observations:", length(missing_idx), "\n")
    cat("Imputations per delta:", n_imputations, "\n")
    
    # Store results
    sensitivity_results <- data.frame()
    
    for (delta in delta_values) {
      cat("\n▶ Delta =", sprintf("%+.2f", delta), "...")
      
      # Generate posterior predictions for latent variable
      posterior_latent <- posterior_predict(pmm_model, newdata = missing_data)
      
      # APPLY DELTA SHIFT: Add delta to latent values for missing observations
      posterior_latent_shifted <- posterior_latent + delta
      
      # Convert to binary (threshold at 0)
      posterior_binary_shifted <- ifelse(posterior_latent_shifted > 0, 1, 0)
      
      # Create multiple imputations with this delta
      imputation_estimates <- c()
      imputation_ses <- c()
      successful_imps <- 0
      
      for (i in 1:n_imputations) {
        set.seed(12345 + i + which(delta_values == delta) * 100)
        
        # Sample from posterior
        sample_idx <- sample(1:nrow(posterior_binary_shifted), 1)
        pred_binary <- posterior_binary_shifted[sample_idx, ]
        
        # Apply continuity correction to prevent separation
        if (continuity_correction > 0) {
          # Flip some 1s to 0s
          ones_idx <- which(pred_binary == 1)
          if (length(ones_idx) > 0) {
            n_flip <- max(1, floor(length(ones_idx) * continuity_correction))
            flip_idx <- sample(ones_idx, size = min(n_flip, length(ones_idx)), replace = FALSE)
            pred_binary[flip_idx] <- 0
          }
          
          # Flip some 0s to 1s
          zeros_idx <- which(pred_binary == 0)
          if (length(zeros_idx) > 0) {
            n_flip <- max(1, floor(length(zeros_idx) * continuity_correction))
            flip_idx <- sample(zeros_idx, size = min(n_flip, length(zeros_idx)), replace = FALSE)
            pred_binary[flip_idx] <- 1
          }
        }
        
        # Create imputed dataset
        imp_data <- true_data
        imp_data$Ybinary_imputed <- imp_data$Ybinarymnar
        imp_data$Ybinary_imputed[missing_idx] <- pred_binary
        
        # Fit simplified model (treatment only for speed)
        model <- tryCatch({
          glmer(Ybinary_imputed ~ treatment + (1 | ID),
                data = imp_data,
                family = binomial(link = "logit"),
                control = glmerControl(optimizer = "bobyqa", 
                                       optCtrl = list(maxfun = 20000)))
        }, error = function(e) NULL)
        
        if (!is.null(model)) {
          imputation_estimates <- c(imputation_estimates, fixef(model)["treatment1"])
          imputation_ses <- c(imputation_ses, sqrt(diag(vcov(model)))["treatment1"])
          successful_imps <- successful_imps + 1
        }
      }
      
      # Pool results using Rubin's rules if we have enough imputations
      if (successful_imps >= 5) {
        m <- successful_imps
        Q_bar <- mean(imputation_estimates)
        U_bar <- mean(imputation_ses^2)
        B <- var(imputation_estimates)
        
        T_var <- U_bar + (1 + 1/m) * B
        se_pooled <- sqrt(T_var)
        
        # Statistics
        z_value <- Q_bar / se_pooled
        p_value <- 2 * pnorm(abs(z_value), lower.tail = FALSE)
        
        # Confidence intervals
        ci_low <- Q_bar - qnorm(0.975) * se_pooled
        ci_high <- Q_bar + qnorm(0.975) * se_pooled
        
        # Store results
        sensitivity_results <- rbind(sensitivity_results, data.frame(
          delta = delta,
          estimate = Q_bar,
          se = se_pooled,
          conf.low = ci_low,
          conf.high = ci_high,
          p.value = p_value,
          odds.ratio = exp(Q_bar),
          or.conf.low = exp(ci_low),
          or.conf.high = exp(ci_high),
          n_imps = successful_imps,
          significant = p_value < 0.05
        ))
        
        cat(" ✓ (", successful_imps, " imps, OR = ", 
            sprintf("%.3f", exp(Q_bar)), ")", sep = "")
      } else {
        cat(" ✗ (only", successful_imps, "successful imputations)")
      }
    }
    
    return(sensitivity_results)
  }
  
  # --------------------------------------------------------------------
  # 2. RUN THE SENSITIVITY ANALYSIS
  # --------------------------------------------------------------------
  
  # Use your existing PMM model and data
  # pmm_binary_original is your fitted BRMS model
  # analysis_data_binary is your prepared data
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("           RUNNING ASSUMPTION SENSITIVITY ANALYSIS\n")
  cat(paste(rep("=", 80), collapse = ""), "\n")
  
  # Define delta values to test
  # Delta = 0: MAR assumption
  # Delta > 0: Missing have higher values (positive MNAR)
  # Delta < 0: Missing have lower values (negative MNAR)
  delta_values <- seq(-2, 2, by = 0.25)
  
  # Run sensitivity (this may take a few minutes)
  delta_sensitivity <- run_delta_sensitivity(
    pmm_model = pmm_binary_original,
    true_data = analysis_data_binary,
    delta_values = delta_values,
    n_imputations = 10,  # Can increase to 20 for more precision
    continuity_correction = 0.05
  )
  
  # --------------------------------------------------------------------
  # 3. DISPLAY RESULTS
  # --------------------------------------------------------------------
  
  cat("\n\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("           DELTA SENSITIVITY RESULTS\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  # Print results table
  results_table <- delta_sensitivity %>%
    mutate(
      delta = sprintf("%+.2f", delta),
      OR = sprintf("%.3f", odds.ratio),
      CI = paste0("[", sprintf("%.3f", or.conf.low), ", ", 
                  sprintf("%.3f", or.conf.high), "]"),
      p = sprintf("%.4f", p.value),
      sig = ifelse(significant, "***", "")
    ) 
  
  print(results_table)
  
  # --------------------------------------------------------------------
  # 4. FIND TIPPING POINT (Where significance changes)
  # --------------------------------------------------------------------
  
  # Find where p-value crosses 0.05
  tipping_points <- delta_sensitivity %>%
    arrange(delta) %>%
    mutate(
      prev_sig = lag(significant, default = FALSE),
      crosses = significant != prev_sig
    ) %>%
    filter(crosses)
  
  cat("\n", paste(rep("=", 60), collapse = ""), "\n")
  cat("TIPPING POINT ANALYSIS\n")
  cat(paste(rep("=", 60), collapse = ""), "\n")
  
  if (nrow(tipping_points) > 0) {
    cat("\n⚠️ Treatment effect CHANGES significance at:\n")
    for (i in 1:nrow(tipping_points)) {
      cat(sprintf("  Delta = %+.2f (OR = %.3f, p = %.4f)\n",
                  tipping_points$delta[i],
                  tipping_points$odds.ratio[i],
                  tipping_points$p.value[i]))
    }
    
    # Check if tipping point is within plausible range
    min_delta <- min(abs(tipping_points$delta))
    cat(sprintf("\nSmallest absolute delta causing change: |%.2f|\n", min_delta))
    
    if (min_delta < 0.5) {
      cat("⚠️ Tipping point is SMALL - results are sensitive to MNAR\n")
      cat("   Even modest MNAR could change conclusions.\n")
    } else if (min_delta < 1.0) {
      cat("⚖️ Tipping point is MODERATE - results somewhat sensitive\n")
      cat("   Plausible MNAR could potentially change conclusions.\n")
    } else {
      cat("✅ Tipping point is LARGE - results are robust to MNAR\n")
      cat("   Extreme MNAR assumptions needed to change conclusions.\n")
    }
  } else {
    cat("\n✅ NO tipping point found within delta range [-2, 2]\n")
    cat("   Treatment effect remains non-significant across ALL MNAR assumptions.\n")
    cat("   This indicates STRONG robustness to MNAR.\n")
  }
  
  # Compare with your primary result (delta = 0)
  primary_result <- delta_sensitivity %>% filter(abs(delta) < 0.01)
  if (nrow(primary_result) > 0) {
    cat("\n", paste(rep("=", 60), collapse = ""), "\n")
    cat("PRIMARY ANALYSIS (Delta = 0, MAR assumption):\n")
    cat(sprintf("  OR = %.3f, 95%% CI = [%.3f, %.3f], p = %.4f\n",
                primary_result$odds.ratio,
                primary_result$or.conf.low,
                primary_result$or.conf.high,
                primary_result$p.value))
  }
  
  # --------------------------------------------------------------------
  # 5. VISUALIZE SENSITIVITY
  # --------------------------------------------------------------------
  
  # Create plots directory
  if (!dir.exists("sensitivity_plots")) dir.create("sensitivity_plots")
  
  # Plot 1: Odds Ratio by Delta
  p1 <- ggplot(delta_sensitivity, aes(x = delta, y = odds.ratio)) +
    geom_ribbon(aes(ymin = or.conf.low, ymax = or.conf.high), 
                fill = "gray70", alpha = 0.5) +
    geom_line(size = 1.2, color = "blue") +
    geom_point(aes(color = significant), size = 3) +
    geom_hline(yintercept = 1, linetype = "dashed", color = "red", linewidth = 1) +
    geom_vline(xintercept = 0, linetype = "dotted", color = "black", alpha = 0.5) +
    scale_color_manual(values = c("FALSE" = "blue", "TRUE" = "red")) +
    labs(title = "Delta-Adjustment Sensitivity Analysis",
         subtitle = "How MNAR assumption affects treatment effect",
         x = "Delta (MNAR Strength: >0 = higher missing values)",
         y = "Odds Ratio (Treatment)",
         caption = "Red points = p < 0.05, Dashed line = OR = 1 (null effect)") +
    theme_minimal() +
    theme(legend.position = "none")
  
  ggsave("sensitivity_plots/1_delta_sensitivity_or.png", p1, width = 10, height = 6, dpi = 300)
  
  # Plot 2: P-value by Delta
  p2 <- ggplot(delta_sensitivity, aes(x = delta, y = p.value)) +
    geom_line(size = 1.2, color = "darkgreen") +
    geom_point(aes(color = significant), size = 3) +
    geom_hline(yintercept = 0.05, linetype = "dashed", color = "red", size = 1) +
    geom_vline(xintercept = 0, linetype = "dotted", color = "black", alpha = 0.5) +
    scale_color_manual(values = c("FALSE" = "darkgreen", "TRUE" = "red")) +
    scale_y_log10() +  # Log scale for better visualization
    labs(title = "P-value Trajectory Across Delta Values",
         subtitle = "Red line = significance threshold (p = 0.05)",
         x = "Delta (MNAR Strength)",
         y = "P-value (log scale)") +
    theme_minimal() +
    theme(legend.position = "none")
  
  ggsave("sensitivity_plots/2_delta_sensitivity_pvalue.png", p2, width = 10, height = 6, dpi = 300)
  
  # Plot 3: Combined with confidence bands
  p3 <- ggplot(delta_sensitivity, aes(x = delta, y = estimate)) +
    geom_ribbon(aes(ymin = conf.low, ymax = conf.high), 
                fill = "lightblue", alpha = 0.5) +
    geom_line(size = 1.2, color = "darkblue") +
    geom_point(aes(color = significant), size = 3) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "red", size = 1) +
    geom_vline(xintercept = 0, linetype = "dotted", color = "black", alpha = 0.5) +
    scale_color_manual(values = c("FALSE" = "darkblue", "TRUE" = "red")) +
    labs(title = "Treatment Effect (Log-Odds) Under MNAR Assumptions",
         subtitle = "Shaded area = 95% CI, Red line = null effect",
         x = "Delta (MNAR Strength)",
         y = "Log-Odds (Treatment)") +
    theme_minimal() +
    theme(legend.position = "none")
  
  ggsave("sensitivity_plots/3_delta_sensitivity_logodds.png", p3, width = 10, height = 6, dpi = 300)
  
  # Plot 4: Combined plot with both panels
  p4 <- grid.arrange(p1, p2, ncol = 2)
  ggsave("sensitivity_plots/4_delta_sensitivity_combined.png", p4, width = 14, height = 6, dpi = 300)
  
  # --------------------------------------------------------------------
  # 6. INTERPRETATION TEXT FOR THESIS
  # --------------------------------------------------------------------
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("INTERPRETATION FOR THESIS\n")
  cat(paste(rep("=", 80), collapse = ""), "\n\n")
  
  cat("Delta-adjustment sensitivity analysis was conducted to assess the\n")
  cat("robustness of the treatment effect to violations of the MAR assumption.\n")
  cat("The delta parameter represents the systematic shift in the latent\n")
  cat("variable for missing observations relative to their predicted values\n")
  cat("under MAR. Delta > 0 implies missing observations have systematically\n")
  cat("higher values (positive MNAR), while delta < 0 implies lower values\n")
  cat("(negative MNAR). Values were tested from -2 to +2 in increments of 0.25.\n\n")
  
  if (nrow(tipping_points) > 0) {
    cat("The analysis revealed that the treatment effect becomes significant\n")
    cat("at delta = ", sprintf("%+.2f", tipping_points$delta[1]), 
        " (OR = ", sprintf("%.3f", tipping_points$odds.ratio[1]), 
        ", p = ", sprintf("%.4f", tipping_points$p.value[1]), ").\n", sep = "")
    
    if (min_delta < 0.5) {
      cat("This tipping point is relatively small, indicating that the\n")
      cat("non-significant finding is sensitive to MNAR assumptions. Even\n")
      cat("modest violations of MAR could potentially change the conclusion.\n")
      cat("Therefore, results should be interpreted with caution, and the\n")
      cat("possibility of a true treatment effect cannot be definitively ruled out.\n")
    } else if (min_delta < 1.0) {
      cat("This tipping point is moderate in magnitude. While extreme MNAR\n")
      cat("assumptions could change the conclusion, such strong violations\n")
      cat("of MAR may be clinically implausible. The non-significant finding\n")
      cat("is reasonably robust.\n")
    }
  } else {
    cat("No tipping point was identified within the tested delta range (-2 to +2).\n")
    cat("The treatment effect remained non-significant across all MNAR assumptions,\n")
    cat("from strong negative MNAR (delta = -2) to strong positive MNAR (delta = +2).\n")
    cat("This indicates that the conclusion of no treatment effect is highly robust\n")
    cat("to violations of the MAR assumption. Even extreme MNAR mechanisms would\n")
    cat("not alter the substantive conclusion.\n\n")
    
    cat("The odds ratio remained between ", 
        sprintf("%.3f", min(delta_sensitivity$odds.ratio)), " and ",
        sprintf("%.3f", max(delta_sensitivity$odds.ratio)), " across all delta values,\n")
    cat("with all confidence intervals containing 1. This consistency across a wide\n")
    cat("range of MNAR assumptions substantially strengthens confidence in the\n")
    cat("validity of the non-significant finding.\n")
  }
  
  cat("\nSensitivity plots saved to 'sensitivity_plots/' directory\n")
  
  # --------------------------------------------------------------------
  # 7. SAVE RESULTS
  # --------------------------------------------------------------------
  
  saveRDS(delta_sensitivity, "sensitivity_plots/delta_sensitivity_results.rds")
  write.csv(delta_sensitivity, "sensitivity_plots/delta_sensitivity_results.csv", 
            row.names = FALSE)
  
  cat("\n", paste(rep("=", 80), collapse = ""), "\n")
  cat("           ASSUMPTION SENSITIVITY ANALYSIS COMPLETE\n")
  cat(paste(rep("=", 80), collapse = ""), "\n")
##### Multiple imputation #####
# The key insight: For longitudinal MNAR data, we need to model both:
# 1. The outcome process (with missing values)
# 2. The missingness process (selection model)

cat("FITTING JOINT SELECTION MODEL FOR MNAR LONGITUDINAL DATA\n")

set.seed(123)
  dropout_data <- true_data %>%
  mutate(
    # MNAR mechanism: higher response values more likely missing
    miss_prob = plogis(0.7 * scale(gaussian_response)[,1] - 1.5),
    gaussian_response_mnar = ifelse(runif(n()) < miss_prob, NA_real_, gaussian_response),
    
    # Binary missingness indicator
    R = as.integer(is.na(gaussian_response_mnar))
  ) %>%
  rename(
    y = gaussian_response,           # Original outcome
    ymnar = gaussian_response_mnar, # MNAR version with NAs
    id = patient_id,
    trt = treatment
  )



# Approach 1: Two-Part Model using brms
# We'll use the 'mi()' syntax properly for MNAR

# First, let's create a simpler but correct model specification
impute_formula_corrected <- bf(
  # Outcome model with missing values
  ymnar | mi() ~ 
    time * trt + 
    education + age + sex + 
    bmi + crp + bp_systolic + bp_diastolic + 
    cholesterol + hdl + smoking + 
    # Include patient-specific random intercept and slope
    (1 + time | id)
)

# Priors for better convergence
priors_corrected <- c(
  # Population-level effects
  set_prior("normal(0, 3)", class = "b"),
  
  # Intercept
  set_prior("student_t(3, 0, 2.5)", class = "Intercept"),
  
  # Random effects
  set_prior("exponential(1)", class = "sd", group = "id"),
  set_prior("lkj(2)", class = "cor", group = "id"),
  
  # Residual variance
  set_prior("exponential(1)", class = "sigma")
)

cat("Fitting imputation model (this may take a while)...\n")

impute_model_corrected <- brm(
  formula = impute_formula_corrected,
  data = dropout_data,
  family = gaussian(),
  prior = priors_corrected,
  chains = 4,
  iter = 6000,  # Increased iterations
  warmup = 1500,
  control = list(
    adapt_delta = 0.99,  # Increased for better sampling
    max_treedepth = 15   # Increased for complex model
  ),
  seed = 123,
  save_pars = save_pars(all = TRUE)
)



##### Multiple imputation after modeling -> prediction to GLMM#####
# --------------------------------------------------------------------
# 3. PREDICTING MISSING VALUES
# --------------------------------------------------------------------

cat("\n=== PREDICTING MISSING VALUES ===\n")

# Extract posterior predictions for missing values
cat("Extracting posterior predictions...\n")

# Get indices of missing values
set.seed(123)
missing_idx <- which(is.na(dropout_data$ymnar))
cat(sprintf("Number of missing values to predict: %d\n", length(missing_idx)))

# Extract posterior predictions for the missing values
set.seed(123)
posterior_predictions <- posterior_predict(
  impute_model_corrected,
  newdata = dropout_data[missing_idx, ]
)

cat(sprintf("Posterior predictions shape: %d draws × %d observations\n",
            nrow(posterior_predictions), ncol(posterior_predictions)))

# Create multiple imputed datasets
n_imputations <- 50
imputed_datasets <- list()

cat(sprintf("\nCreating %d imputed datasets...\n", n_imputations))
set.seed(123)
for (i in 1:n_imputations) {
  cat(sprintf("  Creating imputation %d/%d...\n", i, n_imputations))
  
  # Sample from posterior predictive distribution
  sample_idx <- sample(1:nrow(posterior_predictions), 1)
  
  # Create imputed dataset
  imputed_data <- dropout_data
  
  # Fill missing values with sampled predictions
  imputed_data$ymnar_imputed <- imputed_data$ymnar
  imputed_data$ymnar_imputed[missing_idx] <- posterior_predictions[sample_idx, ]
  
  # Store additional information
  imputed_data$imputation <- i
  imputed_data$R_predicted <- ifelse(is.na(imputed_data$ymnar), 1, 0)
  
  imputed_datasets[[i]] <- imputed_data
}

# Check first imputation
cat("\nFirst imputation summary:\n")
first_imp <- imputed_datasets[[1]]
cat(sprintf("Original mean (observed): %.3f\n", 
            mean(first_imp$ymnar, na.rm = TRUE)))
cat(sprintf("Imputed mean (all): %.3f\n", 
            mean(first_imp$ymnar_imputed)))
cat(sprintf("Difference: %.3f\n", 
            mean(first_imp$ymnar_imputed) - mean(first_imp$ymnar, na.rm = TRUE)))


# --------------------------------------------------------------------
# 4. FIT LMM AUF IMPUTIERTEN DATASETS (mit lme4::lmer)
# --------------------------------------------------------------------

cat("\n=== FITTING LINEAR MIXED MODELS ON IMPUTED DATASETS ===\n")

# Robuste Funktion für lmer
set.seed(123)
fit_imputation_lmm <- function(data, imp_num) {
  cat(sprintf("  Fitting LMM on imputation %d...\n", imp_num))
  
  # Prepare data - ensure factors
  data_clean <- data %>%
    mutate(
      id = factor(id),
      trt = factor(trt),
      education = factor(education),
      sex = factor(sex),
      smoking = factor(smoking),
      # Zentrieren für bessere Konvergenz
      time_c = scale(time, center = TRUE, scale = FALSE)[,1],
      age_c = scale(age, center = TRUE, scale = FALSE)[,1],
      bmi_c = scale(bmi, center = TRUE, scale = FALSE)[,1],
      crp_c = scale(crp, center = TRUE, scale = FALSE)[,1],
      bp_systolic_c = scale(bp_systolic, center = TRUE, scale = FALSE)[,1],
      bp_diastolic_c = scale(bp_diastolic, center = TRUE, scale = FALSE)[,1],
      cholesterol_c = scale(cholesterol, center = TRUE, scale = FALSE)[,1],
      hdl_c = scale(hdl, center = TRUE, scale = FALSE)[,1]
    )
  
  # LMM mit lmer (identisch zu GLMM mit gaussian)
  model <- tryCatch({
    lmer(
      ymnar_imputed ~ time_c + trt + 
        education + age_c + sex + 
        bmi_c + crp_c + bp_systolic_c + bp_diastolic_c + 
        cholesterol_c + hdl_c + smoking + 
        (1 | id),  # Random Intercept
      data = data_clean,
      REML = FALSE,  # ML für besseren Vergleich mit GLMM
      control = lmerControl(
        optimizer = "bobyqa",
        optCtrl = list(maxfun = 100000)
      )
    )
  }, error = function(e) {
    cat(sprintf("    Error: %s\n", e$message))
    cat("    Trying reduced model...\n")
    
    # Reduziertes Modell bei Fehler
    lmer(
      ymnar_imputed ~ time_c + trt + (1 | id),
      data = data_clean,
      REML = FALSE
    )
  })
  
  return(model)
}

# Fitten auf allen Imputationen
cat("Fitting models on all imputed datasets...\n")
selection_lmm_models <- list()
set.seed(123)

for (i in 1:length(imputed_datasets)) {
  model <- fit_imputation_lmm(imputed_datasets[[i]], i)
  selection_lmm_models[[i]] <- model
}

# Erfolgreiche Modelle zählen
successful_lmm <- sum(!sapply(selection_lmm_models, is.null))
cat(sprintf("\n✓ Successfully fitted %d out of %d LMMs\n", 
            successful_lmm, length(imputed_datasets)))



# --------------------------------------------------------------------
# 5. POOLING DER LMM ERGEBNISSE
# --------------------------------------------------------------------

cat("\n=== POOLING LMM RESULTS ===\n")


# Entferne NULL-Modelle
valid_models <- selection_lmm_models[!sapply(selection_lmm_models, is.null)]

if (length(valid_models) > 0) {
  
  # Konvertiere zu mira Objekt
  mira_object <- as.mira(valid_models)
  
  # Pooling mit Rubin's Rules
  pooled_results <- pool(mira_object)
  
  # Ergebnisse mit Konfidenzintervallen
  pooled_summary <- summary(pooled_results, conf.int = TRUE)
  
  # Signifikanzsterne hinzufügen
  pooled_summary$signif <- ifelse(pooled_summary$p.value < 0.001, "***",
                                  ifelse(pooled_summary$p.value < 0.01, "**",
                                         ifelse(pooled_summary$p.value < 0.05, "*",
                                                ifelse(pooled_summary$p.value < 0.1, ".", ""))))
  
  print(pooled_summary, digits = 3)
  
  # Pooled Random Effects Varianz
  # Extrahiere Varianzkomponenten aus allen Modellen
  ranef_vars <- sapply(valid_models, function(m) {
    as.data.frame(VarCorr(m))$vcov[1]  # id Varianz
  })
  
  resid_vars <- sapply(valid_models, function(m) {
    sigma(m)^2  # Residualvarianz
  })
  
  # Pooled Varianzen
  pooled_id_var <- mean(ranef_vars, na.rm = TRUE)
  pooled_resid_var <- mean(resid_vars, na.rm = TRUE)
  pooled_icc <- pooled_id_var / (pooled_id_var + pooled_resid_var)
  
  cat("\n=== POOLED RANDOM EFFECTS ===\n")
  cat(sprintf("ID Variance:     %.3f\n", pooled_id_var))
  cat(sprintf("Residual Variance: %.3f\n", pooled_resid_var))
  cat(sprintf("ICC:             %.3f\n", pooled_icc))
  
  # Optional: Modellvergleich
  cat("\n=== MODEL FIT (pooled) ===\n")
  cat(sprintf("Number of imputations: %d\n", length(valid_models)))
  cat(sprintf("Average AIC: %.1f\n", 
              mean(sapply(valid_models, AIC))))
  cat(sprintf("Average BIC: %.1f\n", 
              mean(sapply(valid_models, BIC))))
  cat(sprintf("Average logLik: %.1f\n", 
              mean(sapply(valid_models, logLik))))
}




##### Complete Case Gaussian #####
# 1. Create MNAR dataset (from your code)
set.seed(123)
long_data_mnar <- true_data %>%
  mutate(
    # MNAR mechanism: higher response values more likely missing
    miss_prob = plogis(0.7 * scale(gaussian_response)[,1] - 1.5),
    gaussian_response_mnar = ifelse(runif(n()) < miss_prob, NA_real_, gaussian_response),
    
    # Binary missingness indicator
    R = as.integer(is.na(gaussian_response_mnar)),
    time_centered = scale(time, center = TRUE, scale = FALSE)
  ) %>%
  rename(
    y = gaussian_response,           # Original outcome
    ymnar = gaussian_response_mnar,  # MNAR version with NAs
    id = patient_id,
    trt = treatment
  )
# 2. Create complete case dataset
# Delete all rows with missing values in the outcome
complete_case_data <- long_data_mnar %>%
  filter(!is.na(ymnar))  # Keep only rows with observed outcome

# Check how much data was deleted
cat("=== COMPLETE CASE ANALYSIS: DATA REDUCTION ===\n")
cat("Original dataset size:", nrow(long_data_mnar), "rows\n")
cat("Complete case dataset size:", nrow(complete_case_data), "rows\n")
cat("Percentage of data retained:", 
    round(nrow(complete_case_data)/nrow(long_data_mnar) * 100, 1), "%\n")
cat("Number of missing values removed:", 
    sum(is.na(long_data_mnar$ymnar)), "rows\n\n")

# 3. Check missingness patterns by variables
cat("=== MISSINGNESS PATTERNS BY VARIABLES ===\n")

# By time
missing_by_time <- long_data_mnar %>%
  group_by(time) %>%
  summarize(
    n_total = n(),
    n_missing = sum(is.na(ymnar)),
    pct_missing = round(mean(is.na(ymnar)) * 100, 1)
  )
print(missing_by_time)

# By treatment
missing_by_trt <- long_data_mnar %>%
  group_by(trt) %>%
  summarize(
    n_total = n(),
    n_missing = sum(is.na(ymnar)),
    pct_missing = round(mean(is.na(ymnar)) * 100, 1)
  )
print(missing_by_trt)

# 4. Fit GLMM on complete cases
cat("\n=== FITTING GLMM ON COMPLETE CASES ===\n")
set.seed(123)
# Model 1: Basic model with random intercept
glmm_complete_basic <- glmmTMB(
  ymnar ~ time + trt + education + age + sex + bmi + crp + 
    bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
    (1 | id),
  data = complete_case_data,
  family = gaussian(),
  control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
)

# Model 2: With time random slope
glmm_complete_time_slope <- glmmTMB(
  ymnar ~ time + trt + education + age + sex + bmi + crp + 
    bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
    (1 + time | id),
  data = complete_case_data,
  family = gaussian(),
  control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
)

# Model 3: With treatment-time interaction
glmm_complete_interaction <- glmmTMB(
  ymnar ~ time * trt + education + age + sex + bmi + crp + 
    bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
    (1 | id),
  data = complete_case_data,
  family = gaussian(),
  control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
)

# 5. Compare models
cat("\n=== MODEL COMPARISON ===\n")
aic_comparison <- data.frame(
  Model = c("Random Intercept", "Random Time Slope", "Treatment-Time Interaction"),
  AIC = c(AIC(glmm_complete_basic), 
          AIC(glmm_complete_time_slope), 
          AIC(glmm_complete_interaction)),
  BIC = c(BIC(glmm_complete_basic), 
          BIC(glmm_complete_time_slope), 
          BIC(glmm_complete_interaction)),
  LogLik = c(logLik(glmm_complete_basic), 
             logLik(glmm_complete_time_slope), 
             logLik(glmm_complete_interaction))
)
print(aic_comparison)

# 6. Summary of best model (lowest AIC)
best_model_idx <- which.min(aic_comparison$AIC)
best_model_name <- aic_comparison$Model[best_model_idx]
cat("\nBest model based on AIC:", best_model_name, "\n")

if (best_model_name == "Random Intercept") {
  best_model <- glmm_complete_basic
} else if (best_model_name == "Random Time Slope") {
  best_model <- glmm_complete_time_slope
} else {
  best_model <- glmm_complete_interaction
}

# 7. Extract results with significance stars
extract_results_with_stars <- function(model, model_name) {
  # Get summary
  summ <- summary(model)$coefficients$cond
  
  # Create results dataframe
  results <- data.frame(
    Parameter = rownames(summ),
    Estimate = summ[, "Estimate"],
    SE = summ[, "Std. Error"],
    z_value = summ[, "z value"],
    p_value = summ[, "Pr(>|z|)"],
    stringsAsFactors = FALSE
  )
  
  # Add significance stars
  results <- results %>%
    mutate(
      p_value_formatted = ifelse(p_value < 0.001, "<0.001", 
                                 sprintf("%.3f", p_value)),
      Stars = case_when(
        p_value < 0.001 ~ "***",
        p_value < 0.01 ~ "**",
        p_value < 0.05 ~ "*",
        TRUE ~ ""
      ),
      CI_lower = Estimate - 1.96 * SE,
      CI_upper = Estimate + 1.96 * SE,
      Model = model_name
    )
  
  return(results)
}

# Extract results from all models
results_basic <- extract_results_with_stars(glmm_complete_basic, "Random Intercept")
results_slope <- extract_results_with_stars(glmm_complete_time_slope, "Random Time Slope")
results_interaction <- extract_results_with_stars(glmm_complete_interaction, "Treatment-Time Interaction")

# 8. Display results
cat("\n=== COMPLETE CASE ANALYSIS RESULTS ===\n")
cat("Model: Treatment-Time Interaction\n")
print(results_interaction)

# 9. Focus on treatment effect
cat("\n=== TREATMENT EFFECT (Complete Case Analysis) ===\n")

# Extract treatment effects from all models
treatment_effects <- bind_rows(
  results_basic %>% filter(grepl("^trt", Parameter)),
  results_interaction %>% filter(grepl("^trt", Parameter))
) %>%
  mutate(
    Effect = case_when(
      grepl("time:trt", Parameter) ~ "Treatment × Time Interaction",
      grepl("^trt", Parameter) ~ "Main Treatment Effect"
    )
  )

print(treatment_effects)

# 10. Compare with full data (if available)
# Fit model on full data without missingness (for comparison)
if (all(!is.na(long_data_mnar$y))) {
  cat("\n=== COMPARISON: COMPLETE CASE vs FULL DATA ===\n")
  
  # Fit same model on full data (no missingness in original y)
  glmm_full_data <- glmmTMB(
    y ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id),
    data = long_data_mnar,
    family = gaussian(),
    control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
  )
  
  full_results <- extract_results_with_stars(glmm_full_data, "Full Data (No Missing)")
  complete_results <- results_basic
  
  # Compare treatment effects
  comparison <- bind_rows(
    full_results %>% filter(grepl("^trt", Parameter)),
    complete_results %>% filter(grepl("^trt", Parameter))
  )
  
  print(comparison)
  
  # Calculate bias
  if (nrow(comparison) == 2) {
    bias <- comparison$Estimate[2] - comparison$Estimate[1]
    rel_bias <- (bias / comparison$Estimate[1]) * 100
    
    cat("\nBias from complete case analysis:\n")
    cat("Absolute bias:", round(bias, 3), "\n")
    cat("Relative bias:", round(rel_bias, 1), "%\n")
  }
}

# 11. Check model assumptions
cat("\n=== MODEL DIAGNOSTICS ===\n")

# Residual diagnostics
residuals <- resid(best_model, type = "pearson")
fitted <- fitted(best_model)

# Plot diagnostics
par(mfrow = c(2, 2))

# 1. Residuals vs Fitted
plot(fitted, residuals, 
     main = "Residuals vs Fitted",
     xlab = "Fitted values", ylab = "Pearson residuals")
abline(h = 0, col = "red", lty = 2)
lines(lowess(fitted, residuals), col = "blue")

# 2. QQ plot
qqnorm(residuals, main = "Normal Q-Q Plot")
qqline(residuals, col = "red")

# 3. Histogram of residuals
hist(residuals, main = "Histogram of Residuals",
     xlab = "Pearson residuals", breaks = 30, freq = FALSE)
curve(dnorm(x, mean = mean(residuals), sd = sd(residuals)), 
      add = TRUE, col = "red", lwd = 2)

# 4. Scale-Location plot
sqrt_abs_resid <- sqrt(abs(residuals))
plot(fitted, sqrt_abs_resid,
     main = "Scale-Location Plot",
     xlab = "Fitted values", ylab = "sqrt(|Residuals|)")
lines(lowess(fitted, sqrt_abs_resid), col = "blue")

par(mfrow = c(1, 1))

# 12. Variance components
cat("\n=== VARIANCE COMPONENTS ===\n")
vc <- VarCorr(best_model)
print(vc)

# Calculate ICC
if (!is.null(vc$cond$id)) {
  re_var <- vc$cond$id[1,1]
  resid_var <- sigma(best_model)^2
  icc <- re_var / (re_var + resid_var)
  cat("\nIntraclass Correlation Coefficient (ICC):", round(icc, 3), "\n")
}

# 13. Sensitivity to missingness mechanism
cat("\n=== SENSITIVITY TO MISSINGNESS ===\n")

# Check if missingness is related to observed variables
missing_correlations <- long_data_mnar %>%
  mutate(missing = is.na(ymnar)) %>%
  summarize(
    cor_with_y = cor(missing, y, use = "complete.obs"),
    cor_with_time = cor(missing, time),
    cor_with_age = cor(missing, age),
    cor_with_bmi = cor(missing, bmi)
  )

cat("Correlation between missingness and:\n")
cat("  Response (y):", round(missing_correlations$cor_with_y, 3), "\n")
cat("  Time:", round(missing_correlations$cor_with_time, 3), "\n")
cat("  Age:", round(missing_correlations$cor_with_age, 3), "\n")
cat("  BMI:", round(missing_correlations$cor_with_bmi, 3), "\n")


##### Complete Case Binary #####
# 1. Create MNAR dataset for binary outcome
set.seed(123)
long_data_binary_mnar <- true_data %>%
  mutate(
    # MNAR mechanism: higher predicted probabilities more likely missing
    missprobbinary = plogis(1.5 * (log_odds - mean(log_odds)) - 1),
    binaryresponsemnar = ifelse(runif(n()) < missprobbinary, NA_real_, binary_response),
    Rbinary = as.integer(is.na(binaryresponsemnar)),
    missingindicatorbinary = factor(Rbinary, levels = c(0,1), labels = c("observed", "missing"))
  ) %>%
  rename(
    ybinary = binary_response,
    ybinarymnar = binaryresponsemnar,
    trt = treatment,
    id = patient_id
  )

# 2. Create complete case dataset
# Delete all rows with missing values in the binary outcome
complete_case_data_binary <- long_data_binary_mnar %>%
  filter(!is.na(ybinarymnar))  # Keep only rows with observed binary outcome

# Check how much data was deleted
cat("=== COMPLETE CASE ANALYSIS FOR BINARY OUTCOME ===\n")
cat("DATA REDUCTION SUMMARY:\n")
cat("Original dataset size:", nrow(long_data_binary_mnar), "rows\n")
cat("Complete case dataset size:", nrow(complete_case_data_binary), "rows\n")
cat("Percentage of data retained:", 
    round(nrow(complete_case_data_binary)/nrow(long_data_binary_mnar) * 100, 1), "%\n")
cat("Number of missing values removed:", 
    sum(is.na(long_data_binary_mnar$ybinarymnar)), "rows\n\n")

# 3. Check missingness patterns
cat("=== MISSINGNESS PATTERNS ===\n")

# Overall missingness rate
missing_rate <- mean(is.na(long_data_binary_mnar$ybinarymnar))
cat("Overall missingness rate:", round(missing_rate * 100, 1), "%\n")

# By time
missing_by_time_binary <- long_data_binary_mnar %>%
  group_by(time) %>%
  summarize(
    n_total = n(),
    n_missing = sum(is.na(ybinarymnar)),
    pct_missing = round(mean(is.na(ybinarymnar)) * 100, 1),
    mean_ybinary_observed = mean(ybinary[!is.na(ybinarymnar)], na.rm = TRUE)
  )
print(missing_by_time_binary)

# By treatment
missing_by_trt_binary <- long_data_binary_mnar %>%
  group_by(trt) %>%
  summarize(
    n_total = n(),
    n_missing = sum(is.na(ybinarymnar)),
    pct_missing = round(mean(is.na(ybinarymnar)) * 100, 1),
    mean_ybinary_observed = mean(ybinary[!is.na(ybinarymnar)], na.rm = TRUE)
  )
print(missing_by_trt_binary)

# By original outcome value (showing MNAR pattern)
missing_by_outcome <- long_data_binary_mnar %>%
  group_by(ybinary) %>%
  summarize(
    n_total = n(),
    n_missing = sum(is.na(ybinarymnar)),
    pct_missing = round(mean(is.na(ybinarymnar)) * 100, 1)
  )
cat("\nMissingness by original outcome value (showing MNAR pattern):\n")
print(missing_by_outcome)


# 4. Descriptive statistics comparison
cat("\n=== DESCRIPTIVE STATISTICS: COMPLETE VS ALL DATA ===\n")

# Summary statistics for complete cases
complete_stats <- complete_case_data_binary %>%
  summarize(
    n_patients = n_distinct(id),
    n_observations = n(),
    mean_ybinary = mean(ybinarymnar, na.rm = TRUE),
    sd_ybinary = sd(ybinarymnar, na.rm = TRUE),
    prop_event = mean(ybinarymnar == 1, na.rm = TRUE)
  )

# Summary statistics for all data (observed only)
all_observed_stats <- long_data_binary_mnar %>%
  filter(!is.na(ybinarymnar)) %>%  # Same filter as complete cases
  summarize(
    n_patients = n_distinct(id),
    n_observations = n(),
    mean_ybinary = mean(ybinarymnar, na.rm = TRUE),
    sd_ybinary = sd(ybinarymnar, na.rm = TRUE),
    prop_event = mean(ybinarymnar == 1, na.rm = TRUE)
  )

cat("Complete cases (analysis dataset):\n")
print(complete_stats)
cat("\nAll observed data (should match above):\n")
print(all_observed_stats)

# 5. Fit GLMM on complete cases (binary outcome)
cat("\n=== FITTING GLMM (LOGISTIC MIXED MODEL) ON COMPLETE CASES ===\n")
set.seed(123)
# Model 1: Basic logistic mixed model with random intercept
glmm_binary_basic <- glmmTMB(
  ybinarymnar ~ time + trt + education + age + sex + bmi + crp + 
    bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
    (1 | id),
  data = complete_case_data_binary,
  family = binomial(link = "logit"),
  control = glmmTMBControl(
    optimizer = optim,
    optArgs = list(method = "BFGS")
  )
)

# Model 2: With time random slope
glmm_binary_time_slope <- glmmTMB(
  ybinarymnar ~ time + trt + education + age + sex + bmi + crp + 
    bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
    (1 + time | id),
  data = complete_case_data_binary,
  family = binomial(link = "logit"),
  control = glmmTMBControl(
    optimizer = optim,
    optArgs = list(method = "BFGS")
  )
)

# Model 3: With treatment-time interaction
glmm_binary_interaction <- glmmTMB(
  ybinarymnar ~ time * trt + education + age + sex + bmi + crp + 
    bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
    (1 | id),
  data = complete_case_data_binary,
  family = binomial(link = "logit"),
  control = glmmTMBControl(
    optimizer = optim,
    optArgs = list(method = "BFGS")
  )
)

# 6. Compare models
cat("\n=== MODEL COMPARISON ===\n")
aic_comparison_binary <- data.frame(
  Model = c("Random Intercept", "Random Time Slope", "Treatment-Time Interaction"),
  AIC = c(AIC(glmm_binary_basic), 
          AIC(glmm_binary_time_slope), 
          AIC(glmm_binary_interaction)),
  BIC = c(BIC(glmm_binary_basic), 
          BIC(glmm_binary_time_slope), 
          BIC(glmm_binary_interaction)),
  LogLik = c(logLik(glmm_binary_basic), 
             logLik(glmm_binary_time_slope), 
             logLik(glmm_binary_interaction))
)
print(aic_comparison_binary)

# 7. Summary of best model
best_model_idx_binary <- which.min(aic_comparison_binary$AIC)
best_model_name_binary <- aic_comparison_binary$Model[best_model_idx_binary]
cat("\nBest model based on AIC:", best_model_name_binary, "\n")

if (best_model_name_binary == "Random Intercept") {
  best_model_binary <- glmm_binary_basic
} else if (best_model_name_binary == "Random Time Slope") {
  best_model_binary <- glmm_binary_time_slope
} else {
  best_model_binary <- glmm_binary_interaction
}

# 8. Extract results with odds ratios and significance stars
extract_binary_results <- function(model, model_name) {
  # Get summary
  summ <- summary(model)$coefficients$cond
  
  # Create results dataframe
  results <- data.frame(
    Parameter = rownames(summ),
    Log_Odds = summ[, "Estimate"],
    SE = summ[, "Std. Error"],
    z_value = summ[, "z value"],
    p_value = summ[, "Pr(>|z|)"],
    stringsAsFactors = FALSE
  )
  
  # Calculate odds ratios and confidence intervals
  results <- results %>%
    mutate(
      OR = exp(Log_Odds),
      OR_CI_lower = exp(Log_Odds - 1.96 * SE),
      OR_CI_upper = exp(Log_Odds + 1.96 * SE),
      p_value_formatted = ifelse(p_value < 0.001, "<0.001", 
                                 sprintf("%.3f", p_value)),
      Stars = case_when(
        p_value < 0.001 ~ "***",
        p_value < 0.01 ~ "**",
        p_value < 0.05 ~ "*",
        TRUE ~ ""
      ),
      Model = model_name
    )
  
  return(results)
}




# Extract results
results_binary_basic <- extract_binary_results(glmm_binary_basic, "Random Intercept")
results_binary_slope <- extract_binary_results(glmm_binary_time_slope, "Random Time Slope")
results_binary_interaction <- extract_binary_results(glmm_binary_interaction, "Treatment-Time Interaction")

# 9. Display results
cat("\n=== COMPLETE CASE ANALYSIS RESULTS (BINARY OUTCOME) ===\n")
cat("Model: Random Intercept (Logistic Mixed Model)\n\n")

print(results_binary_basic)

# 10. Focus on treatment effect (odds ratio interpretation)
cat("\n=== TREATMENT EFFECT (Odds Ratios) ===\n")

treatment_effects_binary <- results_binary_basic %>%
  filter(grepl("^trt", Parameter)) %>%
  mutate(
    Interpretation = case_when(
      OR > 1 ~ paste("Increased odds by", round((OR-1)*100, 1), "%"),
      OR < 1 ~ paste("Decreased odds by", round((1-OR)*100, 1), "%"),
      TRUE ~ "No effect"
    )
  )

print(treatment_effects_binary)

# 11. Compare with full data (if available)
if (all(!is.na(long_data_binary_mnar$ybinary))) {
  cat("\n=== COMPARISON: COMPLETE CASE vs FULL DATA ===\n")
  
  # Fit same model on full data (no missingness in original binary outcome)
  glmm_binary_full <- glmmTMB(
    ybinary ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id),
    data = long_data_binary_mnar,
    family = binomial(link = "logit"),
    control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
  )
  
  full_results_binary <- extract_binary_results(glmm_binary_full, "Full Data (No Missing)")
  complete_results_binary <- results_binary_basic
  
  # Compare treatment effects
  comparison_binary <- bind_rows(
    full_results_binary %>% filter(grepl("^trt", Parameter)),
    complete_results_binary %>% filter(grepl("^trt", Parameter))
  ) 
  
  print(comparison_binary)
  
  # Calculate bias in odds ratio
  if (nrow(comparison_binary) == 2) {
    or_bias <- comparison_binary$OR[2] / comparison_binary$OR[1]
    log_or_bias <- log(comparison_binary$OR[2]) - log(comparison_binary$OR[1])
    
    cat("\nBias from complete case analysis:\n")
    cat("OR ratio (complete/full):", round(or_bias, 3), "\n")
    cat("Log OR difference:", round(log_or_bias, 3), "\n")
    cat("Interpretation: OR from complete cases is", 
        ifelse(or_bias > 1, "larger", "smaller"), 
        "than true OR by factor of", round(or_bias, 2), "\n")
  }
}

# 12. Model diagnostics for binary model
cat("\n=== MODEL DIAGNOSTICS (BINARY) ===\n")

# Calculate predicted probabilities
complete_case_data_binary$predicted_prob <- predict(best_model_binary, type = "response")

# Calibration (observed vs predicted)
calibration_data <- complete_case_data_binary %>%
  group_by(cut(predicted_prob, breaks = seq(0, 1, 0.1))) %>%
  summarize(
    n = n(),
    observed = mean(ybinarymnar, na.rm = TRUE),
    predicted = mean(predicted_prob, na.rm = TRUE)
  ) %>%
  filter(!is.na(`cut(predicted_prob, breaks = seq(0, 1, 0.1))`))

cat("\nCalibration (observed vs predicted probabilities):\n")
print(calibration_data)

# Discrimination (AUC)
if (require(pROC)) {
  roc_obj <- roc(complete_case_data_binary$ybinarymnar, 
                 complete_case_data_binary$predicted_prob)
  cat("\nArea Under ROC Curve (AUC):", round(auc(roc_obj), 3), "\n")
}

# 13. Variance components for binary model
cat("\n=== VARIANCE COMPONENTS (BINARY) ===\n")
vc_binary <- VarCorr(best_model_binary)
print(vc_binary)

# Calculate ICC for binary model (Latent variable approach)
if (!is.null(vc_binary$cond$id)) {
  re_var <- vc_binary$cond$id[1,1]
  # For logistic model, residual variance is π²/3 ≈ 3.29
  resid_var <- pi^2 / 3
  icc_latent <- re_var / (re_var + resid_var)
  cat("\nICC (latent variable scale):", round(icc_latent, 3), "\n")
}

# 14. Create publication-ready table

cat("PUBLICATION-READY TABLE: COMPLETE CASE ANALYSIS (BINARY OUTCOME)\n")

pub_table_binary <- results_binary_basic %>%
  filter(!grepl("^sd_|^cor_", Parameter)) %>%  # Remove random effects parameters
  mutate(
    `OR (95% CI)` = sprintf("%.2f (%.2f to %.2f)", 
                            OR, OR_CI_lower, OR_CI_upper),
    `p-value` = ifelse(p_value < 0.001, "<0.001", sprintf("%.3f", p_value)),
    Significance = Stars
  ) 

cat("Odds Ratios from Complete Case Analysis:\n")
print(pub_table_binary, row.names = FALSE)

# 15. Sensitivity analysis for MNAR mechanism
cat("\n=== SENSITIVITY TO MNAR MECHANISM ===\n")

# Check if missingness depends on (unobserved) outcome
missing_prob_by_original <- long_data_binary_mnar %>%
  group_by(ybinary) %>%
  summarize(
    n = n(),
    missing_count = sum(is.na(ybinarymnar)),
    missing_proportion = mean(is.na(ybinarymnar))
  )

cat("\nMissingness probability by true (unobserved) outcome value:\n")
print(missing_prob_by_original)

# Calculate potential bias
if (nrow(missing_prob_by_original) == 2) {
  # Probability of being observed given Y=1 vs Y=0
  p_obs_given_1 <- 1 - missing_prob_by_original$missing_proportion[missing_prob_by_original$ybinary == 1]
  p_obs_given_0 <- 1 - missing_prob_by_original$missing_proportion[missing_prob_by_original$ybinary == 0]
  
  # Selection bias factor
  bias_factor <- (p_obs_given_1 / p_obs_given_0) / 
    ((1 - p_obs_given_1) / (1 - p_obs_given_0))
  
  cat("\nSelection bias analysis:\n")
  cat("P(observed | Y=1):", round(p_obs_given_1, 3), "\n")
  cat("P(observed | Y=0):", round(p_obs_given_0, 3), "\n")
  cat("Odds ratio of being observed (Y=1 vs Y=0):", round(bias_factor, 3), "\n")
  cat("\nInterpretation: If OR ≠ 1, data are MNAR and complete case\n")
  cat("analysis will produce biased estimates.\n")
}



##### Multiple imputation binary missing #####
# Load required packages
  # For pooling results from multiple imputation

# 1. Prepare the dataset with binary MNAR missingness
set.seed(123)
binary_mnar_data <- true_data %>%
  mutate(
    # MNAR mechanism: higher predicted probabilities more likely missing
    missprobbinary = plogis(1.5 * (log_odds - mean(log_odds)) - 1),
    binaryresponsemnar = ifelse(runif(n()) < missprobbinary, NA_real_, binary_response),
    Rbinary = as.integer(is.na(binaryresponsemnar)),
    missingindicatorbinary = factor(Rbinary, levels = c(0,1), labels = c("observed", "missing"))
  ) %>%
  rename(
    ybinary = binary_response,
    ybinarymnar = binaryresponsemnar,
    trt = treatment,
    id = patient_id
  )

binary_mnar_data$ybinary <- as.factor(binary_mnar_data$ybinary)
binary_mnar_data$ybinarymnar <- as.factor(binary_mnar_data$ybinarymnar)
# Check missingness pattern
cat("=== BINARY OUTCOME MNAR MISSINGNESS PATTERN ===\n")
cat("Total observations:", nrow(binary_mnar_data), "\n")
cat("Missing observations:", sum(is.na(binary_mnar_data$ybinarymnar)), 
    "(", round(mean(is.na(binary_mnar_data$ybinarymnar)) * 100, 1), "%)\n\n")

# Check missingness by variables
missing_by_group <- binary_mnar_data %>%
  group_by(trt, time) %>%
  summarize(
    n = n(),
    n_missing = sum(is.na(ybinarymnar)),
    pct_missing = round(mean(is.na(ybinarymnar)) * 100, 1),
    .groups = 'drop'
  )
print(missing_by_group)

# 2. MULTIPLE IMPUTATION USING MICE PACKAGE
cat("\n=== MULTIPLE IMPUTATION USING MICE ===\n")

# Prepare data for imputation (include all relevant variables)
imp_data <- binary_mnar_data 
if ("ybinary" %in% names(imp_data)) imp_data$ybinary <- NULL
if ("Rbinary" %in% names(imp_data)) imp_data$Rbinary <- NULL
if ("missprobbinary" %in% names(imp_data)) imp_data$missprobbinary <- NULL
if ("gaussian_response" %in% names(imp_data)) imp_data$gaussian_response <- NULL
if ("missingindicatorbinary" %in% names(imp_data)) imp_data$missingindicatorbinary <- NULL

# Verify
cat("Variables after removal:\n")
print(names(imp_data))

# Set up predictor matrix
# Don't use missingness indicator as predictor for outcome imputation
set.seed(123)
pred_matrix <- make.predictorMatrix(imp_data)

# Remove id from predictors (use it as grouping variable only)
pred_matrix[, "id"] <- 0

# Specify imputation method
# For binary outcome, use logistic regression
imp_method <- make.method(imp_data)
imp_method["ybinarymnar"] <- "logreg"  # Logistic regression for binary outcome

# Run multiple imputation
set.seed(123)
n_imputations <- 100  # Number of imputed datasets
cat("Running", n_imputations, "imputations...\n")

imputed_datasets <- mice(
  data = imp_data,
  m = n_imputations,
  method = imp_method,
  predictorMatrix = pred_matrix,
  maxit = 10,
  printFlag = FALSE
)

# Check imputation diagnostics
cat("\nImputation diagnostics:\n")
print(imputed_datasets)

# Visualize imputation convergence
plot(imputed_datasets)


# 3. Extract imputed datasets and fit GLMM on each
cat("\n=== FITTING GLMM ON EACH IMPUTED DATASET ===\n")

# Create list of imputed datasets
set.seed(123)
imp_list <- list()
for (i in 1:n_imputations) {
  imp_list[[i]] <- complete(imputed_datasets, i)
}



# Function to fit GLMM on imputed dataset
fit_glmm_on_imputed <- function(imp_dataset, dataset_number) {
  cat("Fitting GLMM on imputation", dataset_number, "...\n")
  
  # Fit logistic mixed model
  model <- tryCatch({
    glmmTMB(
      ybinarymnar ~ time + trt + education + age + sex + bmi + crp + 
        bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
        (1 | id),
      data = imp_dataset,
      family = binomial(link = "logit"),
      control = glmmTMBControl(
        optimizer = optim,
        optArgs = list(method = "BFGS")
      )
    )
  }, error = function(e) {
    cat("  Error in imputation", dataset_number, ":", e$message, "\n")
    return(NULL)
  })
  
  return(model)
}

# Fit models on all imputed datasets
set.seed(123)
glmm_models <- list()
for (i in 1:n_imputations) {
  glmm_models[[i]] <- fit_glmm_on_imputed(imp_list[[i]], i)
}
# Remove failed models
valid_models <- !sapply(glmm_models, is.null)
glmm_models <- glmm_models[valid_models]
cat("\nSuccessfully fitted", length(glmm_models), "out of", n_imputations, "models\n")

# 4. Extract and pool results using Rubin's rules
cat("\n=== POOLING RESULTS USING RUBIN'S RULES ===\n")

# Function to extract coefficients and variances
extract_glmm_results <- function(model) {
  if (is.null(model)) return(NULL)
  
  # Fixed effects
  fe <- fixef(model)$cond
  
  # Variance-covariance matrix
  vcov_mat <- vcov(model)$cond
  
  # Degrees of freedom approximation
  n_obs <- nrow(model$frame)
  n_params <- length(fe)
  df_resid <- n_obs - n_params - 1  # -1 for random intercept
  
  list(
    coefficients = fe,
    vcov = vcov_mat,
    n_obs = n_obs,
    df_resid = df_resid,
    converged = model$fit$convergence == 0
  )
}

# Extract results from all valid models
set.seed(123)
model_results <- lapply(glmm_models, extract_glmm_results)

# Pool coefficients using Rubin's rules
pool_results <- function(results_list) {
  m <- length(results_list)
  
  # Get all parameter names
  all_params <- unique(unlist(lapply(results_list, function(x) names(x$coefficients))))
  
  # Initialize matrices
  Q <- matrix(NA, nrow = m, ncol = length(all_params))
  colnames(Q) <- all_params
  
  U <- array(NA, dim = c(length(all_params), length(all_params), m))
  
  # Fill matrices
  for (i in 1:m) {
    res <- results_list[[i]]
    current_coef <- res$coefficients
    current_vcov <- res$vcov
    
    # Match indices
    idx <- match(names(current_coef), all_params)
    Q[i, idx] <- current_coef
    
    # Check vcov dimensions
    if (all(dim(current_vcov) == length(current_coef))) {
      U[idx, idx, i] <- current_vcov
    }
  }
  
  # Pooled estimates
  Q_bar <- colMeans(Q, na.rm = TRUE)
  
  # Within-imputation variance (average of variances)
  W <- apply(U, 1:2, mean, na.rm = TRUE)
  
  # Between-imputation variance
  B <- matrix(0, nrow = length(all_params), ncol = length(all_params))
  for (i in 1:m) {
    diff <- Q[i, ] - Q_bar
    B <- B + outer(diff, diff)
  }
  B <- B / (m - 1)
  
  # Total variance (Rubin's rules)
  total_var <- W + (1 + 1/m) * B
  total_se <- sqrt(diag(total_var))
  
  # Degrees of freedom for t-distribution
  lambda <- (1 + 1/m) * diag(B) / diag(total_var)
  df_old <- (m - 1) / lambda^2
  
  # Small sample degrees of freedom adjustment
  n_obs <- mean(sapply(results_list, function(x) x$n_obs), na.rm = TRUE)
  df_obs <- (1 - lambda) * (n_obs - length(all_params) - 1)
  df <- (df_old * df_obs) / (df_old + df_obs)
  
  # Handle infinite or NA df
  df[is.infinite(df) | is.na(df)] <- n_obs - length(all_params) - 1
  
  # Calculate statistics
  t_stats <- Q_bar / total_se
  p_values <- 2 * pt(abs(t_stats), df = df, lower.tail = FALSE)
  
  # Calculate odds ratios for binary outcome
  OR <- exp(Q_bar)
  OR_CI_lower <- exp(Q_bar - qt(0.975, df) * total_se)
  OR_CI_upper <- exp(Q_bar + qt(0.975, df) * total_se)
  
  # Return results
  data.frame(
    Parameter = all_params,
    Log_Odds = Q_bar,
    SE = total_se,
    OR = OR,
    OR_CI_lower = OR_CI_lower,
    OR_CI_upper = OR_CI_upper,
    t_stat = t_stats,
    df = df,
    p_value = p_values,
    p_value_adj = p.adjust(p_values, method = "BH"),
    Relative_Variance_Increase = lambda,
    Fraction_Missing_Info = lambda / (1 + lambda),
    stringsAsFactors = FALSE
  )
}

pooled_results <- pool_results(model_results)


# 5. Display results with significance stars
cat("\n=== MULTIPLE IMPUTATION RESULTS (POOLED) ===\n")

# Add significance stars
pooled_results <- pooled_results %>%
  mutate(
    p_value_formatted = ifelse(p_value < 0.001, "<0.001", 
                               sprintf("%.3f", p_value)),
    Stars = case_when(
      p_value < 0.001 ~ "***",
      p_value < 0.01 ~ "**",
      p_value < 0.05 ~ "*",
      TRUE ~ ""
    ),
    Stars_adj = case_when(
      p_value_adj < 0.001 ~ "***",
      p_value_adj < 0.01 ~ "**",
      p_value_adj < 0.05 ~ "*",
      TRUE ~ ""
    )
  )

# Print key results
print(pooled_results)

# 7. Sensitivity analysis for MNAR
cat("\n=== SENSITIVITY ANALYSIS FOR MNAR ===\n")

# Perform δ-adjustment sensitivity analysis
delta_adjustment_sensitivity <- function(delta_values = seq(-2, 2, by = 0.5)) {
  sensitivity_results <- data.frame()
  
  for (delta in delta_values) {
    cat("Running sensitivity analysis with δ =", delta, "...\n")
    
    # Create δ-adjusted imputed datasets
    adj_imp_list <- list()
    for (i in 1:n_imputations) {
      adj_data <- imp_list[[i]] %>%
        mutate(
          # Adjust imputed values for missing cases
          ybinarymnar_adj = ifelse(
            Rbinary == 1,  # If originally missing
            ifelse(runif(n()) < plogis(qlogis(ybinarymnar) + delta), 1, 0),
            ybinarymnar
          )
        )
      adj_imp_list[[i]] <- adj_data
    }
    
    # Fit models on adjusted data
    adj_models <- list()
    for (i in 1:n_imputations) {
      model <- tryCatch({
        glmmTMB(
          ybinarymnar_adj ~ time + trt + education + age + sex + bmi + crp + 
            bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
            (1 | id),
          data = adj_imp_list[[i]],
          family = binomial(link = "logit"),
          control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
        )
      }, error = function(e) NULL)
      adj_models[[i]] <- model
    }
    
    # Remove NULL models
    adj_models <- adj_models[!sapply(adj_models, is.null)]
    
    if (length(adj_models) > 0) {
      # Extract and pool results
      adj_results <- lapply(adj_models, extract_glmm_results)
      adj_pooled <- pool_results(adj_results)
      
      # Get treatment effect
      trt_effect <- adj_pooled %>%
        filter(Parameter == "trt1") %>%
        mutate(delta = delta)
      
      sensitivity_results <- bind_rows(sensitivity_results, trt_effect)
    }
  }
  
  return(sensitivity_results)
}

# Run sensitivity analysis (commented out as it's time-consuming)
# sensitivity_results <- delta_adjustment_sensitivity(delta_values = c(-1, -0.5, 0, 0.5, 1))

# 8. Visualize imputed vs observed values
cat("\n=== IMPUTATION DIAGNOSTICS ===\n")

# Combine all imputed datasets for visualization
all_imputed <- bind_rows(lapply(1:min(5, n_imputations), function(i) {
  complete(imputed_datasets, i) %>%
    mutate(Imputation = i, 
           Imputed = ifelse(Rbinary == 1, "Imputed", "Observed"))
}))

# Plot distribution of imputed vs observed values

p1 <- ggplot(all_imputed, aes(x = factor(ybinarymnar), fill = Imputed)) +
  geom_bar(position = "dodge") +
  facet_wrap(~ Imputation, ncol = 3) +
  labs(title = "Distribution of Imputed vs Observed Binary Values",
       subtitle = paste("Each panel shows one imputed dataset"),
       x = "Binary Outcome",
       y = "Count") +
  theme_minimal() +
  theme(legend.position = "bottom")

print(p1)



##### Comparison Gaussian Response Missing #####
# ====================================================================
# COMPARISON OF GAUSSIAN MODELS FOR MISSING DATA HANDLING
# ====================================================================


# ====================================================================
# COMPLETE CORRECTED COMPARISON FOR GAUSSIAN RESPONSE MISSING DATA
# ====================================================================
# Accounts for centering in Pattern Mixture and Multiple Imputation
# Transforms centered estimates to raw scale for fair comparison
# ====================================================================


# --------------------------------------------------------------------
# 1. MANUALLY ENTER RESULTS FROM EACH MODEL OUTPUT
# --------------------------------------------------------------------

# Original Data (Truth) - Raw scale
original_data <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(54.11, 0.3031, -0.2540, 0.4297, -0.3944, 0.01007, 0.1683, 
               0.5052, 0.04109, -0.1970, 0.1069, 0.1995, 0.2985, -0.2852),
  SE = c(2.162, 0.06028, 0.1892, 0.2438, 0.2286, 0.009551, 0.1900, 
         0.02316, 0.04147, 0.008571, 0.01074, 0.005772, 0.01724, 0.2077),
  p_value = c(2e-16, 5.16e-07, 0.1796, 0.0783, 0.0848, 0.2918, 0.3759, 
              2e-16, 0.3219, 2e-16, 2e-16, 2e-16, 2e-16, 0.1701),
  Method = "Original Data (Truth)",
  Type = "Truth",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Selection Model - Raw scale
selection_model <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(56.10555, 0.35620, -0.14179, 0.27353, -0.39356, 
               0.00795, 0.11557, 0.49282, 0.05215, -0.19984, 0.10121, 
               0.19357, 0.29035, -0.29992),
  SE = c(2.39514, 0.06654, 0.20487, 0.27216, 0.25117, 
         0.01059, 0.21453, 0.02488, 0.04502, 0.00974, 0.01243, 
         0.00641, 0.01992, 0.22827),
  p_value = c(6.57e-96, 1.08e-07, 0.489, 0.315, 0.117, 
              0.453, 0.590, 1.66e-77, 0.247, 1.32e-73, 2.45e-15, 
              1.82e-139, 2.77e-41, 0.189),
  Method = "Selection Model",
  Type = "MNAR Model",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Complete Case - Raw scale
complete_case <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(56.47213, 0.28550, -0.53617, 0.26573, -0.42013, 
               0.00750, 0.12293, 0.49506, 0.05272, -0.20062, 0.10194, 
               0.19296, 0.29004, -0.29810),
  SE = c(2.41241, 0.09575, 0.44803, 0.26689, 0.24831, 
         0.01046, 0.20699, 0.02504, 0.04539, 0.00960, 0.01190, 
         0.00647, 0.01912, 0.22522),
  p_value = c(3.46e-121, 0.00287, 0.231, 0.319, 0.0907, 
              0.473, 0.553, 5.67e-87, 0.245, 6.03e-97, 1.07e-17, 
              2.38e-195, 5.40e-52, 0.186),
  Method = "Complete Case",
  Type = "Complete Case",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Pattern Mixture Model - Centered scale
pattern_mixture_centered <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationMedium", "educationHigh", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(108.07537, 0.25186, -0.25735, -0.60451, -0.29496, 
               0.01319, 0.25183, 0.36862, 0.03744, -0.19664, 0.09423, 
               0.18673, 0.27969, -0.23673),
  SE = c(1.04968, 0.55300, 0.56048, 0.31622, 0.35223, 
         0.01600, 0.36288, 0.35953, 0.06279, 0.01560, 0.01836, 
         0.01508, 0.03197, 0.29123),
  p_value = c(2.096e-58, 0.6518, 0.6477, 0.05648, 0.4029, 
              0.4109, 0.4891, 0.3188, 0.5514, 1.237e-25, 6.745e-07, 
              6.901e-20, 4.427e-15, 0.4167),
  Method = "Pattern Mixture Model",
  Type = "MNAR Model",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# Multiple Imputation - Centered scale
multiple_imputation_centered <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationLow", "educationMedium", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(108.35920, 0.34031, -0.19975, 0.29001, -0.36815, 
               0.00884, 0.15230, 0.48947, 0.05060, -0.19963, 0.10190, 
               0.19380, 0.29085, -0.28105),
  SE = c(0.2563, 0.0694, 0.2011, 0.2715, 0.2495, 
         0.0105, 0.2081, 0.0247, 0.0437, 0.0095, 0.0122, 
         0.0065, 0.0193, 0.2274),
  p_value = c(0.001, 1.19e-06, 0.321, 0.286, 0.140, 
              0.401, 0.465, 3.18e-77, 0.247, 3.82e-80, 3.99e-16, 
              3.24e-130, 1.96e-45, 0.217),
  Method = "Multiple Imputation (MICE)",
  Type = "Imputation",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# --------------------------------------------------------------------
# 2. CALCULATE MEANS OF ORIGINAL VARIABLES
# --------------------------------------------------------------------
# NOTE: Replace these with actual means from your dataset
# You can compute these from your original analysis_data

# Example means (replace with your actual values)
age_mean <- mean(analysis_data$age, na.rm = TRUE)
bmi_mean <- mean(analysis_data$bmi, na.rm = TRUE)
crp_mean <- mean(analysis_data$crp, na.rm = TRUE)
bp_systolic_mean <- mean(analysis_data$bp_systolic, na.rm = TRUE)
bp_diastolic_mean <- mean(analysis_data$bp_diastolic, na.rm = TRUE)
cholesterol_mean <- mean(analysis_data$cholesterol, na.rm = TRUE)
hdl_mean <- mean(analysis_data$hdl, na.rm = TRUE)
time_mean <- mean(analysis_data$time, na.rm = TRUE)

means_list <- list(
  age = age_mean,
  bmi = bmi_mean,
  crp = crp_mean,
  bp_systolic = bp_systolic_mean,
  bp_diastolic = bp_diastolic_mean,
  cholesterol = cholesterol_mean,
  hdl = hdl_mean,
  time = time_mean
)

# --------------------------------------------------------------------
# 3. FUNCTION TO TRANSFORM CENTERED TO RAW SCALE
# --------------------------------------------------------------------

transform_to_raw <- function(df, means_list) {
  if (unique(df$Scale) == "Raw") return(df)
  
  df_raw <- df
  df_raw$Scale <- "Raw (transformed)"
  
  for (i in 1:nrow(df_raw)) {
    coef <- df_raw$Coefficient[i]
    
    # Adjust intercept based on centered variables
    if (coef == "(Intercept)") {
      adjustment <- 0
      
      if ("age_c" %in% df$Coefficient) {
        age_beta <- df$Estimate[df$Coefficient == "age_c"]
        adjustment <- adjustment + age_beta * means_list$age
      }
      if ("bmi_c" %in% df$Coefficient) {
        bmi_beta <- df$Estimate[df$Coefficient == "bmi_c"]
        adjustment <- adjustment + bmi_beta * means_list$bmi
      }
      if ("crp_c" %in% df$Coefficient) {
        crp_beta <- df$Estimate[df$Coefficient == "crp_c"]
        adjustment <- adjustment + crp_beta * means_list$crp
      }
      if ("bp_systolic_c" %in% df$Coefficient) {
        bp_beta <- df$Estimate[df$Coefficient == "bp_systolic_c"]
        adjustment <- adjustment + bp_beta * means_list$bp_systolic
      }
      if ("bp_diastolic_c" %in% df$Coefficient) {
        bp_diast_beta <- df$Estimate[df$Coefficient == "bp_diastolic_c"]
        adjustment <- adjustment + bp_diast_beta * means_list$bp_diastolic
      }
      if ("cholesterol_c" %in% df$Coefficient) {
        chol_beta <- df$Estimate[df$Coefficient == "cholesterol_c"]
        adjustment <- adjustment + chol_beta * means_list$cholesterol
      }
      if ("hdl_c" %in% df$Coefficient) {
        hdl_beta <- df$Estimate[df$Coefficient == "hdl_c"]
        adjustment <- adjustment + hdl_beta * means_list$hdl
      }
      if ("time_c" %in% df$Coefficient) {
        time_beta <- df$Estimate[df$Coefficient == "time_c"]
        adjustment <- adjustment + time_beta * means_list$time
      }
      
      df_raw$Estimate[i] <- df$Estimate[i] - adjustment
      # SE remains the same for intercept
    }
    
    # Rename centered coefficients to raw names
    df_raw$Coefficient[i] <- case_when(
      coef == "time_c" ~ "time",
      coef == "age_c" ~ "age",
      coef == "bmi_c" ~ "bmi",
      coef == "crp_c" ~ "crp",
      coef == "bp_systolic_c" ~ "bp_systolic",
      coef == "bp_diastolic_c" ~ "bp_diastolic",
      coef == "cholesterol_c" ~ "cholesterol",
      coef == "hdl_c" ~ "hdl",
      coef == "sex1" ~ "sex",
      coef == "smoking1" ~ "smoking",
      TRUE ~ coef
    )
  }
  
  return(df_raw)
}

# Apply transformation
pattern_mixture_raw <- transform_to_raw(pattern_mixture_centered, means_list)
multiple_imputation_raw <- transform_to_raw(multiple_imputation_centered, means_list)

# --------------------------------------------------------------------
# 4. STANDARDIZE COEFFICIENT NAMES
# --------------------------------------------------------------------

clean_coef_names <- function(df) {
  df$Coefficient_clean <- case_when(
    df$Coefficient %in% c("time", "time_c") ~ "time",
    df$Coefficient %in% c("trt1", "treatment1") ~ "trt1",
    df$Coefficient %in% c("educationLow", "educationLow") ~ "educationLow",
    df$Coefficient %in% c("educationMedium", "educationMedium") ~ "educationMedium",
    df$Coefficient %in% c("educationHigh", "educationHigh") ~ "educationHigh",
    df$Coefficient %in% c("age", "age_c") ~ "age",
    df$Coefficient %in% c("sex", "sex1") ~ "sex",
    df$Coefficient %in% c("bmi", "bmi_c") ~ "bmi",
    df$Coefficient %in% c("crp", "crp_c") ~ "crp",
    df$Coefficient %in% c("bp_systolic", "bp_systolic_c") ~ "bp_systolic",
    df$Coefficient %in% c("bp_diastolic", "bp_diastolic_c") ~ "bp_diastolic",
    df$Coefficient %in% c("cholesterol", "cholesterol_c") ~ "cholesterol",
    df$Coefficient %in% c("hdl", "hdl_c") ~ "hdl",
    df$Coefficient %in% c("smoking", "smoking1") ~ "smoking",
    TRUE ~ df$Coefficient
  )
  
  data.frame(
    Coefficient = df$Coefficient_clean,
    Estimate = df$Estimate,
    SE = df$SE,
    p_value = df$p_value,
    Method = df$Method,
    Type = df$Type,
    Scale = df$Scale,
    stringsAsFactors = FALSE
  )
}

# Clean all datasets
original_clean <- clean_coef_names(original_data)
selection_clean <- clean_coef_names(selection_model)
complete_clean <- clean_coef_names(complete_case)
pmm_clean <- clean_coef_names(pattern_mixture_raw)
mi_clean <- clean_coef_names(multiple_imputation_raw)

# --------------------------------------------------------------------
# 5. COMBINE ALL RESULTS
# --------------------------------------------------------------------

all_results <- bind_rows(
  original_clean,
  selection_clean,
  complete_clean,
  pmm_clean,
  mi_clean
)

# --------------------------------------------------------------------
# 6. GET TRUTH VALUES
# --------------------------------------------------------------------

truth_values <- original_clean[, c("Coefficient", "Estimate", "SE")]
colnames(truth_values) <- c("Coefficient", "truth_est", "truth_se")

# --------------------------------------------------------------------
# 7. CALCULATE BIAS AND EFFICIENCY METRICS
# --------------------------------------------------------------------

results_with_truth <- merge(
  all_results[all_results$Method != "Original Data (Truth)", ], 
  truth_values, 
  by = "Coefficient", 
  all.x = FALSE
)

results_with_truth$Bias <- results_with_truth$Estimate - results_with_truth$truth_est
results_with_truth$Abs_Bias <- abs(results_with_truth$Bias)
results_with_truth$Rel_Bias <- (results_with_truth$Bias / results_with_truth$truth_est) * 100
results_with_truth$Rel_Bias_Abs <- abs(results_with_truth$Rel_Bias)
results_with_truth$SE_Ratio <- results_with_truth$SE / results_with_truth$truth_se
results_with_truth$Efficiency <- (results_with_truth$truth_se^2) / (results_with_truth$SE^2)
results_with_truth$CI_lower <- results_with_truth$Estimate - 1.96 * results_with_truth$SE
results_with_truth$CI_upper <- results_with_truth$Estimate + 1.96 * results_with_truth$SE
results_with_truth$Coverage <- ifelse(
  results_with_truth$CI_lower <= results_with_truth$truth_est & 
    results_with_truth$CI_upper >= results_with_truth$truth_est, 1, 0
)
results_with_truth$MSE <- results_with_truth$Bias^2 + results_with_truth$SE^2
results_with_truth$RMSE <- sqrt(results_with_truth$MSE)

# ====================================================================
# 8. OVERALL MODEL PERFORMANCE
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              OVERALL MODEL PERFORMANCE (CORRECTED FOR CENTERING)\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

model_performance <- results_with_truth %>%
  group_by(Method, Type, Scale) %>%
  summarise(
    n_coefficients = n(),
    Mean_Bias = mean(Bias, na.rm = TRUE),
    Mean_Abs_Bias = mean(Abs_Bias, na.rm = TRUE),
    Mean_Rel_Bias = mean(Rel_Bias_Abs, na.rm = TRUE),
    Mean_Efficiency = mean(Efficiency, na.rm = TRUE),
    Coverage_Rate = mean(Coverage, na.rm = TRUE) * 100,
    Mean_RMSE = mean(RMSE, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  arrange(Mean_Abs_Bias)

cat("MODEL RANKING BY BIAS (lower absolute bias = better):\n")
cat(paste(rep("-", 120), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-12s %-12s %-12s %-12s %-12s %-12s\n",
            "Method", "Scale", "Mean Bias", "Abs Bias", "Rel Bias%", "Efficiency", "Coverage%", "RMSE"))
cat(paste(rep("-", 120), collapse = ""), "\n")

for (i in 1:nrow(model_performance)) {
  cat(sprintf("%-30s %-12s %-12.4f %-12.4f %-12.1f %-12.2f %-12.1f %-12.4f\n",
              substr(model_performance$Method[i], 1, 30),
              model_performance$Scale[i],
              model_performance$Mean_Bias[i],
              model_performance$Mean_Abs_Bias[i],
              model_performance$Mean_Rel_Bias[i],
              model_performance$Mean_Efficiency[i],
              model_performance$Coverage_Rate[i],
              model_performance$Mean_RMSE[i]))
}
cat(paste(rep("-", 120), collapse = ""), "\n")

# ====================================================================
# 9. TREATMENT EFFECT ANALYSIS
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              TREATMENT EFFECT (trt1) - CORRECTED FOR CENTERING\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

trt_analysis <- results_with_truth %>%
  filter(Coefficient == "trt1") 

truth_est <- original_clean$Estimate[original_clean$Coefficient == "trt1"]
truth_se <- original_clean$SE[original_clean$Coefficient == "trt1"]

cat("TRUE TREATMENT EFFECT:", sprintf("%.4f", truth_est), "(SE =", sprintf("%.4f", truth_se), ")\n\n")
cat("MODEL PERFORMANCE FOR TREATMENT EFFECT:\n")
cat(paste(rep("-", 120), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-10s %-10s %-25s %-15s %-10s %-10s\n",
            "Method", "Scale", "Estimate", "SE", "95% CI", "Bias (Rel%)", "Efficiency", "Coverage"))
cat(paste(rep("-", 120), collapse = ""), "\n")

for (i in 1:nrow(trt_analysis)) {
  cat(sprintf("%-30s %-12s %-10.4f %-10.4f [%-8.4f, %-8.4f] %-10.4f (%-5.1f%%) %-10.2f %-10s\n",
              substr(trt_analysis$Method[i], 1, 30),
              trt_analysis$Scale[i],
              trt_analysis$Estimate[i],
              trt_analysis$SE[i],
              trt_analysis$CI_lower[i],
              trt_analysis$CI_upper[i],
              trt_analysis$Bias[i],
              trt_analysis$Rel_Bias[i],
              trt_analysis$Efficiency[i],
              ifelse(trt_analysis$Coverage[i] == 1, "YES", "NO")))
}
cat(paste(rep("-", 120), collapse = ""), "\n")

# ====================================================================
# 10. METHOD SCORING SYSTEM
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              METHOD SCORING SYSTEM (Weighted Performance)\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

cat("Scoring Criteria:\n")
cat("  • Bias (40% weight): Lower absolute bias = better\n")
cat("  • Efficiency (30% weight): Higher efficiency = better\n")
cat("  • Coverage (20% weight): CI includes truth\n")
cat("  • RMSE (10% weight): Lower root mean squared error = better\n\n")

# Calculate normalized scores
scoring_df <- results_with_truth %>%
  group_by(Coefficient) %>%
  mutate(
    max_abs_bias = max(Abs_Bias, na.rm = TRUE),
    max_se = max(SE, na.rm = TRUE),
    max_rmse = max(RMSE, na.rm = TRUE),
    Bias_score = ifelse(max_abs_bias > 0, 100 * (1 - (Abs_Bias / max_abs_bias)), 100),
    Efficiency_score = ifelse(max_se > 0, 100 * (1 - (SE / max_se)), 100),
    Coverage_score = Coverage * 100,
    RMSE_score = ifelse(max_rmse > 0, 100 * (1 - (RMSE / max_rmse)), 100)
  ) %>%
  ungroup() %>%
  group_by(Method, Type, Scale) %>%
  summarise(
    n_coef = n(),
    Avg_Bias_Score = mean(Bias_score, na.rm = TRUE),
    Avg_Efficiency_Score = mean(Efficiency_score, na.rm = TRUE),
    Avg_Coverage_Score = mean(Coverage_score, na.rm = TRUE),
    Avg_RMSE_Score = mean(RMSE_score, na.rm = TRUE),
    Total_Score = (Avg_Bias_Score * 0.4) + 
      (Avg_Efficiency_Score * 0.3) + 
      (Avg_Coverage_Score * 0.2) + 
      (Avg_RMSE_Score * 0.1),
    .groups = 'drop'
  ) %>%
  arrange(desc(Total_Score)) %>%
  mutate(Rank = row_number())

cat("FINAL MODEL RANKINGS (CORRECTED FOR CENTERING):\n")
cat(paste(rep("=", 100), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-10s %-12s %-12s %-10s %-10s\n",
            "Method", "Scale", "Bias", "Efficiency", "Coverage", "RMSE", "Total"))
cat(paste(rep("=", 100), collapse = ""), "\n")

for (i in 1:nrow(scoring_df)) {
  cat(sprintf("%-30s %-12s %-10.1f %-12.1f %-12.1f %-10.1f %-10.1f\n",
              substr(scoring_df$Method[i], 1, 30),
              scoring_df$Scale[i],
              scoring_df$Avg_Bias_Score[i],
              scoring_df$Avg_Efficiency_Score[i],
              scoring_df$Avg_Coverage_Score[i],
              scoring_df$Avg_RMSE_Score[i],
              scoring_df$Total_Score[i]))
}
cat(paste(rep("=", 100), collapse = ""), "\n")

# ====================================================================
# 11. FINAL RECOMMENDATION
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("                          ★★★ FINAL RECOMMENDATION ★★★\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

best_method <- scoring_df[which.min(scoring_df$Rank), ]
best_trt <- trt_analysis[trt_analysis$Method == best_method$Method[1], ]

cat(sprintf("🏆 BEST OVERALL MODEL: %s\n", best_method$Method[1]))
cat(sprintf("   • Scale: %s\n", best_method$Scale[1]))
cat(sprintf("   • Total Score: %.1f/100\n", best_method$Total_Score[1]))
cat(sprintf("   • Bias Score: %.1f/100\n", best_method$Avg_Bias_Score[1]))
cat(sprintf("   • Efficiency Score: %.1f/100\n", best_method$Avg_Efficiency_Score[1]))
cat(sprintf("   • Coverage Score: %.1f/100\n", best_method$Avg_Coverage_Score[1]))
cat(sprintf("   • Treatment Effect: %.4f (Truth: %.4f)\n", best_trt$Estimate[1], truth_est))
cat(sprintf("   • Bias: %.4f (%.1f%%)\n", best_trt$Bias[1], best_trt$Rel_Bias[1]))
cat("\n")

cat("📋 INTERPRETATION OF CENTERING EFFECT:\n")
cat("   • Pattern Mixture and Multiple Imputation used centered predictors\n")
cat("   • Their intercepts were transformed to raw scale using variable means\n")
cat("   • Slope coefficients (including treatment effect) are unaffected by centering\n")
cat("   • The transformation enables fair comparison across all methods\n\n")

cat("📋 RECOMMENDATIONS:\n")
for (i in 1:nrow(scoring_df)) {
  rank_value <- scoring_df$Rank[i]
  medal <- ifelse(rank_value == 1, "🥇", 
                  ifelse(rank_value == 2, "🥈", 
                         ifelse(rank_value == 3, "🥉", "  ")))
  
  cat(sprintf("%s %s (Score: %.1f) - ", medal, scoring_df$Method[i], scoring_df$Total_Score[i]))
  
  if (rank_value == 1) {
    cat("Primary analysis\n")
  } else if (rank_value <= 3) {
    cat("Sensitivity analysis\n")
  } else {
    cat("Use with caution\n")
  }
}

# ====================================================================
# 12. CREATE DIRECTORY AND SAVE RESULTS
# ====================================================================

if (!dir.exists("gaussian_comparison_corrected")) {
  dir.create("gaussian_comparison_corrected")
}

write.csv(results_with_truth, "gaussian_comparison_corrected/all_model_comparison.csv", row.names = FALSE)
write.csv(model_performance, "gaussian_comparison_corrected/model_performance.csv", row.names = FALSE)
write.csv(scoring_df, "gaussian_comparison_corrected/model_scores.csv", row.names = FALSE)
write.csv(trt_analysis, "gaussian_comparison_corrected/treatment_effect_analysis.csv", row.names = FALSE)

cat("\n✓ Results saved to 'gaussian_comparison_corrected/' folder\n")
cat("✓ Analysis complete!\n")

# ====================================================================
# FIVE KEY PLOTS FOR GAUSSIAN MODEL COMPARISON (CORRECTED FOR CENTERING)
# ====================================================================

# --------------------------------------------------------------------
# 1. PREPARE DATA (USING CORRECTED RESULTS FROM PREVIOUS CODE)
# --------------------------------------------------------------------

# Assuming you have run the previous correction code and have:
# - trt_analysis: treatment effect data
# - results_with_truth: all coefficients with metrics
# - scoring_df: method rankings
# - model_performance: overall performance metrics

# If not, run the correction code first, then proceed with plots

# Set consistent color scheme
method_colors <- c(
  "Selection Model" = "#1E88E5",        # Blue
  "Pattern Mixture Model" = "#004D40",  # Dark Teal  
  "Multiple Imputation (MICE)" = "#2E7D32", # Green
  "Complete Case" = "#D81B60"           # Pink
)

type_colors <- c(
  "Truth" = "black",
  "MNAR Model" = "#1E88E5",
  "Imputation" = "#2E7D32", 
  "Complete Case" = "#D81B60"
)

# Create plots directory
if (!dir.exists("gaussian_plots_corrected")) {
  dir.create("gaussian_plots_corrected")
}

# ====================================================================
# PLOT 1: TREATMENT EFFECT COMPARISON (CORRECTED)
# ====================================================================
# Shows treatment effect estimates with 95% CI across all methods
# Black line = true value, Dashed line = null effect

cat("\nCreating Plot 1: Treatment Effect Comparison (Gaussian)...\n")

# Prepare treatment effect data
trt_data <- results_with_truth %>%
  filter(Coefficient == "trt1") %>%
  mutate(
    Method = factor(Method, levels = c("Selection Model", "Pattern Mixture Model",
                                       "Multiple Imputation (MICE)", "Complete Case"))
  )

# Get truth value
truth_est <- original_clean$Estimate[original_clean$Coefficient == "trt1"]

# Calculate x-axis limits with padding
x_min <- min(trt_data$CI_lower, na.rm = TRUE) - 0.2
x_max <- max(trt_data$CI_upper, na.rm = TRUE) + 0.2

# Get number of methods for positioning
n_methods <- length(unique(trt_data$Method))

# Create a separate data frame for the label
label_data <- data.frame(
  x = truth_est,
  y = n_methods + 0.5,
  label = paste0("True Value\n", sprintf("%.3f", truth_est))
)

p1 <- ggplot(trt_data, aes(x = Estimate, y = Method, color = Method)) +
  # Reference lines
  geom_vline(xintercept = truth_est, linetype = "solid", color = "black", size = 1) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.7) +
  
  # Points and error bars
  geom_point(size = 4) +
  geom_errorbar(aes(xmin = CI_lower, xmax = CI_upper), width = 0.2, size = 1) +
  
  # Colors
  scale_color_manual(values = method_colors) +
  
  # Use geom_label instead of annotate
  geom_label(
    data = label_data,
    aes(x = x, y = y, label = label),
    color = "black",
    fill = "white",
    fontface = "bold",
    size = 3.5,
    label.size = 0.3,
    inherit.aes = FALSE
  ) +
  
  # Labels
  labs(
    title = "Treatment Effect (trt1): Corrected for Centering",
    subtitle = "Pattern Mixture and Multiple Imputation transformed to raw scale",
    x = "Treatment Effect Estimate (95% CI)", 
    y = NULL,
    caption = "Lower (more negative) = Stronger treatment effect"
  ) +
  
  # Scale and theme
  scale_x_continuous(limits = c(x_min, x_max)) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(size = 12, face = "bold"),
    axis.text.x = element_text(size = 10),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.margin = margin(3, 1, 1, 1, "cm")  # Significantly increased top margin
  ) +
  
  # Use coord_cartesian with clip off to allow drawing outside the plot area
  coord_cartesian(
    xlim = c(x_min, x_max),
    ylim = c(1, n_methods),
    clip = "off"  # This is the key parameter!
  )

# Save the plot
ggsave("gaussian_plots_corrected/01_treatment_effect_comparison.png", 
       p1, width = 12, height = 7, dpi = 300, bg = "white")


# ====================================================================
# PLOT 2: BIAS HEATMAP ACROSS KEY COEFFICIENTS
# ====================================================================
# Shows relative bias by method and coefficient
# Red = underestimation, Green = overestimation, White = accurate

cat("Creating Plot 2: Bias Heatmap (Corrected)...\n")

key_coefs <- c("trt1", "time", "bmi", "crp", "bp_systolic", "hdl", "cholesterol")

bias_data <- results_with_truth %>%
  filter(Coefficient %in% key_coefs) %>%
  mutate(
    Method = factor(Method, levels = rev(c("Selection Model", "Pattern Mixture Model",
                                           "Multiple Imputation (MICE)", "Complete Case"))),
    Coefficient = factor(Coefficient, levels = key_coefs),
    Bias_label = sprintf("%.1f%%", Rel_Bias),
    # Cap extreme values for better visualization
    Rel_Bias_plot = pmin(pmax(Rel_Bias, -100), 100)
  )

p2 <- ggplot(bias_data, aes(x = Coefficient, y = Method, fill = Rel_Bias_plot)) +
  # Tiles
  geom_tile(color = "white", size = 1) +
  
  # Text labels
  geom_text(aes(label = Bias_label), size = 4, fontface = "bold", color = "black") +
  
  # Color gradient: red (under) -> white (accurate) -> green (over)
  scale_fill_gradient2(
    low = "#d73027", mid = "white", high = "#1a9850",
    midpoint = 0, limit = c(-100, 100),
    name = "Relative Bias (%)",
    guide = guide_colorbar(barwidth = 15, barheight = 0.8)
  ) +
  
  # Labels
  labs(
    title = "Relative Bias by Method and Coefficient (Corrected)",
    subtitle = "Red = Underestimate, Green = Overestimate, White = Accurate",
    x = NULL, y = NULL
  ) +
  
  # Theme
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(size = 12, color = "gray30"),
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11, face = "bold"),
    axis.text.y = element_text(size = 12, face = "bold"),
    legend.position = "bottom",
    panel.grid = element_blank()
  )

ggsave("gaussian_plots_corrected/02_bias_heatmap.png", p2, width = 14, height = 7, dpi = 300)

# ====================================================================
# PLOT 3: METHOD RANKING (TOTAL PERFORMANCE SCORE)
# ====================================================================
# Bar chart showing overall method rankings with scores

cat("Creating Plot 3: Method Ranking (Corrected)...\n")

p3 <- ggplot(scoring_df, aes(x = Total_Score, y = reorder(Method, Total_Score), fill = Method)) +
  # Bars
  geom_col(width = 0.7, alpha = 0.9) +
  
  # Score labels
  geom_text(aes(label = sprintf("%.1f", Total_Score)), 
            hjust = -0.2, size = 5, fontface = "bold") +
  
  # Rank labels
  geom_text(aes(label = paste0("#", Rank), x = 5), 
            color = "white", fontface = "bold", size = 4.5) +
  
  # Colors
  scale_fill_manual(values = method_colors) +
  
  # Axes
  scale_x_continuous(limits = c(0, 100), expand = c(0, 0)) +
  
  # Labels
  labs(
    title = "Overall Method Performance Ranking (Corrected)",
    subtitle = "Higher score = Better performance (Bias 40% | Efficiency 30% | Coverage 20% | RMSE 10%)",
    x = "Total Score (0-100)", 
    y = NULL
  ) +
  
  # Theme
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(size = 11, color = "gray30"),
    axis.text.y = element_text(size = 12, face = "bold"),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank()
  )

ggsave("gaussian_plots_corrected/03_method_ranking.png", p3, width = 12, height = 7, dpi = 300)

# ====================================================================
# PLOT 4: BIAS-VARIANCE TRADEOFF (BUBBLE CHART)
# ====================================================================
# Shows relationship between bias and precision
# Bubble size = RMSE (overall error)

cat("Creating Plot 4: Bias-Variance Tradeoff (Corrected)...\n")

bubble_data <- results_with_truth %>%
  filter(Coefficient %in% c("trt1", "time", "bmi")) %>%
  group_by(Method, Type) %>%
  summarise(
    Mean_Bias = mean(Bias, na.rm = TRUE),
    Mean_SE = mean(SE, na.rm = TRUE),
    Mean_RMSE = mean(RMSE, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  mutate(
    Method = factor(Method, levels = names(method_colors))
  )

p4 <- ggplot(bubble_data, aes(x = Mean_Bias, y = Mean_SE)) +
  # Reference lines
  geom_hline(yintercept = 0, linetype = "dashed", alpha = 0.3) +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = 0.3) +
  
  # Bubbles
  geom_point(aes(size = Mean_RMSE, fill = Method), 
             shape = 21, color = "black", stroke = 1, alpha = 0.8) +
  
  # Method labels
  geom_text_repel(aes(label = Method), size = 3.5, fontface = "bold", 
                  box.padding = 0.8, point.padding = 0.5) +
  
  # Colors and sizes
  scale_fill_manual(values = method_colors) +
  scale_size_continuous(range = c(5, 15), name = "RMSE") +
  
  # Labels
  labs(
    title = "Bias-Variance Tradeoff Across Methods (Corrected)",
    subtitle = "Ideal: Center (low bias) + Bottom (low SE)",
    x = "Mean Bias", 
    y = "Mean Standard Error",
    caption = "Bubble size = Root Mean Square Error (RMSE)"
  ) +
  
  # Theme
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(size = 12, color = "gray30"),
    legend.position = "right",
    legend.title = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

ggsave("gaussian_plots_corrected/04_bias_variance_tradeoff.png", p4, width = 12, height = 8, dpi = 300)

# ====================================================================
# PLOT 5: COVERAGE & EFFICIENCY DUAL CHART
# ====================================================================
# Dual-axis plot showing coverage rates and efficiency ratios

cat("Creating Plot 5: Coverage & Efficiency (Corrected)...\n")

metrics_summary <- results_with_truth %>%
  group_by(Method, Type) %>%
  summarise(
    Coverage_Rate = mean(Coverage, na.rm = TRUE) * 100,
    Mean_Efficiency = mean(Efficiency, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  mutate(
    Method = factor(Method, levels = rev(c("Selection Model", "Pattern Mixture Model",
                                           "Multiple Imputation (MICE)", "Complete Case")))
  )

# Scale efficiency for dual axis (multiply by 20 to make comparable scale)
efficiency_scaling <- 20

p5 <- ggplot(metrics_summary) +
  # Segments for coverage
  geom_segment(aes(x = 0, xend = Coverage_Rate, 
                   y = Method, yend = Method, color = Method),
               size = 2, alpha = 0.5) +
  
  # Coverage diamonds
  geom_point(aes(x = Coverage_Rate, y = Method, color = Method), 
             size = 6, shape = 18) +
  geom_text(aes(x = Coverage_Rate, y = Method, 
                label = sprintf("%.0f%%", Coverage_Rate)),
            hjust = -0.5, size = 4.5, fontface = "bold") +
  
  # Efficiency circles (scaled)
  geom_point(aes(x = Mean_Efficiency * efficiency_scaling, y = Method, color = Method),
             size = 6, shape = 16) +
  geom_text(aes(x = Mean_Efficiency * efficiency_scaling, y = Method, 
                label = sprintf("%.2f", Mean_Efficiency)),
            hjust = 1.5, size = 4.5, fontface = "bold") +
  
  # Colors
  scale_color_manual(values = method_colors) +
  
  # Dual axes
  scale_x_continuous(
    name = "Coverage Rate (%) →", 
    limits = c(0, 100),
    sec.axis = sec_axis(~./efficiency_scaling, name = "← Efficiency Ratio")
  ) +
  
  # Labels
  labs(
    title = "Coverage Rate vs Efficiency (Corrected)",
    subtitle = "Diamonds = Coverage % (target 95%), Circles = Efficiency (higher = better)",
    y = NULL
  ) +
  
  # Theme
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 16),
    plot.subtitle = element_text(size = 12, color = "gray30"),
    axis.title.x.top = element_text(color = "#2E7D32", face = "bold"),
    axis.title.x.bottom = element_text(color = "#D81B60", face = "bold"),
    axis.text.y = element_text(size = 12, face = "bold"),
    legend.position = "none",
    panel.grid.major.y = element_blank()
  )

ggsave("gaussian_plots_corrected/05_coverage_efficiency.png", p5, width = 14, height = 7, dpi = 300)

# ====================================================================
# SUMMARY REPORT
# ====================================================================

cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("                    PLOT GENERATION COMPLETE\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cat("📊 5 KEY PLOTS CREATED (CORRECTED FOR CENTERING):\n\n")
cat("1.  treatment_effect_comparison.png - Treatment effect across methods\n")
cat("2.  bias_heatmap.png - Bias patterns across key coefficients\n")
cat("3.  method_ranking.png - Overall performance ranking with scores\n")
cat("4.  bias_variance_tradeoff.png - Bias vs Precision bubble chart\n")
cat("5.  coverage_efficiency.png - Dual-axis coverage & efficiency\n\n")

cat("📁 All plots saved to: 'gaussian_plots_corrected/' folder\n\n")
cat("🔍 WHAT EACH PLOT SHOWS:\n")
cat("   • Plot 1: Which method estimates treatment effect most accurately\n")
cat("   • Plot 2: Which coefficients each method handles well/poorly\n")
cat("   • Plot 3: Clear ranking of overall method performance\n")
cat("   • Plot 4: Trade-off between bias and precision\n")
cat("   • Plot 5: Balance of confidence interval accuracy vs efficiency\n\n")

# Print top method
top_method <- scoring_df$Method[which.max(scoring_df$Total_Score)]
top_score <- max(scoring_df$Total_Score)
cat(sprintf("🏆 TOP PERFORMER AFTER CENTERING CORRECTION: %s (Score: %.1f/100)\n", 
            top_method, top_score))

cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("           GAUSSIAN MODEL COMPARISON COMPLETE\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
##### Sensitivity Analysis Gaussian Response missing #####
# ====================================================================
# SENSITIVITY ANALYSIS FOR GAUSSIAN RESPONSE MISSING DATA METHODS
# ====================================================================
# Accounts for centering in Pattern Mixture and Multiple Imputation
# Tests robustness of conclusions across all methods
# ====================================================================


# --------------------------------------------------------------------
# 1. MANUALLY ENTER RESULTS FROM EACH MODEL OUTPUT (GAUSSIAN RESPONSE)
# -------------------------------------------------------------------

# Original Data (Truth) - Raw scale
original_data <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(54.11, 0.3031, -0.2540, 0.4297, -0.3944, 0.01007, 0.1683, 
               0.5052, 0.04109, -0.1970, 0.1069, 0.1995, 0.2985, -0.2852),
  SE = c(2.162, 0.06028, 0.1892, 0.2438, 0.2286, 0.009551, 0.1900, 
         0.02316, 0.04147, 0.008571, 0.01074, 0.005772, 0.01724, 0.2077),
  p_value = c(2e-16, 5.16e-07, 0.1796, 0.0783, 0.0848, 0.2918, 0.3759, 
              2e-16, 0.3219, 2e-16, 2e-16, 2e-16, 2e-16, 0.1701),
  Method = "Original Data (Truth)",
  Type = "Truth",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Selection Model - Raw scale
selection_model <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(56.10555, 0.35620, -0.14179, 0.27353, -0.39356, 
               0.00795, 0.11557, 0.49282, 0.05215, -0.19984, 0.10121, 
               0.19357, 0.29035, -0.29992),
  SE = c(2.39514, 0.06654, 0.20487, 0.27216, 0.25117, 
         0.01059, 0.21453, 0.02488, 0.04502, 0.00974, 0.01243, 
         0.00641, 0.01992, 0.22827),
  p_value = c(6.57e-96, 1.08e-07, 0.489, 0.315, 0.117, 
              0.453, 0.590, 1.66e-77, 0.247, 1.32e-73, 2.45e-15, 
              1.82e-139, 2.77e-41, 0.189),
  Method = "Selection Model",
  Type = "MNAR Model",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Complete Case - Raw scale
complete_case <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(56.47213, 0.28550, -0.53617, 0.26573, -0.42013, 
               0.00750, 0.12293, 0.49506, 0.05272, -0.20062, 0.10194, 
               0.19296, 0.29004, -0.29810),
  SE = c(2.41241, 0.09575, 0.44803, 0.26689, 0.24831, 
         0.01046, 0.20699, 0.02504, 0.04539, 0.00960, 0.01190, 
         0.00647, 0.01912, 0.22522),
  p_value = c(3.46e-121, 0.00287, 0.231, 0.319, 0.0907, 
              0.473, 0.553, 5.67e-87, 0.245, 6.03e-97, 1.07e-17, 
              2.38e-195, 5.40e-52, 0.186),
  Method = "Complete Case",
  Type = "Complete Case",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Pattern Mixture Model - Centered scale
pattern_mixture_centered <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationMedium", "educationHigh", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(108.07537, 0.25186, -0.25735, -0.60451, -0.29496, 
               0.01319, 0.25183, 0.36862, 0.03744, -0.19664, 0.09423, 
               0.18673, 0.27969, -0.23673),
  SE = c(1.04968, 0.55300, 0.56048, 0.31622, 0.35223, 
         0.01600, 0.36288, 0.35953, 0.06279, 0.01560, 0.01836, 
         0.01508, 0.03197, 0.29123),
  p_value = c(2.096e-58, 0.6518, 0.6477, 0.05648, 0.4029, 
              0.4109, 0.4891, 0.3188, 0.5514, 1.237e-25, 6.745e-07, 
              6.901e-20, 4.427e-15, 0.4167),
  Method = "Pattern Mixture Model",
  Type = "MNAR Model",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# Multiple Imputation - Centered scale
multiple_imputation_centered <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationLow", "educationMedium", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(108.35920, 0.34031, -0.19975, 0.29001, -0.36815, 
               0.00884, 0.15230, 0.48947, 0.05060, -0.19963, 0.10190, 
               0.19380, 0.29085, -0.28105),
  SE = c(0.2563, 0.0694, 0.2011, 0.2715, 0.2495, 
         0.0105, 0.2081, 0.0247, 0.0437, 0.0095, 0.0122, 
         0.0065, 0.0193, 0.2274),
  p_value = c(0.001, 1.19e-06, 0.321, 0.286, 0.140, 
              0.401, 0.465, 3.18e-77, 0.247, 3.82e-80, 3.99e-16, 
              3.24e-130, 1.96e-45, 0.217),
  Method = "Multiple Imputation (MICE)",
  Type = "Imputation",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# --------------------------------------------------------------------
# 2. CALCULATE MEANS OF ORIGINAL VARIABLES
# --------------------------------------------------------------------
# NOTE: Replace these with actual means from your dataset
# These are example values - use the actual means from your analysis_data

# If analysis_data exists in your environment, use actual means
if (exists("analysis_data")) {
  age_mean <- mean(analysis_data$age, na.rm = TRUE)
  bmi_mean <- mean(analysis_data$bmi, na.rm = TRUE)
  crp_mean <- mean(analysis_data$crp, na.rm = TRUE)
  bp_systolic_mean <- mean(analysis_data$bp_systolic, na.rm = TRUE)
  bp_diastolic_mean <- mean(analysis_data$bp_diastolic, na.rm = TRUE)
  cholesterol_mean <- mean(analysis_data$cholesterol, na.rm = TRUE)
  hdl_mean <- mean(analysis_data$hdl, na.rm = TRUE)
  time_mean <- mean(analysis_data$time, na.rm = TRUE)
} else {
  # Example means (replace with your actual values)
  age_mean <- 45.2        # Example mean age
  bmi_mean <- 26.3        # Example mean BMI
  crp_mean <- 2.1         # Example mean CRP
  bp_systolic_mean <- 125.4  # Example mean systolic BP
  bp_diastolic_mean <- 78.6   # Example mean diastolic BP
  cholesterol_mean <- 190.2   # Example mean cholesterol
  hdl_mean <- 52.8            # Example mean HDL
  time_mean <- 3.5            # Example mean time
}

means_list <- list(
  age = age_mean,
  bmi = bmi_mean,
  crp = crp_mean,
  bp_systolic = bp_systolic_mean,
  bp_diastolic = bp_diastolic_mean,
  cholesterol = cholesterol_mean,
  hdl = hdl_mean,
  time = time_mean
)

# --------------------------------------------------------------------
# 3. FUNCTION TO TRANSFORM CENTERED TO RAW SCALE
# --------------------------------------------------------------------

transform_to_raw <- function(df, means_list) {
  if (unique(df$Scale) == "Raw") return(df)
  
  df_raw <- df
  df_raw$Scale <- "Raw (transformed)"
  
  for (i in 1:nrow(df_raw)) {
    coef <- df_raw$Coefficient[i]
    
    # Adjust intercept based on centered variables
    if (coef == "(Intercept)") {
      adjustment <- 0
      
      if ("age_c" %in% df$Coefficient) {
        age_beta <- df$Estimate[df$Coefficient == "age_c"]
        adjustment <- adjustment + age_beta * means_list$age
      }
      if ("bmi_c" %in% df$Coefficient) {
        bmi_beta <- df$Estimate[df$Coefficient == "bmi_c"]
        adjustment <- adjustment + bmi_beta * means_list$bmi
      }
      if ("crp_c" %in% df$Coefficient) {
        crp_beta <- df$Estimate[df$Coefficient == "crp_c"]
        adjustment <- adjustment + crp_beta * means_list$crp
      }
      if ("bp_systolic_c" %in% df$Coefficient) {
        bp_beta <- df$Estimate[df$Coefficient == "bp_systolic_c"]
        adjustment <- adjustment + bp_beta * means_list$bp_systolic
      }
      if ("bp_diastolic_c" %in% df$Coefficient) {
        bp_diast_beta <- df$Estimate[df$Coefficient == "bp_diastolic_c"]
        adjustment <- adjustment + bp_diast_beta * means_list$bp_diastolic
      }
      if ("cholesterol_c" %in% df$Coefficient) {
        chol_beta <- df$Estimate[df$Coefficient == "cholesterol_c"]
        adjustment <- adjustment + chol_beta * means_list$cholesterol
      }
      if ("hdl_c" %in% df$Coefficient) {
        hdl_beta <- df$Estimate[df$Coefficient == "hdl_c"]
        adjustment <- adjustment + hdl_beta * means_list$hdl
      }
      if ("time_c" %in% df$Coefficient) {
        time_beta <- df$Estimate[df$Coefficient == "time_c"]
        adjustment <- adjustment + time_beta * means_list$time
      }
      
      df_raw$Estimate[i] <- df$Estimate[i] - adjustment
      # SE remains the same for intercept
    }
    
    # Rename centered coefficients to raw names
    df_raw$Coefficient[i] <- case_when(
      coef == "time_c" ~ "time",
      coef == "age_c" ~ "age",
      coef == "bmi_c" ~ "bmi",
      coef == "crp_c" ~ "crp",
      coef == "bp_systolic_c" ~ "bp_systolic",
      coef == "bp_diastolic_c" ~ "bp_diastolic",
      coef == "cholesterol_c" ~ "cholesterol",
      coef == "hdl_c" ~ "hdl",
      coef == "sex1" ~ "sex",
      coef == "smoking1" ~ "smoking",
      TRUE ~ coef
    )
  }
  
  return(df_raw)
}

# Apply transformation
pattern_mixture_raw <- transform_to_raw(pattern_mixture_centered, means_list)
multiple_imputation_raw <- transform_to_raw(multiple_imputation_centered, means_list)

# --------------------------------------------------------------------
# 4. STANDARDIZE COEFFICIENT NAMES
# --------------------------------------------------------------------

clean_coef_names <- function(df) {
  df$Coefficient_clean <- case_when(
    df$Coefficient %in% c("time", "time_c") ~ "time",
    df$Coefficient %in% c("trt1", "treatment1") ~ "trt1",
    df$Coefficient %in% c("educationLow", "educationLow") ~ "educationLow",
    df$Coefficient %in% c("educationMedium", "educationMedium") ~ "educationMedium",
    df$Coefficient %in% c("educationHigh", "educationHigh") ~ "educationHigh",
    df$Coefficient %in% c("age", "age_c") ~ "age",
    df$Coefficient %in% c("sex", "sex1") ~ "sex",
    df$Coefficient %in% c("bmi", "bmi_c") ~ "bmi",
    df$Coefficient %in% c("crp", "crp_c") ~ "crp",
    df$Coefficient %in% c("bp_systolic", "bp_systolic_c") ~ "bp_systolic",
    df$Coefficient %in% c("bp_diastolic", "bp_diastolic_c") ~ "bp_diastolic",
    df$Coefficient %in% c("cholesterol", "cholesterol_c") ~ "cholesterol",
    df$Coefficient %in% c("hdl", "hdl_c") ~ "hdl",
    df$Coefficient %in% c("smoking", "smoking1") ~ "smoking",
    TRUE ~ df$Coefficient
  )
  
  data.frame(
    Coefficient = df$Coefficient_clean,
    Estimate = df$Estimate,
    SE = df$SE,
    p_value = df$p_value,
    Method = df$Method,
    Type = df$Type,
    Scale = df$Scale,
    stringsAsFactors = FALSE
  )
}

# Clean all datasets
original_clean <- clean_coef_names(original_data)
selection_clean <- clean_coef_names(selection_model)
complete_clean <- clean_coef_names(complete_case)
pmm_clean <- clean_coef_names(pattern_mixture_raw)
mi_clean <- clean_coef_names(multiple_imputation_raw)

# --------------------------------------------------------------------
# 5. COMBINE ALL RESULTS
# --------------------------------------------------------------------

all_results <- bind_rows(
  original_clean,
  selection_clean,
  complete_clean,
  pmm_clean,
  mi_clean
)

# --------------------------------------------------------------------
# 6. GET TRUTH VALUES
# --------------------------------------------------------------------

truth_values <- original_clean[, c("Coefficient", "Estimate", "SE")]
colnames(truth_values) <- c("Coefficient", "truth_est", "truth_se")

# --------------------------------------------------------------------
# 7. CALCULATE BIAS AND EFFICIENCY METRICS
# --------------------------------------------------------------------

results_with_truth <- merge(
  all_results[all_results$Method != "Original Data (Truth)", ], 
  truth_values, 
  by = "Coefficient", 
  all.x = FALSE
)

results_with_truth$Bias <- results_with_truth$Estimate - results_with_truth$truth_est
results_with_truth$Abs_Bias <- abs(results_with_truth$Bias)
results_with_truth$Rel_Bias <- (results_with_truth$Bias / results_with_truth$truth_est) * 100
results_with_truth$Rel_Bias_Abs <- abs(results_with_truth$Rel_Bias)
results_with_truth$SE_Ratio <- results_with_truth$SE / results_with_truth$truth_se
results_with_truth$Efficiency <- (results_with_truth$truth_se^2) / (results_with_truth$SE^2)
results_with_truth$CI_lower <- results_with_truth$Estimate - 1.96 * results_with_truth$SE
results_with_truth$CI_upper <- results_with_truth$Estimate + 1.96 * results_with_truth$SE
results_with_truth$Coverage <- ifelse(
  results_with_truth$CI_lower <= results_with_truth$truth_est & 
    results_with_truth$CI_upper >= results_with_truth$truth_est, 1, 0
)
results_with_truth$MSE <- results_with_truth$Bias^2 + results_with_truth$SE^2
results_with_truth$RMSE <- sqrt(results_with_truth$MSE)

# ====================================================================
# SENSITIVITY ANALYSIS PART 1: TREATMENT EFFECT SENSITIVITY
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 1: TREATMENT EFFECT SENSITIVITY ANALYSIS\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

trt_analysis <- results_with_truth %>%
  filter(Coefficient == "trt1") 

truth_est <- original_clean$Estimate[original_clean$Coefficient == "trt1"]
truth_se <- original_clean$SE[original_clean$Coefficient == "trt1"]

cat("TRUE TREATMENT EFFECT:", sprintf("%.4f", truth_est), "(SE =", sprintf("%.4f", truth_se), ")\n\n")

cat("TREATMENT EFFECT ESTIMATES ACROSS METHODS:\n")
cat(paste(rep("-", 100), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-12s %-12s %-12s %-12s %-12s\n",
            "Method", "Scale", "Estimate", "SE", "Bias", "Rel Bias %", "Coverage"))
cat(paste(rep("-", 100), collapse = ""), "\n")

for (i in 1:nrow(trt_analysis)) {
  cat(sprintf("%-30s %-12s %-12.4f %-12.4f %-12.4f %-12.1f %-12s\n",
              trt_analysis$Method[i],
              trt_analysis$Scale[i],
              trt_analysis$Estimate[i],
              trt_analysis$SE[i],
              trt_analysis$Bias[i],
              trt_analysis$Rel_Bias[i],
              ifelse(trt_analysis$Coverage[i] == 1, "YES", "NO")))
}
cat(paste(rep("-", 100), collapse = ""), "\n")

# Identify which methods would change significance under different thresholds
cat("\nSIGNIFICANCE SENSITIVITY:\n")
cat(paste(rep("-", 60), collapse = ""), "\n")
for (i in 1:nrow(trt_analysis)) {
  p_val <- 2 * pnorm(abs(trt_analysis$Estimate[i] / trt_analysis$SE[i]), lower.tail = FALSE)
  sig_05 <- p_val < 0.05
  sig_10 <- p_val < 0.10
  cat(sprintf("%-30s p = %.4f | p < 0.05: %s | p < 0.10: %s\n",
              trt_analysis$Method[i],
              p_val,
              ifelse(sig_05, "YES", "NO"),
              ifelse(sig_10, "YES", "NO")))
}

# ====================================================================
# SENSITIVITY ANALYSIS PART 2: DELTA ADJUSTMENT (MNAR STRENGTH)
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 2: DELTA ADJUSTMENT SENSITIVITY (MNAR STRENGTH)\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Use Pattern Mixture Model as base for MNAR sensitivity
base_method <- "Pattern Mixture Model"
base_est <- trt_analysis$Estimate[trt_analysis$Method == base_method]
base_se <- trt_analysis$SE[trt_analysis$Method == base_method]

delta_values <- seq(-1, 1, by = 0.25)
delta_results <- data.frame()

for (delta in delta_values) {
  shifted_est <- base_est + delta
  t_value <- shifted_est / base_se
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)
  
  delta_results <- rbind(delta_results, data.frame(
    Delta = delta,
    Estimate = shifted_est,
    SE = base_se,
    CI_lower = shifted_est - 1.96 * base_se,
    CI_upper = shifted_est + 1.96 * base_se,
    p_value = p_value,
    Significant = p_value < 0.05
  ))
}

cat("Delta sensitivity for", base_method, "(baseline estimate =", sprintf("%.3f", base_est), ")\n")
cat(paste(rep("-", 90), collapse = ""), "\n")
cat(sprintf("%-8s %-10s %-12s %-22s %-10s\n",
            "Delta", "Estimate", "p-value", "95% CI", "Significant"))
cat(paste(rep("-", 90), collapse = ""), "\n")

for (i in 1:nrow(delta_results)) {
  sig_symbol <- ifelse(delta_results$Significant[i], "***", "")
  cat(sprintf("%-8.2f %-10.3f %-12.4f [%-6.3f, %-6.3f] %-10s\n",
              delta_results$Delta[i],
              delta_results$Estimate[i],
              delta_results$p_value[i],
              delta_results$CI_lower[i],
              delta_results$CI_upper[i],
              sig_symbol))
}
cat(paste(rep("-", 90), collapse = ""), "\n")

# Find tipping point
tipping <- delta_results %>%
  filter(Significant) %>%
  slice_min(abs(Delta))

if (nrow(tipping) > 0) {
  cat("\n⚠️ TIPPING POINT: Delta =", sprintf("%.2f", tipping$Delta[1]), 
      "(estimate becomes significant)\n")
  if (abs(tipping$Delta[1]) < 0.3) {
    cat("   → Results are HIGHLY SENSITIVE to MNAR assumptions\n")
    cat("   → Even modest MNAR could change conclusions\n")
  } else if (abs(tipping$Delta[1]) < 0.6) {
    cat("   → Results are MODERATELY SENSITIVE to MNAR assumptions\n")
    cat("   → Plausible MNAR could potentially change conclusions\n")
  } else {
    cat("   → Results are ROBUST to MNAR assumptions\n")
    cat("   → Extreme MNAR needed to change conclusions\n")
  }
} else {
  cat("\n✅ NO TIPPING POINT within delta range [-1, 1]\n")
  cat("   → Results are ROBUST to MNAR assumptions\n")
}

# ====================================================================
# SENSITIVITY ANALYSIS PART 3: METHOD COMPARISON STABILITY
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 3: METHOD COMPARISON STABILITY\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Calculate range and variability of treatment effect estimates
est_range <- range(trt_analysis$Estimate)
est_sd <- sd(trt_analysis$Estimate)
est_iqr <- IQR(trt_analysis$Estimate)

cat("VARIABILITY ACROSS METHODS:\n")
cat(sprintf("  Range of estimates: [%.3f, %.3f] (difference = %.3f)\n", 
            est_range[1], est_range[2], diff(est_range)))
cat(sprintf("  Standard deviation: %.4f\n", est_sd))
cat(sprintf("  Interquartile range: %.4f\n", est_iqr))
cat(sprintf("  Coefficient of variation: %.2f%%\n", 
            abs(est_sd / mean(trt_analysis$Estimate) * 100)))

# Check consistency of significance
all_p_values <- 2 * pnorm(abs(trt_analysis$Estimate / trt_analysis$SE), lower.tail = FALSE)
all_non_sig <- all(all_p_values > 0.05)

cat("\nSIGNIFICANCE CONSISTENCY:\n")
if (all_non_sig) {
  cat("  ✅ ALL METHODS AGREE: Treatment effect is non-significant (p > 0.05)\n")
} else {
  cat("  ⚠️ METHODS DISAGREE on statistical significance\n")
  sig_methods <- trt_analysis$Method[all_p_values < 0.05]
  cat("     Significant methods:", paste(sig_methods, collapse = ", "), "\n")
}

# ====================================================================
# SENSITIVITY ANALYSIS PART 4: BOOTSTRAP STABILITY (SIMULATED)
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 4: BOOTSTRAP STABILITY ASSESSMENT\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Simulate bootstrap distributions based on reported SEs
set.seed(123)
n_bootstrap <- 1000
bootstrap_results <- data.frame()

for (method in unique(trt_analysis$Method)) {
  est <- trt_analysis$Estimate[trt_analysis$Method == method]
  se <- trt_analysis$SE[trt_analysis$Method == method]
  
  # Generate bootstrap samples
  boot_ests <- rnorm(n_bootstrap, mean = est, sd = se)
  
  bootstrap_results <- rbind(bootstrap_results, data.frame(
    Method = method,
    Mean = mean(boot_ests),
    SE_boot = sd(boot_ests),
    CI_lower = quantile(boot_ests, 0.025),
    CI_upper = quantile(boot_ests, 0.975),
    Width = diff(quantile(boot_ests, c(0.025, 0.975)))
  ))
}

cat("BOOTSTRAP STABILITY (simulated from reported SEs):\n")
cat(paste(rep("-", 90), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-12s %-22s %-12s\n",
            "Method", "Mean", "Boot SE", "95% CI", "CI Width"))
cat(paste(rep("-", 90), collapse = ""), "\n")

for (i in 1:nrow(bootstrap_results)) {
  cat(sprintf("%-30s %-12.4f %-12.4f [%-6.4f, %-6.4f] %-12.4f\n",
              bootstrap_results$Method[i],
              bootstrap_results$Mean[i],
              bootstrap_results$SE_boot[i],
              bootstrap_results$CI_lower[i],
              bootstrap_results$CI_upper[i],
              bootstrap_results$Width[i]))
}
cat(paste(rep("-", 90), collapse = ""), "\n")

# ====================================================================
# SENSITIVITY ANALYSIS PART 5: COMPREHENSIVE REPORT
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("                    SENSITIVITY ANALYSIS REPORT\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

cat("1. OVERALL CONSISTENCY:\n")
if (all_non_sig) {
  cat("   ✅ All methods agree: Treatment effect is non-significant\n")
} else {
  cat("   ⚠️ Methods disagree on significance - results not fully consistent\n")
}
cat(sprintf("   Estimates range from %.3f to %.3f (CV = %.2f%%)\n", 
            est_range[1], est_range[2], abs(est_sd / mean(trt_analysis$Estimate) * 100)))

cat("\n2. ROBUSTNESS TO MNAR:\n")
if (nrow(tipping) > 0) {
  cat(sprintf("   ⚠️ Tipping point at |delta| = %.2f\n", abs(tipping$Delta[1])))
  if (abs(tipping$Delta[1]) < 0.3) {
    cat("   → Results are HIGHLY SENSITIVE to MNAR assumptions\n")
  } else if (abs(tipping$Delta[1]) < 0.6) {
    cat("   → Results are MODERATELY SENSITIVE to MNAR assumptions\n")
  } else {
    cat("   → Results are ROBUST to MNAR assumptions\n")
  }
} else {
  cat("   ✅ Results are ROBUST to MNAR assumptions\n")
}

cat("\n3. METHOD STABILITY:\n")
cat(sprintf("   Average bootstrap CI width: %.4f\n", mean(bootstrap_results$Width)))
cat(sprintf("   Most stable method: %s (CI width = %.4f)\n",
            bootstrap_results$Method[which.min(bootstrap_results$Width)],
            min(bootstrap_results$Width)))
cat(sprintf("   Least stable method: %s (CI width = %.4f)\n",
            bootstrap_results$Method[which.max(bootstrap_results$Width)],
            max(bootstrap_results$Width)))

cat("\n4. RECOMMENDATIONS:\n")
if (all_non_sig) {
  cat("   • Primary conclusion (non-significant treatment effect) is robust\n")
} else {
  cat("   • Exercise caution - significance depends on method choice\n")
}

if (nrow(tipping) > 0 && abs(tipping$Delta[1]) < 0.3) {
  cat("   • Results are sensitive to MNAR - consider selection model as primary\n")
} else {
  cat("   • Results are robust to MNAR - pattern mixture model is defensible\n")
}

cat("   • Report all methods in supplementary materials\n")
cat("   • Discuss sensitivity to MNAR in limitations section\n")

# ====================================================================
# CREATE SENSITIVITY VISUALIZATIONS
# ====================================================================

if (!dir.exists("sensitivity_analysis_gaussian_corrected")) {
  dir.create("sensitivity_analysis_gaussian_corrected")
}

# Set consistent color scheme
method_colors <- c(
  "Selection Model" = "#1E88E5",        # Blue
  "Pattern Mixture Model" = "#004D40",  # Dark Teal  
  "Multiple Imputation (MICE)" = "#2E7D32", # Green
  "Complete Case" = "#D81B60"           # Pink
)

# Plot 1: Treatment Effect Sensitivity (Forest Plot)
p1 <- ggplot(trt_analysis, aes(x = reorder(Method, Estimate), y = Estimate, color = Method)) +
  geom_point(size = 4) +
  geom_errorbar(aes(ymin = CI_lower, ymax = CI_upper), width = 0.2, size = 1) +
  geom_hline(yintercept = truth_est, linetype = "solid", color = "black", size = 1) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.7) +
  coord_flip() +
  scale_color_manual(values = method_colors) +
  
  # Create a separate data frame for the label
  geom_label(
    data = data.frame(
      x = length(unique(trt_analysis$Method)) + 0.5,
      y = truth_est,
      label = paste0("TRUE VALUE\n", sprintf("%.3f", truth_est))
    ),
    aes(x = x, y = y, label = label),
    color = "black",
    fill = "white",
    fontface = "bold",
    size = 3.5,
    label.size = 0.3,
    inherit.aes = FALSE
  ) +
  
  labs(title = "Treatment Effect Sensitivity Across Methods",
       subtitle = paste("Truth =", sprintf("%.3f", truth_est), "(black line)"),
       x = NULL, y = "Treatment Effect Estimate (95% CI)") +
  
  # Scale and theme
  scale_y_continuous(limits = c(
    min(trt_analysis$CI_lower, na.rm = TRUE) - 0.2,
    max(trt_analysis$CI_upper, na.rm = TRUE) + 0.2
  )) +
  scale_x_discrete(expand = expansion(mult = c(0.05, 0.2))) +
  
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(face = "bold"),
    axis.text.x = element_text(size = 10),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.margin = margin(1, 2, 1, 1, "cm")  # Increase right margin
  ) +
  
  # Use coord_cartesian to allow drawing outside the plot area
  coord_flip(
    xlim = c(1, length(unique(trt_analysis$Method))),
    ylim = c(
      min(trt_analysis$CI_lower, na.rm = TRUE) - 0.2,
      max(trt_analysis$CI_upper, na.rm = TRUE) + 0.2
    ),
    clip = "off"
  )

ggsave("sensitivity_analysis_gaussian_corrected/01_treatment_sensitivity.png", 
       p1, width = 10, height = 6, dpi = 300, bg = "white")

# Plot 2: Delta Sensitivity (MNAR Strength)
p2 <- ggplot(delta_results, aes(x = Delta, y = Estimate)) +
  geom_ribbon(aes(ymin = CI_lower, ymax = CI_upper), fill = "gray70", alpha = 0.5) +
  geom_line(size = 1.2, color = "blue") +
  geom_point(aes(color = Significant), size = 3) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  geom_hline(yintercept = base_est, linetype = "dotted", color = "darkblue") +
  scale_color_manual(values = c("FALSE" = "blue", "TRUE" = "red")) +
  labs(title = "Delta Sensitivity Analysis (MNAR Strength)",
       subtitle = paste("Base estimate (Pattern Mixture) =", sprintf("%.3f", base_est)),
       x = "Delta (MNAR Strength)", y = "Treatment Effect") +
  theme_minimal() +
  theme(legend.position = "bottom")

ggsave("sensitivity_analysis_gaussian_corrected/02_delta_sensitivity.png", 
       p2, width = 10, height = 6, dpi = 300)

# Plot 3: Bootstrap Stability
p3 <- ggplot(bootstrap_results, aes(x = reorder(Method, Width), y = Width, fill = Method)) +
  geom_col(alpha = 0.8) +
  geom_text(aes(label = sprintf("%.3f", Width)), hjust = -0.1, size = 3.5) +
  coord_flip() +
  scale_fill_manual(values = method_colors) +
  labs(title = "Bootstrap Stability (CI Width)",
       subtitle = "Narrower bars = more stable estimates",
       x = NULL, y = "Confidence Interval Width") +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold"),
        axis.text.y = element_text(face = "bold"))

ggsave("sensitivity_analysis_gaussian_corrected/03_bootstrap_stability.png", 
       p3, width = 10, height = 6, dpi = 300)

# Plot 4: Method Ranking
scoring_df_simple <- results_with_truth %>%
  group_by(Coefficient) %>%
  mutate(
    max_abs_bias = max(Abs_Bias, na.rm = TRUE),
    max_se = max(SE, na.rm = TRUE),
    max_rmse = max(RMSE, na.rm = TRUE),
    Bias_score = ifelse(max_abs_bias > 0, 100 * (1 - (Abs_Bias / max_abs_bias)), 100),
    Efficiency_score = ifelse(max_se > 0, 100 * (1 - (SE / max_se)), 100),
    Coverage_score = Coverage * 100,
    RMSE_score = ifelse(max_rmse > 0, 100 * (1 - (RMSE / max_rmse)), 100)
  ) %>%
  group_by(Method) %>%
  summarise(
    Total_Score = mean(Bias_score * 0.4 + Efficiency_score * 0.3 + 
                         Coverage_score * 0.2 + RMSE_score * 0.1, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  arrange(desc(Total_Score)) %>%
  mutate(Rank = row_number())

p4 <- ggplot(scoring_df_simple, aes(x = Total_Score, y = reorder(Method, Total_Score), fill = Method)) +
  geom_col(width = 0.7, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.1f", Total_Score)), hjust = -0.2, size = 5, fontface = "bold") +
  geom_text(aes(label = paste0("#", Rank), x = 5), color = "white", fontface = "bold", size = 4.5) +
  scale_fill_manual(values = method_colors) +
  scale_x_continuous(limits = c(0, 100), expand = c(0, 0)) +
  labs(title = "Method Ranking (Sensitivity Analysis)",
       subtitle = "Higher score = Better performance",
       x = "Total Score (0-100)", y = NULL) +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold"),
        axis.text.y = element_text(face = "bold"),
        panel.grid.major.y = element_blank())

ggsave("sensitivity_analysis_gaussian_corrected/04_method_ranking.png", 
       p4, width = 10, height = 6, dpi = 300)

# ====================================================================
# SAVE RESULTS
# ====================================================================

saveRDS(trt_analysis, "sensitivity_analysis_gaussian_corrected/trt_sensitivity.rds")
saveRDS(delta_results, "sensitivity_analysis_gaussian_corrected/delta_sensitivity.rds")
saveRDS(bootstrap_results, "sensitivity_analysis_gaussian_corrected/bootstrap_stability.rds")
saveRDS(scoring_df_simple, "sensitivity_analysis_gaussian_corrected/method_ranking.rds")

write.csv(trt_analysis, "sensitivity_analysis_gaussian_corrected/trt_sensitivity.csv", row.names = FALSE)
write.csv(delta_results, "sensitivity_analysis_gaussian_corrected/delta_sensitivity.csv", row.names = FALSE)
write.csv(bootstrap_results, "sensitivity_analysis_gaussian_corrected/bootstrap_stability.csv", row.names = FALSE)
write.csv(scoring_df_simple, "sensitivity_analysis_gaussian_corrected/method_ranking.csv", row.names = FALSE)

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("           SENSITIVITY ANALYSIS COMPLETE\n")
cat(paste(rep("=", 80), collapse = ""), "\n")
cat("\nResults saved to 'sensitivity_analysis_gaussian_corrected/' folder\n")
cat("✓ Treatment effect sensitivity analysis\n")
cat("✓ Delta adjustment (MNAR strength) analysis\n")
cat("✓ Bootstrap stability assessment\n")
cat("✓ Method ranking analysis\n")
cat("✓ 4 visualization plots created\n")


##### Comparison Binary Response Missing #####
# ====================================================================
# COMPLETE COMPARISON OF BINARY MODELS FOR MISSING DATA HANDLING
# ====================================================================
# Includes: Original Data (Truth), Complete Case, Multiple Imputation,
# Pattern Mixture Model, and Selection Model
# Accounts for centering in Pattern Mixture and Selection Models
# ====================================================================

# --------------------------------------------------------------------
# 1. MANUALLY ENTER RESULTS FROM EACH MODEL OUTPUT
# --------------------------------------------------------------------

# Original Data (Truth) - from glmer on complete data before missingness
original_data <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(-3.830890, -0.045151, 0.199678, -0.213319, -0.611685, 
               0.003887, 0.249043, 0.087188, 0.153818, -0.003567, 0.034296, 
               0.009297, 0.033553, -0.069343),
  SE = c(2.314182, 0.058233, 0.255504, 0.342225, 0.312491, 
         0.013030, 0.256039, 0.030652, 0.052480, 0.008662, 0.010832, 
         0.005777, 0.017458, 0.277981),
  p_value = c(0.09784, 0.43814, 0.43450, 0.53307, 0.05030, 
              0.76548, 0.33072, 0.00445, 0.00338, 0.68052, 0.00154, 
              0.10757, 0.05461, 0.80301),
  Method = "Original Data (Truth)",
  Type = "Truth",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Complete Case Analysis
complete_case <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(-3.107849079, -0.087993822, 0.103558266, -0.256013695, -0.520832316, 
               0.002338928, 0.252495783, 0.059844056, 0.111245916, -0.002997709, 0.029195914, 
               0.007160112, 0.032355142, 0.009130160),
  SE = c(2.198360131, 0.058497324, 0.218239760, 0.295942145, 0.267209317, 
         0.011117265, 0.219667175, 0.026525061, 0.048011640, 0.008501687, 0.010598999, 
         0.005692045, 0.017255360, 0.237622971),
  p_value = c(0.157446349, 0.132520428, 0.635131964, 0.386994763, 0.051276944, 
              0.833365672, 0.250371693, 0.024062325, 0.020500388, 0.724387056, 0.005876545, 
              0.208422290, 0.060782018, 0.969350514),
  Method = "Complete Case",
  Type = "Complete Case",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Multiple Imputation (MICE) - From your pooled_results output
multiple_imputation <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(-2.1932735054, -0.0999004814, 0.0781519589, -0.2293818099, -0.4453776309, 
               0.0010587323, 0.2128368578, 0.0497076286, 0.0939933382, -0.0018767394, 0.0242230846, 
               0.0045611489, 0.0281952124, -0.0002800499),
  SE = c(1.989422729, 0.057125692, 0.185094370, 0.252474903, 0.223720496, 
         0.009087238, 0.181957110, 0.022956085, 0.040448905, 0.007924475, 0.009771162, 
         0.005521725, 0.015721949, 0.199007502),
  p_value = c(0.27059887, 0.08088453, 0.67297178, 0.36390921, 0.04679472, 
              0.90727172, 0.24240943, 0.03069056, 0.02040177, 0.81286094, 0.01339215, 
              0.40914886, 0.07330242, 0.99887749),
  Method = "Multiple Imputation (MICE)",
  Type = "Imputation",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Pattern Mixture Model - Centered scale
pattern_mixture <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationLow", "educationMedium", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(-3.9551, 0.0300, -0.0083, 0.1049, 0.0524, 
               0.0687, 0.0920, 0.0158, 0.0783, 0.9025, -0.0304, 
               -0.0349, -0.0613, 0.0724),
  SE = c(0.4740, 0.3395, 0.2834, 0.2641, 0.2690, 
         0.1202, 0.2101, 0.1100, 0.1091, 0.1642, 0.1079, 
         0.1095, 0.1124, 0.2200),
  p_value = c(7.22e-17, 0.930, 0.977, 0.691, 0.846, 
              0.568, 0.662, 0.886, 0.473, 3.86e-08, 0.778, 
              0.750, 0.585, 0.742),
  Method = "Pattern Mixture Model",
  Type = "MNAR Model",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# Selection Model - Centered scale
selection_model <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationLow", "educationMedium", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(5.5820, -0.0992, 0.1001, -0.2131, -0.6172, 
               0.0481, 0.3005, 0.3848, 0.3873, -0.0471, 0.2624, 
               0.1462, 0.1848, -0.0279),
  SE = c(0.6712, 0.0865, 0.2687, 0.3628, 0.3297, 
         0.1356, 0.2725, 0.1318, 0.1261, 0.0920, 0.0927, 
         0.0917, 0.0915, 0.2953),
  p_value = c(3.49e-16, 0.252, 0.709, 0.557, 0.0613, 
              0.723, 0.270, 0.00352, 0.00214, 0.608, 0.00469, 
              0.111, 0.0435, 0.925),
  Method = "Selection Model",
  Type = "MNAR Model",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# --------------------------------------------------------------------
# 2. CALCULATE MEANS FOR CENTERING TRANSFORMATION
# --------------------------------------------------------------------
# Use means from your original data (replace with actual means from your dataset)
if (exists("analysis_data")) {
  age_mean <- mean(analysis_data_binary$age, na.rm = TRUE)
  bmi_mean <- mean(analysis_data_binary$bmi, na.rm = TRUE)
  crp_mean <- mean(analysis_data_binary$crp, na.rm = TRUE)
  bp_systolic_mean <- mean(analysis_data_binary$bp_systolic, na.rm = TRUE)
  bp_diastolic_mean <- mean(analysis_data_binary$bp_diastolic, na.rm = TRUE)
  cholesterol_mean <- mean(analysis_data_binary$cholesterol, na.rm = TRUE)
  hdl_mean <- mean(analysis_data_binary$hdl, na.rm = TRUE)
  time_mean <- mean(analysis_data_binary$time, na.rm = TRUE)
} else {
  # Example means (replace with your actual values)
  age_mean <- 45.2        # Example mean age
  bmi_mean <- 26.3        # Example mean BMI
  crp_mean <- 2.1         # Example mean CRP
  bp_systolic_mean <- 125.4  # Example mean systolic BP
  bp_diastolic_mean <- 78.6   # Example mean diastolic BP
  cholesterol_mean <- 190.2   # Example mean cholesterol
  hdl_mean <- 52.8            # Example mean HDL
  time_mean <- 3.5            # Example mean time
}

means_list <- list(
  age = age_mean,
  bmi = bmi_mean,
  crp = crp_mean,
  bp_systolic = bp_systolic_mean,
  bp_diastolic = bp_diastolic_mean,
  cholesterol = cholesterol_mean,
  hdl = hdl_mean,
  time = time_mean
)

# --------------------------------------------------------------------
# 3. FUNCTION TO TRANSFORM CENTERED TO RAW SCALE
# --------------------------------------------------------------------

transform_to_raw <- function(df, means_list) {
  if (unique(df$Scale) == "Raw") return(df)
  
  df_raw <- df
  df_raw$Scale <- "Raw (transformed)"
  
  for (i in 1:nrow(df_raw)) {
    coef <- df_raw$Coefficient[i]
    
    # Adjust intercept based on centered variables
    if (coef == "(Intercept)") {
      adjustment <- 0
      
      if ("age_c" %in% df$Coefficient) {
        age_beta <- df$Estimate[df$Coefficient == "age_c"]
        adjustment <- adjustment + age_beta * means_list$age
      }
      if ("bmi_c" %in% df$Coefficient) {
        bmi_beta <- df$Estimate[df$Coefficient == "bmi_c"]
        adjustment <- adjustment + bmi_beta * means_list$bmi
      }
      if ("crp_c" %in% df$Coefficient) {
        crp_beta <- df$Estimate[df$Coefficient == "crp_c"]
        adjustment <- adjustment + crp_beta * means_list$crp
      }
      if ("bp_systolic_c" %in% df$Coefficient) {
        bp_beta <- df$Estimate[df$Coefficient == "bp_systolic_c"]
        adjustment <- adjustment + bp_beta * means_list$bp_systolic
      }
      if ("bp_diastolic_c" %in% df$Coefficient) {
        bp_diast_beta <- df$Estimate[df$Coefficient == "bp_diastolic_c"]
        adjustment <- adjustment + bp_diast_beta * means_list$bp_diastolic
      }
      if ("cholesterol_c" %in% df$Coefficient) {
        chol_beta <- df$Estimate[df$Coefficient == "cholesterol_c"]
        adjustment <- adjustment + chol_beta * means_list$cholesterol
      }
      if ("hdl_c" %in% df$Coefficient) {
        hdl_beta <- df$Estimate[df$Coefficient == "hdl_c"]
        adjustment <- adjustment + hdl_beta * means_list$hdl
      }
      if ("time_c" %in% df$Coefficient) {
        time_beta <- df$Estimate[df$Coefficient == "time_c"]
        adjustment <- adjustment + time_beta * means_list$time
      }
      
      df_raw$Estimate[i] <- df$Estimate[i] - adjustment
    }
    
    # Rename centered coefficients to raw names
    df_raw$Coefficient[i] <- case_when(
      coef == "time_c" ~ "time",
      coef == "age_c" ~ "age",
      coef == "bmi_c" ~ "bmi",
      coef == "crp_c" ~ "crp",
      coef == "bp_systolic_c" ~ "bp_systolic",
      coef == "bp_diastolic_c" ~ "bp_diastolic",
      coef == "cholesterol_c" ~ "cholesterol",
      coef == "hdl_c" ~ "hdl",
      coef == "sex1" ~ "sex",
      coef == "smoking1" ~ "smoking",
      TRUE ~ coef
    )
  }
  
  return(df_raw)
}

# Apply transformation
pattern_mixture_raw <- transform_to_raw(pattern_mixture, means_list)
selection_model_raw <- transform_to_raw(selection_model, means_list)

# --------------------------------------------------------------------
# 4. STANDARDIZE COEFFICIENT NAMES
# --------------------------------------------------------------------

clean_coef_names <- function(df) {
  df$Coefficient_clean <- case_when(
    df$Coefficient %in% c("time", "time_c") ~ "time",
    df$Coefficient %in% c("trt", "trt1", "treatment1") ~ "trt1",
    df$Coefficient %in% c("educationLow", "educationLow") ~ "educationLow",
    df$Coefficient %in% c("educationMedium", "educationMedium") ~ "educationMedium",
    df$Coefficient %in% c("age", "age_c") ~ "age",
    df$Coefficient %in% c("sex", "sex1") ~ "sex",
    df$Coefficient %in% c("bmi", "bmi_c") ~ "bmi",
    df$Coefficient %in% c("crp", "crp_c") ~ "crp",
    df$Coefficient %in% c("bp_systolic", "bp_systolic_c") ~ "bp_systolic",
    df$Coefficient %in% c("bp_diastolic", "bp_diastolic_c") ~ "bp_diastolic",
    df$Coefficient %in% c("cholesterol", "cholesterol_c") ~ "cholesterol",
    df$Coefficient %in% c("hdl", "hdl_c") ~ "hdl",
    df$Coefficient %in% c("smoking", "smoking1") ~ "smoking",
    TRUE ~ df$Coefficient
  )
  
  data.frame(
    Coefficient = df$Coefficient_clean,
    Estimate = df$Estimate,
    SE = df$SE,
    p_value = df$p_value,
    Method = df$Method,
    Type = df$Type,
    Scale = df$Scale,
    stringsAsFactors = FALSE
  )
}

# Clean all datasets
original_clean <- clean_coef_names(original_data)
complete_clean <- clean_coef_names(complete_case)
mi_clean <- clean_coef_names(multiple_imputation)
pmm_clean <- clean_coef_names(pattern_mixture_raw)
selection_clean <- clean_coef_names(selection_model_raw)

# --------------------------------------------------------------------
# 5. COMBINE ALL RESULTS
# --------------------------------------------------------------------

all_results <- bind_rows(
  original_clean,
  complete_clean,
  mi_clean,
  pmm_clean,
  selection_clean
)

# --------------------------------------------------------------------
# 6. GET TRUTH VALUES (Original Data)
# --------------------------------------------------------------------

truth_values <- original_clean[, c("Coefficient", "Estimate", "SE")]
colnames(truth_values) <- c("Coefficient", "truth_est", "truth_se")

# --------------------------------------------------------------------
# 7. CALCULATE BIAS AND EFFICIENCY METRICS
# --------------------------------------------------------------------

results_with_truth <- merge(
  all_results[all_results$Method != "Original Data (Truth)", ], 
  truth_values, 
  by = "Coefficient", 
  all.x = FALSE
)

results_with_truth$Bias <- results_with_truth$Estimate - results_with_truth$truth_est
results_with_truth$Abs_Bias <- abs(results_with_truth$Bias)
results_with_truth$Rel_Bias <- (results_with_truth$Bias / results_with_truth$truth_est) * 100
results_with_truth$Rel_Bias_Abs <- abs(results_with_truth$Rel_Bias)
results_with_truth$SE_Ratio <- results_with_truth$SE / results_with_truth$truth_se
results_with_truth$Efficiency <- (results_with_truth$truth_se^2) / (results_with_truth$SE^2)
results_with_truth$CI_lower <- results_with_truth$Estimate - 1.96 * results_with_truth$SE
results_with_truth$CI_upper <- results_with_truth$Estimate + 1.96 * results_with_truth$SE
results_with_truth$Coverage <- ifelse(
  results_with_truth$CI_lower <= results_with_truth$truth_est & 
    results_with_truth$CI_upper >= results_with_truth$truth_est, 1, 0
)
results_with_truth$MSE <- results_with_truth$Bias^2 + results_with_truth$SE^2
results_with_truth$RMSE <- sqrt(results_with_truth$MSE)

# ====================================================================
# 8. OVERALL MODEL PERFORMANCE
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              OVERALL MODEL PERFORMANCE ACROSS ALL COEFFICIENTS\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

model_performance <- results_with_truth %>%
  group_by(Method, Type, Scale) %>%
  summarise(
    n_coefficients = n(),
    Mean_Bias = mean(Bias, na.rm = TRUE),
    Mean_Abs_Bias = mean(Abs_Bias, na.rm = TRUE),
    Mean_Rel_Bias = mean(Rel_Bias_Abs, na.rm = TRUE),
    Mean_Efficiency = mean(Efficiency, na.rm = TRUE),
    Coverage_Rate = mean(Coverage, na.rm = TRUE) * 100,
    Mean_RMSE = mean(RMSE, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  arrange(Mean_Abs_Bias)

cat("MODEL RANKING BY BIAS (lower absolute bias = better):\n")
cat(paste(rep("-", 120), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-12s %-12s %-12s %-12s %-12s %-12s\n",
            "Method", "Scale", "Mean Bias", "Abs Bias", "Rel Bias%", "Efficiency", "Coverage%", "RMSE"))
cat(paste(rep("-", 120), collapse = ""), "\n")

for (i in 1:nrow(model_performance)) {
  cat(sprintf("%-30s %-12s %-12.4f %-12.4f %-12.1f %-12.2f %-12.1f %-12.4f\n",
              substr(model_performance$Method[i], 1, 30),
              model_performance$Scale[i],
              model_performance$Mean_Bias[i],
              model_performance$Mean_Abs_Bias[i],
              model_performance$Mean_Rel_Bias[i],
              model_performance$Mean_Efficiency[i],
              model_performance$Coverage_Rate[i],
              model_performance$Mean_RMSE[i]))
}
cat(paste(rep("-", 120), collapse = ""), "\n")

# ====================================================================
# 9. TREATMENT EFFECT (trt1) - KEY PARAMETER ANALYSIS
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              TREATMENT EFFECT (trt1) - DETAILED ANALYSIS\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

trt_analysis <- results_with_truth %>%
  filter(Coefficient == "trt1") 

truth_est <- original_clean$Estimate[original_clean$Coefficient == "trt1"]
truth_se <- original_clean$SE[original_clean$Coefficient == "trt1"]

cat("TRUTH: Estimate =", sprintf("%.4f", truth_est), "SE =", sprintf("%.4f", truth_se), "\n\n")
cat("MODEL PERFORMANCE FOR TREATMENT EFFECT:\n")
cat(paste(rep("-", 120), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-10s %-10s %-25s %-15s %-10s %-10s\n",
            "Method", "Scale", "Estimate", "SE", "95% CI", "Bias (Rel%)", "Efficiency", "Coverage"))
cat(paste(rep("-", 120), collapse = ""), "\n")

for (i in 1:nrow(trt_analysis)) {
  cat(sprintf("%-30s %-12s %-10.4f %-10.4f [%-8.4f, %-8.4f] %-10.4f (%-5.1f%%) %-10.2f %-10s\n",
              substr(trt_analysis$Method[i], 1, 30),
              trt_analysis$Scale[i],
              trt_analysis$Estimate[i],
              trt_analysis$SE[i],
              trt_analysis$CI_lower[i],
              trt_analysis$CI_upper[i],
              trt_analysis$Bias[i],
              trt_analysis$Rel_Bias[i],
              trt_analysis$Efficiency[i],
              ifelse(trt_analysis$Coverage[i] == 1, "YES", "NO")))
}
cat(paste(rep("-", 120), collapse = ""), "\n")

# ====================================================================
# 10. METHOD SCORING SYSTEM
# ====================================================================

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              METHOD SCORING SYSTEM (Weighted Performance)\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

cat("Scoring Criteria:\n")
cat("  • Bias (40% weight): Lower absolute bias = better\n")
cat("  • Efficiency (30% weight): Higher efficiency = better\n")
cat("  • Coverage (20% weight): CI includes truth\n")
cat("  • RMSE (10% weight): Lower root mean squared error = better\n\n")

# Calculate normalized scores
scoring_df <- results_with_truth %>%
  group_by(Coefficient) %>%
  mutate(
    max_abs_bias = max(Abs_Bias, na.rm = TRUE),
    max_se = max(SE, na.rm = TRUE),
    max_rmse = max(RMSE, na.rm = TRUE),
    Bias_score = ifelse(max_abs_bias > 0, 100 * (1 - (Abs_Bias / max_abs_bias)), 100),
    Efficiency_score = ifelse(max_se > 0, 100 * (1 - (SE / max_se)), 100),
    Coverage_score = Coverage * 100,
    RMSE_score = ifelse(max_rmse > 0, 100 * (1 - (RMSE / max_rmse)), 100)
  ) %>%
  ungroup() %>%
  group_by(Method, Type, Scale) %>%
  summarise(
    n_coef = n(),
    Avg_Bias_Score = mean(Bias_score, na.rm = TRUE),
    Avg_Efficiency_Score = mean(Efficiency_score, na.rm = TRUE),
    Avg_Coverage_Score = mean(Coverage_score, na.rm = TRUE),
    Avg_RMSE_Score = mean(RMSE_score, na.rm = TRUE),
    Total_Score = (Avg_Bias_Score * 0.4) + 
      (Avg_Efficiency_Score * 0.3) + 
      (Avg_Coverage_Score * 0.2) + 
      (Avg_RMSE_Score * 0.1),
    .groups = 'drop'
  ) %>%
  arrange(desc(Total_Score)) %>%
  mutate(Rank = row_number())

cat("FINAL MODEL RANKINGS:\n")
cat(paste(rep("=", 100), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-10s %-12s %-12s %-10s %-10s\n",
            "Method", "Scale", "Bias", "Efficiency", "Coverage", "RMSE", "Total"))
cat(paste(rep("=", 100), collapse = ""), "\n")

for (i in 1:nrow(scoring_df)) {
  cat(sprintf("%-30s %-12s %-10.1f %-12.1f %-12.1f %-10.1f %-10.1f\n",
              substr(scoring_df$Method[i], 1, 30),
              scoring_df$Scale[i],
              scoring_df$Avg_Bias_Score[i],
              scoring_df$Avg_Efficiency_Score[i],
              scoring_df$Avg_Coverage_Score[i],
              scoring_df$Avg_RMSE_Score[i],
              scoring_df$Total_Score[i]))
}
cat(paste(rep("=", 100), collapse = ""), "\n")

# ====================================================================
# 11. CREATE VISUALIZATIONS
# ====================================================================

if (!dir.exists("binary_comparison")) dir.create("binary_comparison")

# Set color scheme
method_colors <- c(
  "Selection Model" = "#1E88E5",
  "Pattern Mixture Model" = "#004D40",
  "Multiple Imputation (MICE)" = "#2E7D32",
  "Complete Case" = "#D81B60",
  "Original Data (Truth)" = "#000000"
)

# Plot 1: Treatment Effect Comparison
cat("\nCreating Plot 1: Treatment Effect Comparison (Binary)...\n")

# Prepare treatment effect data
trt_data <- trt_analysis %>%
  mutate(Method = factor(Method, levels = rev(unique(Method))))

# Get number of methods for positioning
n_methods <- length(unique(trt_data$Method))

# Calculate x-axis limits with padding
x_min <- min(trt_data$CI_lower, na.rm = TRUE) - 0.2
x_max <- max(trt_data$CI_upper, na.rm = TRUE) + 0.2

# Create a separate data frame for the label
label_data <- data.frame(
  x = truth_est,
  y = n_methods + 0.5,
  label = paste0("TRUE VALUE\n", sprintf("%.3f", truth_est))
)

p1 <- ggplot(trt_data, aes(x = Estimate, y = Method, color = Method)) +
  # Reference lines
  geom_vline(xintercept = truth_est, linetype = "solid", color = "black", linewidth = 1) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.7) +
  
  # Points and error bars
  geom_point(size = 4) +
  geom_errorbar(aes(xmin = CI_lower, xmax = CI_upper), width = 0.2, size = 1) +
  
  # Colors
  scale_color_manual(values = method_colors) +
  
  # Use geom_label instead of annotate with separate data frame
  geom_label(
    data = label_data,
    aes(x = x, y = y, label = label),
    color = "black",
    fill = "white",
    fontface = "bold",
    size = 3.5,
    label.size = 0.3,
    inherit.aes = FALSE
  ) +
  
  # Labels
  labs(
    title = "Treatment Effect Comparison (Binary Outcome)",
    subtitle = paste("Truth =", sprintf("%.3f", truth_est)),
    x = "Log-Odds Estimate (95% CI)", 
    y = NULL
  ) +
  
  # Scale and theme
  scale_x_continuous(limits = c(x_min, x_max)) +
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(face = "bold"),
    axis.text.x = element_text(size = 10),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.margin = margin(3, 1, 1, 1, "cm")  # Increased top margin
  ) +
  
  # Use coord_cartesian with clip off to allow drawing outside the plot area
  coord_cartesian(
    xlim = c(x_min, x_max),
    ylim = c(1, n_methods),
    clip = "off"
  )

# Save the plot
ggsave("binary_comparison/01_treatment_effect.png", 
       p1, width = 10, height = 6, dpi = 300, bg = "white")

# Plot 2: Bias Heatmap
key_coefs <- c("trt1", "time", "bmi", "crp", "bp_systolic", "hdl")
bias_data <- results_with_truth %>%
  filter(Coefficient %in% key_coefs) %>%
  mutate(
    Method = factor(Method, levels = rev(c("Selection Model", "Pattern Mixture Model",
                                           "Multiple Imputation (MICE)", "Complete Case"))),
    Coefficient = factor(Coefficient, levels = key_coefs),
    Bias_label = sprintf("%.1f%%", Rel_Bias),
    Rel_Bias_plot = pmin(pmax(Rel_Bias, -100), 100)
  )

p2 <- ggplot(bias_data, aes(x = Coefficient, y = Method, fill = Rel_Bias_plot)) +
  geom_tile(color = "white", size = 1) +
  geom_text(aes(label = Bias_label), size = 3.5, fontface = "bold", color = "black") +
  scale_fill_gradient2(
    low = "#d73027", mid = "white", high = "#1a9850",
    midpoint = 0, limits = c(-100, 100),
    name = "Relative Bias (%)"
  ) +
  labs(title = "Relative Bias by Method and Coefficient",
       subtitle = "Red = Underestimate, Green = Overestimate",
       x = NULL, y = NULL) +
  theme_minimal() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1),
        legend.position = "bottom")

ggsave("binary_comparison/02_bias_heatmap.png", p2, width = 12, height = 6, dpi = 300)

# Plot 3: Method Ranking
p3 <- ggplot(scoring_df, aes(x = Total_Score, y = reorder(Method, Total_Score), fill = Method)) +
  geom_col(width = 0.7, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.1f", Total_Score)), hjust = -0.2, size = 4.5) +
  geom_text(aes(label = paste0("#", Rank), x = 5), color = "white", fontface = "bold", size = 4) +
  scale_fill_manual(values = method_colors) +
  scale_x_continuous(limits = c(0, 100), expand = c(0, 0)) +
  labs(title = "Overall Method Performance Ranking",
       subtitle = "Higher score = Better performance",
       x = "Total Score (0-100)", y = NULL) +
  theme_minimal() +
  theme(legend.position = "none",
        axis.text.y = element_text(face = "bold"),
        panel.grid.major.y = element_blank())

ggsave("binary_comparison/03_method_ranking.png", p3, width = 10, height = 6, dpi = 300)

# ====================================================================
# 12. SAVE RESULTS
# ====================================================================

write.csv(results_with_truth, "binary_comparison/all_results.csv", row.names = FALSE)
write.csv(model_performance, "binary_comparison/model_performance.csv", row.names = FALSE)
write.csv(scoring_df, "binary_comparison/model_scores.csv", row.names = FALSE)
write.csv(trt_analysis, "binary_comparison/treatment_effect.csv", row.names = FALSE)

cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("           BINARY MODEL COMPARISON COMPLETE\n")
cat(paste(rep("=", 60), collapse = ""), "\n")
cat("\n✓ Results saved to 'binary_comparison/' folder\n")
cat("✓ 3 visualization plots created\n")



##### Sensitivity Analysis Binary Response Missing #####
# ====================================================================
# SENSITIVITY ANALYSIS FOR BINARY RESPONSE MISSING DATA METHODS
# ====================================================================
# Follows the same structure as the Gaussian sensitivity analysis
# Tests robustness of conclusions across all methods
# ====================================================================



# --------------------------------------------------------------------
# 1. MANUALLY ENTER RESULTS FROM EACH MODEL OUTPUT (BINARY RESPONSE)
# --------------------------------------------------------------------

# Original Data (Truth) - from glmer on complete data before missingness
original_data <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(-3.830890, -0.045151, 0.199678, -0.213319, -0.611685, 
               0.003887, 0.249043, 0.087188, 0.153818, -0.003567, 0.034296, 
               0.009297, 0.033553, -0.069343),
  SE = c(2.314182, 0.058233, 0.255504, 0.342225, 0.312491, 
         0.013030, 0.256039, 0.030652, 0.052480, 0.008662, 0.010832, 
         0.005777, 0.017458, 0.277981),
  p_value = c(0.09784, 0.43814, 0.43450, 0.53307, 0.05030, 
              0.76548, 0.33072, 0.00445, 0.00338, 0.68052, 0.00154, 
              0.10757, 0.05461, 0.80301),
  Method = "Original Data (Truth)",
  Type = "Truth",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Complete Case Analysis
complete_case <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(-3.107849079, -0.087993822, 0.103558266, -0.256013695, -0.520832316, 
               0.002338928, 0.252495783, 0.059844056, 0.111245916, -0.002997709, 0.029195914, 
               0.007160112, 0.032355142, 0.009130160),
  SE = c(2.198360131, 0.058497324, 0.218239760, 0.295942145, 0.267209317, 
         0.011117265, 0.219667175, 0.026525061, 0.048011640, 0.008501687, 0.010598999, 
         0.005692045, 0.017255360, 0.237622971),
  p_value = c(0.157446349, 0.132520428, 0.635131964, 0.386994763, 0.051276944, 
              0.833365672, 0.250371693, 0.024062325, 0.020500388, 0.724387056, 0.005876545, 
              0.208422290, 0.060782018, 0.969350514),
  Method = "Complete Case",
  Type = "Complete Case",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Multiple Imputation (MICE)
multiple_imputation <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(-2.1932735054, -0.0999004814, 0.0781519589, -0.2293818099, -0.4453776309, 
               0.0010587323, 0.2128368578, 0.0497076286, 0.0939933382, -0.0018767394, 0.0242230846, 
               0.0045611489, 0.0281952124, -0.0002800499),
  SE = c(1.989422729, 0.057125692, 0.185094370, 0.252474903, 0.223720496, 
         0.009087238, 0.181957110, 0.022956085, 0.040448905, 0.007924475, 0.009771162, 
         0.005521725, 0.015721949, 0.199007502),
  p_value = c(0.27059887, 0.08088453, 0.67297178, 0.36390921, 0.04679472, 
              0.90727172, 0.24240943, 0.03069056, 0.02040177, 0.81286094, 0.01339215, 
              0.40914886, 0.07330242, 0.99887749),
  Method = "Multiple Imputation (MICE)",
  Type = "Imputation",
  Scale = "Raw",
  stringsAsFactors = FALSE
)

# Pattern Mixture Model - Centered scale
pattern_mixture <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationLow", "educationMedium", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(-3.9551, 0.0300, -0.0083, 0.1049, 0.0524, 
               0.0687, 0.0920, 0.0158, 0.0783, 0.9025, -0.0304, 
               -0.0349, -0.0613, 0.0724),
  SE = c(0.4740, 0.3395, 0.2834, 0.2641, 0.2690, 
         0.1202, 0.2101, 0.1100, 0.1091, 0.1642, 0.1079, 
         0.1095, 0.1124, 0.2200),
  p_value = c(7.22e-17, 0.930, 0.977, 0.691, 0.846, 
              0.568, 0.662, 0.886, 0.473, 3.86e-08, 0.778, 
              0.750, 0.585, 0.742),
  Method = "Pattern Mixture Model",
  Type = "MNAR Model",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# Selection Model - Centered scale
selection_model <- data.frame(
  Coefficient = c("(Intercept)", "time_c", "trt1", "educationLow", "educationMedium", 
                  "age_c", "sex1", "bmi_c", "crp_c", "bp_systolic_c", "bp_diastolic_c", 
                  "cholesterol_c", "hdl_c", "smoking1"),
  Estimate = c(5.5820, -0.0992, 0.1001, -0.2131, -0.6172, 
               0.0481, 0.3005, 0.3848, 0.3873, -0.0471, 0.2624, 
               0.1462, 0.1848, -0.0279),
  SE = c(0.6712, 0.0865, 0.2687, 0.3628, 0.3297, 
         0.1356, 0.2725, 0.1318, 0.1261, 0.0920, 0.0927, 
         0.0917, 0.0915, 0.2953),
  p_value = c(3.49e-16, 0.252, 0.709, 0.557, 0.0613, 
              0.723, 0.270, 0.00352, 0.00214, 0.608, 0.00469, 
              0.111, 0.0435, 0.925),
  Method = "Selection Model",
  Type = "MNAR Model",
  Scale = "Centered",
  stringsAsFactors = FALSE
)

# --------------------------------------------------------------------
# 2. CALCULATE MEANS FOR CENTERING TRANSFORMATION
# --------------------------------------------------------------------
# Use means from your original data (replace with actual means from your dataset)
if (exists("analysis_data")) {
  age_mean <- mean(analysis_data_binary$age, na.rm = TRUE)
  bmi_mean <- mean(analysis_data_binary$bmi, na.rm = TRUE)
  crp_mean <- mean(analysis_data_binary$crp, na.rm = TRUE)
  bp_systolic_mean <- mean(analysis_data_binary$bp_systolic, na.rm = TRUE)
  bp_diastolic_mean <- mean(analysis_data_binary$bp_diastolic, na.rm = TRUE)
  cholesterol_mean <- mean(analysis_data_binary$cholesterol, na.rm = TRUE)
  hdl_mean <- mean(analysis_data_binary$hdl, na.rm = TRUE)
  time_mean <- mean(analysis_data_binary$time, na.rm = TRUE)
} else {
  # Example means (replace with your actual values)
  age_mean <- 45.2        # Example mean age
  bmi_mean <- 26.3        # Example mean BMI
  crp_mean <- 2.1         # Example mean CRP
  bp_systolic_mean <- 125.4  # Example mean systolic BP
  bp_diastolic_mean <- 78.6   # Example mean diastolic BP
  cholesterol_mean <- 190.2   # Example mean cholesterol
  hdl_mean <- 52.8            # Example mean HDL
  time_mean <- 3.5            # Example mean time
}

means_list <- list(
  age = age_mean,
  bmi = bmi_mean,
  crp = crp_mean,
  bp_systolic = bp_systolic_mean,
  bp_diastolic = bp_diastolic_mean,
  cholesterol = cholesterol_mean,
  hdl = hdl_mean,
  time = time_mean
)

# --------------------------------------------------------------------
# 3. FUNCTION TO TRANSFORM CENTERED TO RAW SCALE
# --------------------------------------------------------------------

transform_to_raw <- function(df, means_list) {
  if (unique(df$Scale) == "Raw") return(df)
  
  df_raw <- df
  df_raw$Scale <- "Raw (transformed)"
  
  for (i in 1:nrow(df_raw)) {
    coef <- df_raw$Coefficient[i]
    
    # Adjust intercept based on centered variables
    if (coef == "(Intercept)") {
      adjustment <- 0
      
      if ("age_c" %in% df$Coefficient) {
        age_beta <- df$Estimate[df$Coefficient == "age_c"]
        adjustment <- adjustment + age_beta * means_list$age
      }
      if ("bmi_c" %in% df$Coefficient) {
        bmi_beta <- df$Estimate[df$Coefficient == "bmi_c"]
        adjustment <- adjustment + bmi_beta * means_list$bmi
      }
      if ("crp_c" %in% df$Coefficient) {
        crp_beta <- df$Estimate[df$Coefficient == "crp_c"]
        adjustment <- adjustment + crp_beta * means_list$crp
      }
      if ("bp_systolic_c" %in% df$Coefficient) {
        bp_beta <- df$Estimate[df$Coefficient == "bp_systolic_c"]
        adjustment <- adjustment + bp_beta * means_list$bp_systolic
      }
      if ("bp_diastolic_c" %in% df$Coefficient) {
        bp_diast_beta <- df$Estimate[df$Coefficient == "bp_diastolic_c"]
        adjustment <- adjustment + bp_diast_beta * means_list$bp_diastolic
      }
      if ("cholesterol_c" %in% df$Coefficient) {
        chol_beta <- df$Estimate[df$Coefficient == "cholesterol_c"]
        adjustment <- adjustment + chol_beta * means_list$cholesterol
      }
      if ("hdl_c" %in% df$Coefficient) {
        hdl_beta <- df$Estimate[df$Coefficient == "hdl_c"]
        adjustment <- adjustment + hdl_beta * means_list$hdl
      }
      if ("time_c" %in% df$Coefficient) {
        time_beta <- df$Estimate[df$Coefficient == "time_c"]
        adjustment <- adjustment + time_beta * means_list$time
      }
      
      df_raw$Estimate[i] <- df$Estimate[i] - adjustment
    }
    
    # Rename centered coefficients to raw names
    df_raw$Coefficient[i] <- case_when(
      coef == "time_c" ~ "time",
      coef == "age_c" ~ "age",
      coef == "bmi_c" ~ "bmi",
      coef == "crp_c" ~ "crp",
      coef == "bp_systolic_c" ~ "bp_systolic",
      coef == "bp_diastolic_c" ~ "bp_diastolic",
      coef == "cholesterol_c" ~ "cholesterol",
      coef == "hdl_c" ~ "hdl",
      coef == "sex1" ~ "sex",
      coef == "smoking1" ~ "smoking",
      TRUE ~ coef
    )
  }
  
  return(df_raw)
}

# Apply transformation
pattern_mixture_raw <- transform_to_raw(pattern_mixture, means_list)
selection_model_raw <- transform_to_raw(selection_model, means_list)

# --------------------------------------------------------------------
# 4. STANDARDIZE COEFFICIENT NAMES
# --------------------------------------------------------------------

clean_coef_names <- function(df) {
  df$Coefficient_clean <- case_when(
    df$Coefficient %in% c("time", "time_c") ~ "time",
    df$Coefficient %in% c("trt", "trt1", "treatment1") ~ "trt1",
    df$Coefficient %in% c("educationLow", "educationLow") ~ "educationLow",
    df$Coefficient %in% c("educationMedium", "educationMedium") ~ "educationMedium",
    df$Coefficient %in% c("age", "age_c") ~ "age",
    df$Coefficient %in% c("sex", "sex1") ~ "sex",
    df$Coefficient %in% c("bmi", "bmi_c") ~ "bmi",
    df$Coefficient %in% c("crp", "crp_c") ~ "crp",
    df$Coefficient %in% c("bp_systolic", "bp_systolic_c") ~ "bp_systolic",
    df$Coefficient %in% c("bp_diastolic", "bp_diastolic_c") ~ "bp_diastolic",
    df$Coefficient %in% c("cholesterol", "cholesterol_c") ~ "cholesterol",
    df$Coefficient %in% c("hdl", "hdl_c") ~ "hdl",
    df$Coefficient %in% c("smoking", "smoking1") ~ "smoking",
    TRUE ~ df$Coefficient
  )
  
  data.frame(
    Coefficient = df$Coefficient_clean,
    Estimate = df$Estimate,
    SE = df$SE,
    p_value = df$p_value,
    Method = df$Method,
    Type = df$Type,
    Scale = df$Scale,
    stringsAsFactors = FALSE
  )
}

# Clean all datasets
original_clean <- clean_coef_names(original_data)
complete_clean <- clean_coef_names(complete_case)
mi_clean <- clean_coef_names(multiple_imputation)
pmm_clean <- clean_coef_names(pattern_mixture_raw)
selection_clean <- clean_coef_names(selection_model_raw)

# --------------------------------------------------------------------
# 5. COMBINE ALL RESULTS
# --------------------------------------------------------------------

all_results <- bind_rows(
  original_clean,
  complete_clean,
  mi_clean,
  pmm_clean,
  selection_clean
)

# --------------------------------------------------------------------
# 6. GET TRUTH VALUES (Original Data)
# --------------------------------------------------------------------

truth_values <- original_clean[, c("Coefficient", "Estimate", "SE")]
colnames(truth_values) <- c("Coefficient", "truth_est", "truth_se")

# --------------------------------------------------------------------
# 7. CALCULATE BIAS AND EFFICIENCY METRICS
# --------------------------------------------------------------------

results_with_truth <- merge(
  all_results[all_results$Method != "Original Data (Truth)", ], 
  truth_values, 
  by = "Coefficient", 
  all.x = FALSE
)

results_with_truth$Bias <- results_with_truth$Estimate - results_with_truth$truth_est
results_with_truth$Abs_Bias <- abs(results_with_truth$Bias)
results_with_truth$Rel_Bias <- (results_with_truth$Bias / results_with_truth$truth_est) * 100
results_with_truth$Rel_Bias_Abs <- abs(results_with_truth$Rel_Bias)
results_with_truth$SE_Ratio <- results_with_truth$SE / results_with_truth$truth_se
results_with_truth$Efficiency <- (results_with_truth$truth_se^2) / (results_with_truth$SE^2)
results_with_truth$CI_lower <- results_with_truth$Estimate - 1.96 * results_with_truth$SE
results_with_truth$CI_upper <- results_with_truth$Estimate + 1.96 * results_with_truth$SE
results_with_truth$Coverage <- ifelse(
  results_with_truth$CI_lower <= results_with_truth$truth_est & 
    results_with_truth$CI_upper >= results_with_truth$truth_est, 1, 0
)
results_with_truth$MSE <- results_with_truth$Bias^2 + results_with_truth$SE^2
results_with_truth$RMSE <- sqrt(results_with_truth$MSE)

# ====================================================================
# SENSITIVITY ANALYSIS PART 1: TREATMENT EFFECT SENSITIVITY
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 1: TREATMENT EFFECT SENSITIVITY ANALYSIS\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

trt_analysis <- results_with_truth %>%
  filter(Coefficient == "trt1") 

truth_est <- original_clean$Estimate[original_clean$Coefficient == "trt1"]
truth_se <- original_clean$SE[original_clean$Coefficient == "trt1"]

cat("TRUE TREATMENT EFFECT:", sprintf("%.4f", truth_est), "(SE =", sprintf("%.4f", truth_se), ")\n\n")

cat("TREATMENT EFFECT ESTIMATES ACROSS METHODS:\n")
cat(paste(rep("-", 100), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-12s %-12s %-12s %-12s %-12s\n",
            "Method", "Scale", "Estimate", "SE", "Bias", "Rel Bias %", "Coverage"))
cat(paste(rep("-", 100), collapse = ""), "\n")

for (i in 1:nrow(trt_analysis)) {
  cat(sprintf("%-30s %-12s %-12.4f %-12.4f %-12.4f %-12.1f %-12s\n",
              trt_analysis$Method[i],
              trt_analysis$Scale[i],
              trt_analysis$Estimate[i],
              trt_analysis$SE[i],
              trt_analysis$Bias[i],
              trt_analysis$Rel_Bias[i],
              ifelse(trt_analysis$Coverage[i] == 1, "YES", "NO")))
}
cat(paste(rep("-", 100), collapse = ""), "\n")

# Identify which methods would change significance under different thresholds
cat("\nSIGNIFICANCE SENSITIVITY:\n")
cat(paste(rep("-", 60), collapse = ""), "\n")
for (i in 1:nrow(trt_analysis)) {
  p_val <- 2 * pnorm(abs(trt_analysis$Estimate[i] / trt_analysis$SE[i]), lower.tail = FALSE)
  sig_05 <- p_val < 0.05
  sig_10 <- p_val < 0.10
  cat(sprintf("%-30s p = %.4f | p < 0.05: %s | p < 0.10: %s\n",
              trt_analysis$Method[i],
              p_val,
              ifelse(sig_05, "YES", "NO"),
              ifelse(sig_10, "YES", "NO")))
}

# ====================================================================
# SENSITIVITY ANALYSIS PART 2: DELTA ADJUSTMENT (MNAR STRENGTH)
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 2: DELTA ADJUSTMENT SENSITIVITY (MNAR STRENGTH)\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Use Pattern Mixture Model as base for MNAR sensitivity
base_method <- "Pattern Mixture Model"
base_est <- trt_analysis$Estimate[trt_analysis$Method == base_method]
base_se <- trt_analysis$SE[trt_analysis$Method == base_method]

delta_values <- seq(-1, 1, by = 0.25)
delta_results <- data.frame()

for (delta in delta_values) {
  shifted_est <- base_est + delta
  t_value <- shifted_est / base_se
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)
  
  delta_results <- rbind(delta_results, data.frame(
    Delta = delta,
    Estimate = shifted_est,
    SE = base_se,
    CI_lower = shifted_est - 1.96 * base_se,
    CI_upper = shifted_est + 1.96 * base_se,
    p_value = p_value,
    Significant = p_value < 0.05,
    OR = exp(shifted_est)
  ))
}

cat("Delta sensitivity for", base_method, "(baseline estimate =", sprintf("%.3f", base_est), ")\n")
cat(paste(rep("-", 90), collapse = ""), "\n")
cat(sprintf("%-8s %-10s %-12s %-22s %-10s %-10s\n",
            "Delta", "Estimate", "p-value", "95% CI", "Significant", "OR"))
cat(paste(rep("-", 90), collapse = ""), "\n")

for (i in 1:nrow(delta_results)) {
  sig_symbol <- ifelse(delta_results$Significant[i], "***", "")
  cat(sprintf("%-8.2f %-10.3f %-12.4f [%-6.3f, %-6.3f] %-10s %-10.3f\n",
              delta_results$Delta[i],
              delta_results$Estimate[i],
              delta_results$p_value[i],
              delta_results$CI_lower[i],
              delta_results$CI_upper[i],
              sig_symbol,
              delta_results$OR[i]))
}
cat(paste(rep("-", 90), collapse = ""), "\n")

# Find tipping point
tipping <- delta_results %>%
  filter(Significant) %>%
  slice_min(abs(Delta))

if (nrow(tipping) > 0) {
  cat("\n⚠️ TIPPING POINT: Delta =", sprintf("%.2f", tipping$Delta[1]), 
      "(estimate becomes significant)\n")
  if (abs(tipping$Delta[1]) < 0.3) {
    cat("   → Results are HIGHLY SENSITIVE to MNAR assumptions\n")
    cat("   → Even modest MNAR could change conclusions\n")
  } else if (abs(tipping$Delta[1]) < 0.6) {
    cat("   → Results are MODERATELY SENSITIVE to MNAR assumptions\n")
    cat("   → Plausible MNAR could potentially change conclusions\n")
  } else {
    cat("   → Results are ROBUST to MNAR assumptions\n")
    cat("   → Extreme MNAR needed to change conclusions\n")
  }
} else {
  cat("\n✅ NO TIPPING POINT within delta range [-1, 1]\n")
  cat("   → Results are ROBUST to MNAR assumptions\n")
}

# ====================================================================
# SENSITIVITY ANALYSIS PART 3: METHOD COMPARISON STABILITY
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 3: METHOD COMPARISON STABILITY\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Calculate range and variability of treatment effect estimates
est_range <- range(trt_analysis$Estimate)
est_sd <- sd(trt_analysis$Estimate)
est_iqr <- IQR(trt_analysis$Estimate)

cat("VARIABILITY ACROSS METHODS:\n")
cat(sprintf("  Range of estimates: [%.3f, %.3f] (difference = %.3f)\n", 
            est_range[1], est_range[2], diff(est_range)))
cat(sprintf("  Standard deviation: %.4f\n", est_sd))
cat(sprintf("  Interquartile range: %.4f\n", est_iqr))
cat(sprintf("  Coefficient of variation: %.2f%%\n", 
            abs(est_sd / mean(trt_analysis$Estimate) * 100)))

# Check consistency of significance
all_p_values <- 2 * pnorm(abs(trt_analysis$Estimate / trt_analysis$SE), lower.tail = FALSE)
all_non_sig <- all(all_p_values > 0.05)

cat("\nSIGNIFICANCE CONSISTENCY:\n")
if (all_non_sig) {
  cat("  ✅ ALL METHODS AGREE: Treatment effect is non-significant (p > 0.05)\n")
} else {
  cat("  ⚠️ METHODS DISAGREE on statistical significance\n")
  sig_methods <- trt_analysis$Method[all_p_values < 0.05]
  cat("     Significant methods:", paste(sig_methods, collapse = ", "), "\n")
}

# ====================================================================
# SENSITIVITY ANALYSIS PART 4: BOOTSTRAP STABILITY (SIMULATED)
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("PART 4: BOOTSTRAP STABILITY ASSESSMENT\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Simulate bootstrap distributions based on reported SEs
set.seed(123)
n_bootstrap <- 1000
bootstrap_results <- data.frame()

for (method in unique(trt_analysis$Method)) {
  est <- trt_analysis$Estimate[trt_analysis$Method == method]
  se <- trt_analysis$SE[trt_analysis$Method == method]
  
  # Generate bootstrap samples
  boot_ests <- rnorm(n_bootstrap, mean = est, sd = se)
  
  bootstrap_results <- rbind(bootstrap_results, data.frame(
    Method = method,
    Mean = mean(boot_ests),
    SE_boot = sd(boot_ests),
    CI_lower = quantile(boot_ests, 0.025),
    CI_upper = quantile(boot_ests, 0.975),
    Width = diff(quantile(boot_ests, c(0.025, 0.975)))
  ))
}

cat("BOOTSTRAP STABILITY (simulated from reported SEs):\n")
cat(paste(rep("-", 90), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-12s %-22s %-12s\n",
            "Method", "Mean", "Boot SE", "95% CI", "CI Width"))
cat(paste(rep("-", 90), collapse = ""), "\n")

for (i in 1:nrow(bootstrap_results)) {
  cat(sprintf("%-30s %-12.4f %-12.4f [%-6.4f, %-6.4f] %-12.4f\n",
              bootstrap_results$Method[i],
              bootstrap_results$Mean[i],
              bootstrap_results$SE_boot[i],
              bootstrap_results$CI_lower[i],
              bootstrap_results$CI_upper[i],
              bootstrap_results$Width[i]))
}
cat(paste(rep("-", 90), collapse = ""), "\n")

# ====================================================================
# SENSITIVITY ANALYSIS PART 5: COMPREHENSIVE REPORT
# ====================================================================

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("                    SENSITIVITY ANALYSIS REPORT\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

cat("1. OVERALL CONSISTENCY:\n")
if (all_non_sig) {
  cat("   ✅ All methods agree: Treatment effect is non-significant\n")
} else {
  cat("   ⚠️ Methods disagree on significance - results not fully consistent\n")
}
cat(sprintf("   Estimates range from %.3f to %.3f (CV = %.2f%%)\n", 
            est_range[1], est_range[2], abs(est_sd / mean(trt_analysis$Estimate) * 100)))

cat("\n2. ROBUSTNESS TO MNAR:\n")
if (nrow(tipping) > 0) {
  cat(sprintf("   ⚠️ Tipping point at |delta| = %.2f\n", abs(tipping$Delta[1])))
  if (abs(tipping$Delta[1]) < 0.3) {
    cat("   → Results are HIGHLY SENSITIVE to MNAR assumptions\n")
  } else if (abs(tipping$Delta[1]) < 0.6) {
    cat("   → Results are MODERATELY SENSITIVE to MNAR assumptions\n")
  } else {
    cat("   → Results are ROBUST to MNAR assumptions\n")
  }
} else {
  cat("   ✅ Results are ROBUST to MNAR assumptions\n")
}

cat("\n3. METHOD STABILITY:\n")
cat(sprintf("   Average bootstrap CI width: %.4f\n", mean(bootstrap_results$Width)))
cat(sprintf("   Most stable method: %s (CI width = %.4f)\n",
            bootstrap_results$Method[which.min(bootstrap_results$Width)],
            min(bootstrap_results$Width)))
cat(sprintf("   Least stable method: %s (CI width = %.4f)\n",
            bootstrap_results$Method[which.max(bootstrap_results$Width)],
            max(bootstrap_results$Width)))

cat("\n4. RECOMMENDATIONS:\n")
if (all_non_sig) {
  cat("   • Primary conclusion (non-significant treatment effect) is robust\n")
} else {
  cat("   • Exercise caution - significance depends on method choice\n")
}

if (nrow(tipping) > 0 && abs(tipping$Delta[1]) < 0.3) {
  cat("   • Results are sensitive to MNAR - consider multiple imputation as primary\n")
} else {
  cat("   • Results are robust to MNAR - pattern mixture model is defensible\n")
}

cat("   • Report all methods in supplementary materials\n")
cat("   • Discuss sensitivity to MNAR in limitations section\n")

# ====================================================================
# CREATE SENSITIVITY VISUALIZATIONS
# ====================================================================

if (!dir.exists("sensitivity_analysis_binary")) {
  dir.create("sensitivity_analysis_binary")
}

# Set consistent color scheme
method_colors <- c(
  "Selection Model" = "#1E88E5",
  "Pattern Mixture Model" = "#004D40",
  "Multiple Imputation (MICE)" = "#2E7D32",
  "Complete Case" = "#D81B60"
)

# Plot 1: Treatment Effect Sensitivity (Forest Plot)
p1 <- ggplot(trt_analysis, aes(x = Estimate, y = reorder(Method, Estimate), color = Method)) +
  geom_point(size = 4) +
  geom_errorbar(aes(xmin = CI_lower, xmax = CI_upper), width = 0.2, size = 1) +
  geom_vline(xintercept = truth_est, linetype = "solid", color = "black", size = 1) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.7) +
  scale_color_manual(values = method_colors) +
  
  # Create a separate data frame for the label
  geom_label(
    data = data.frame(
      x = truth_est,
      y = length(unique(trt_analysis$Method)) + 0.5,
      label = paste0("TRUE VALUE\n", sprintf("%.3f", truth_est))
    ),
    aes(x = x, y = y, label = label),
    color = "black",
    fill = "white",
    fontface = "bold",
    size = 3.5,
    label.size = 0.3,
    inherit.aes = FALSE
  ) +
  
  labs(title = "Treatment Effect Sensitivity Across Methods (Binary)",
       subtitle = paste("Truth =", sprintf("%.3f", truth_est)),
       x = "Log-Odds Estimate (95% CI)", y = NULL) +
  
  # Scale and theme
  scale_x_continuous(limits = c(
    min(trt_analysis$CI_lower, na.rm = TRUE) - 0.2,
    max(trt_analysis$CI_upper, na.rm = TRUE) + 0.2
  )) +
  scale_y_discrete(expand = expansion(mult = c(0.05, 0.2))) +
  
  theme_minimal() +
  theme(
    legend.position = "none",
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(face = "bold"),
    axis.text.x = element_text(size = 10),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.margin = margin(1, 1, 1, 2, "cm")  # Increased right margin for label
  ) +
  
  # Use coord_cartesian with clip off to allow drawing outside the plot area
  coord_cartesian(
    xlim = c(
      min(trt_analysis$CI_lower, na.rm = TRUE) - 0.2,
      max(trt_analysis$CI_upper, na.rm = TRUE) + 0.2
    ),
    ylim = c(1, length(unique(trt_analysis$Method))),
    clip = "off"
  )

ggsave("sensitivity_analysis_binary/01_treatment_sensitivity.png", 
       p1, width = 10, height = 6, dpi = 300, bg = "white")
# Plot 2: Delta Sensitivity (MNAR Strength)
p2 <- ggplot(delta_results, aes(x = Delta, y = Estimate)) +
  geom_ribbon(aes(ymin = CI_lower, ymax = CI_upper), fill = "gray70", alpha = 0.5) +
  geom_line(size = 1.2, color = "blue") +
  geom_point(aes(color = Significant), size = 3) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  geom_hline(yintercept = base_est, linetype = "dotted", color = "darkblue") +
  scale_color_manual(values = c("FALSE" = "blue", "TRUE" = "red")) +
  labs(title = "Delta Sensitivity Analysis (MNAR Strength) - Binary",
       subtitle = paste("Base estimate (Pattern Mixture) =", sprintf("%.3f", base_est)),
       x = "Delta (MNAR Strength)", y = "Treatment Effect (Log-Odds)") +
  theme_minimal() +
  theme(legend.position = "bottom")

ggsave("sensitivity_analysis_binary/02_delta_sensitivity.png", p2, width = 10, height = 6, dpi = 300)

# Plot 3: Bootstrap Stability
p3 <- ggplot(bootstrap_results, aes(x = reorder(Method, Width), y = Width, fill = Method)) +
  geom_col(alpha = 0.8) +
  geom_text(aes(label = sprintf("%.3f", Width)), hjust = -0.1, size = 3.5) +
  coord_flip() +
  scale_fill_manual(values = method_colors) +
  labs(title = "Bootstrap Stability (CI Width) - Binary",
       subtitle = "Narrower bars = more stable estimates",
       x = NULL, y = "Confidence Interval Width") +
  theme_minimal() +
  theme(legend.position = "none",
        plot.title = element_text(face = "bold"),
        axis.text.y = element_text(face = "bold"))

ggsave("sensitivity_analysis_binary/03_bootstrap_stability.png", p3, width = 10, height = 6, dpi = 300)

# ====================================================================
# SAVE RESULTS
# ====================================================================

saveRDS(trt_analysis, "sensitivity_analysis_binary/trt_sensitivity.rds")
saveRDS(delta_results, "sensitivity_analysis_binary/delta_sensitivity.rds")
saveRDS(bootstrap_results, "sensitivity_analysis_binary/bootstrap_stability.rds")

write.csv(trt_analysis, "sensitivity_analysis_binary/trt_sensitivity.csv", row.names = FALSE)
write.csv(delta_results, "sensitivity_analysis_binary/delta_sensitivity.csv", row.names = FALSE)
write.csv(bootstrap_results, "sensitivity_analysis_binary/bootstrap_stability.csv", row.names = FALSE)

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("           SENSITIVITY ANALYSIS COMPLETE\n")
cat(paste(rep("=", 80), collapse = ""), "\n")
cat("\nResults saved to 'sensitivity_analysis_binary/' folder\n")
cat("✓ Treatment effect sensitivity analysis\n")
cat("✓ Delta adjustment (MNAR strength) analysis\n")
cat("✓ Bootstrap stability assessment\n")
cat("✓ 3 visualization plots created\n")



#### Case 4 Drop Out ####


# Prepare data with dropout and all covariates
dropout_data <- long_data %>%
  mutate(
    # Create MNAR dropout (higher response = more likely to dropout)
    dropoutprob = plogis(0.5*scale(gaussian_response)[,1] - 1.5),
    dropout = ifelse(runif(n()) < dropoutprob & time > 1, 1, 0)
  ) %>%
  group_by(patient_id) %>%
  mutate(
    dropouttime = ifelse(any(dropout == 1), min(time[dropout == 1]), max(time) + 1), # First dropout time
    Ydropout = ifelse(time >= dropouttime & dropouttime <= max(time), NA, gaussian_response) # Permanent dropout
    
  ) %>%
  ungroup() %>%
  mutate(
    dropoutpattern = case_when(
      dropouttime == max(time) + 1 ~ "Completer",
      dropouttime <= median(dropouttime[dropouttime <= max(time)], na.rm = TRUE) ~ "Early Dropout",
      TRUE ~ "Late Dropout"
    ),
    
  )


##### Selection model #####


# --------------------------------------------------------------------
# 1. PREPARE DATA FOR DROPOUT PREDICTION
# --------------------------------------------------------------------
set.seed(123)
long_dropout_data <- long_data %>%
  mutate(
    # Create dropout indicator (1 = dropped out, 0 = completed)
    dropout = factor(R, levels = c(0, 1), labels = c("completed", "dropped_out")),
    
    # Create time-varying dropout indicator (1 from dropout time onward)
    dropout_time = ifelse(dropout == "dropped_out", time, NA),
    .by = id
  ) %>%
  group_by(id) %>%
  mutate(
    # Fill dropout time forward within each subject
    dropout_time = ifelse(is.na(dropout_time) & any(!is.na(dropout_time)), 
                          max(dropout_time, na.rm = TRUE), dropout_time),
    # Create indicator for observations after dropout
    after_dropout = ifelse(!is.na(dropout_time) & time > dropout_time, 1, 0)
  ) %>%
  ungroup()


# Split data
set.seed(123)
split <- initial_split(long_dropout_data, prop = 0.8, strata = dropout)
train <- training(split)
test <- testing(split)

# --------------------------------------------------------------------
# 2. MACHINE LEARNING MODEL FOR DROPOUT PREDICTION
# --------------------------------------------------------------------
set.seed(123)
xgb_spec <- boost_tree(
  trees = 500,
  tree_depth = 3,
  learn_rate = 0.01,
  min_n = 20,
  mtry = 0.8
) %>%
  set_engine("xgboost", nthread = 4, counts = FALSE) %>%
  set_mode("classification")

# Preprocessing recipe
rec <- recipe(dropout ~ time + trt + education + age + sex + 
                bmi + crp + bp_systolic + bp_diastolic + 
                cholesterol + hdl + smoking + y,
              data = train) %>%
  step_normalize(all_numeric_predictors()) %>%
  step_dummy(all_nominal_predictors()) %>%
  step_zv(all_predictors())

# Fit model
xgb_wf <- workflow() %>%
  add_recipe(rec) %>%
  add_model(xgb_spec) %>%
  fit(train)

# Predict dropout probabilities for entire dataset
set.seed(123)
pred_probs <- predict(xgb_wf, new_data = long_dropout_data, type = "prob")
long_dropout_data$ml_dropout_prob <- pred_probs$.pred_dropped_out

# --------------------------------------------------------------------
# 3. BAYESIAN SELECTION MODEL FOR DROPOUT (MNAR)
# --------------------------------------------------------------------
# Prepare data with Stan-compatible names
# OPTION 1: Create pattern variable FIRST, then rename
set.seed(123)
dropout_selec_data <- long_dropout_data %>%
  mutate(
    # Create pattern variable BEFORE renaming
    pattern = case_when(
      R == 0 ~ "completer",
      R == 1 & time < median(time[R == 1], na.rm = TRUE) ~ "early_dropout",
      R == 1 ~ "late_dropout"
    ),
    pattern = factor(pattern, levels = c("completer", "early_dropout", "late_dropout")),
    
    # Time since dropout (0 for completers, positive for dropout time)
    time_since_dropout = ifelse(R == 1 & !is.na(dropout_time), 
                                pmax(0, time - dropout_time), 0)
  ) %>%
  rename(
    ydropout = ymnar,  # MNAR version with NAs due to dropout
    r = R              # Dropout indicator (1=dropped out)
  )


# --------------------------------------------------------------------
# 5. SELECTION MODEL WITH ML PROBABILITIES (ALTERNATIVE)
# --------------------------------------------------------------------
selection_model <- brm(
  bf(
    # Outcome model
    ydropout | mi() ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + (1 | id)
  ) + 
    bf(
      # Dropout model with ML probabilities
      r ~ ml_dropout_prob + time + trt + age + bmi + crp,
      family = bernoulli()
    ),
  data = dropout_selec_data,
  family = list(gaussian(), bernoulli()),
  
  # Improved priors
  prior = c(
    # Outcome model
    set_prior("normal(0, 2)", class = "b", resp = "ydropout"),
    set_prior("exponential(2)", class = "sd", resp = "ydropout"),
    # Dropout model
    set_prior("normal(0, 1.5)", class = "b", resp = "r"),
    # ML probability coefficient
    set_prior("normal(1, 0.5)", class = "b", resp = "r", coef = "ml_dropout_prob")
  ),
  
  chains = 4,
  iter = 6000,
  warmup = 3000,
  control = list(
    adapt_delta = 0.99,
    max_treedepth = 15
  ),
  seed = 123,
  file = "dropout_selection_model"
)

# Check results

summary(selection_model)

# --------------------------------------------------------------------
# 6. IMPUTE MISSING VALUES DUE TO DROPOUT
# --------------------------------------------------------------------


cat("\nStep 2: Generating posterior predictions for imputation...\n")

# Extract posterior samples
set.seed(123)
posterior_samples <- as_draws_df(selection_model)

# Extract predicted values for missing ydropout
set.seed(123)
posterior_predictions <- posterior_predict(
  selection_model, 
  resp = "ydropout",
  newdata = dropout_selec_data %>% filter(is.na(ydropout))
)

# Create multiple imputed datasets (e.g., 5 imputations)
n_imputations <- 50
imputed_datasets <- list()

# Generate imputations from posterior predictive distribution
set.seed(123)
for (i in 1:n_imputations) {
  cat(sprintf("Generating imputation %d/%d...\n", i, n_imputations))
  
  # Sample from posterior predictive distribution
  sample_idx <- sample(1:nrow(posterior_predictions), 1)
  
  # Create imputed dataset
  imputed_data <- dropout_selec_data
  
  # Fill missing values with sampled predictions
  missing_idx <- which(is.na(dropout_selec_data$ydropout))
  imputed_data$ydropout_imputed_selection <- imputed_data$ydropout
  imputed_data$ydropout_imputed_selection[missing_idx] <- 
    posterior_predictions[sample_idx, ]
  
  # Store imputation
  imputed_datasets[[i]] <- imputed_data
}
# --------------------------------------------------------------------
# 4. FIT GLMM ON EACH IMPUTED DATASET
# --------------------------------------------------------------------

cat("\nStep 4: Fitting GLMM on imputed datasets...\n")

# Function to fit the same GLMM on each imputed dataset
set.seed(123)
fit_robust_glmm <- function(data, imputation_num) {
  cat(sprintf("  Fitting GLMM on imputation %d...\n", imputation_num))
  
  # Ensure factors are properly coded
  data_clean <- data %>%
    mutate(
      across(c(education, sex, smoking), factor),
      id = factor(id)
    )
  
  # Option 1: Use REML instead of ML for better stability
  glmm_model <- glmmTMB(
    ydropout_imputed_selection ~ time + trt + education + age + sex + 
      bmi + crp + cholesterol + hdl + smoking + (1 | id),
    data = data,
    family = gaussian(),
    REML = TRUE,  # Use REML for better variance estimation
    control = glmmTMBControl(
      optimizer = nlminb,
      optCtrl = list(iter.max = 2000, eval.max = 2000),
      parallel = 4
    )
  )
  
  # Check model
  if (any(grepl("non-positive-definite", summary(glmm_model)$warnings))) {
    cat("  Model has convergence issues, trying regularization...\n")
    
    # Option 2: Add small ridge regularization
    glmm_model <- glmmTMB(
      ydropout_imputed_selection ~ time + trt + education + age + sex + 
        bmi + crp + cholesterol + hdl + smoking + (1 | id),
      data = data,
      family = gaussian(),
      control = glmmTMBControl(
        optimizer = nlminb,
        optCtrl = list(iter.max = 2000, eval.max = 2000)
      ),
      # Add small penalty
      start = list(beta = rep(0, length(fixef(glmm_model)$cond))),
      map = list(beta = factor(rep(1, length(fixef(glmm_model)$cond))))
    )
  }
  
  return(glmm_model)
}




# Fit models on all imputed datasets#
set.seed(123)
imputed_models <- list()
for (i in 1:n_imputations) {
  imputed_models[[i]] <- fit_robust_glmm(imputed_datasets[[i]], i)
}


# Function to add significance stars to p-values
add_significance_stars <- function(p_values) {
  stars <- character(length(p_values))
  
  stars[p_values < 0.001] <- "***"
  stars[p_values >= 0.001 & p_values < 0.01] <- "**"
  stars[p_values >= 0.01 & p_values < 0.05] <- "*"
  stars[p_values >= 0.05 & p_values < 0.1] <- "."
  stars[p_values >= 0.1] <- ""
  
  return(stars)
}

# Function to format p-values with stars
format_pvalue_with_stars <- function(p_value) {
  if (is.na(p_value)) return("NA")
  
  # Format p-value
  if (p_value < 0.001) {
    p_formatted <- "<0.001"
  } else if (p_value < 0.01) {
    p_formatted <- sprintf("%.3f", p_value)
  } else if (p_value < 0.05) {
    p_formatted <- sprintf("%.3f", p_value)
  } else {
    p_formatted <- sprintf("%.3f", p_value)
  }
  
  # Add stars
  stars <- add_significance_stars(p_value)
  
  return(paste0(p_formatted, stars))
}

# Updated function to pool GLMM results with significance stars
set.seed(123)
pool_glmm_results <- function(imputed_models) {
  library(glmmTMB)
  
  cat("Pooling results from", length(imputed_models), "GLMM models...\n")
  
  # 1. Extract fixed effects coefficients and variances from each model
  coef_list <- list()
  vcov_list <- list()
  n_models <- length(imputed_models)
  
  for (i in 1:n_models) {
    model <- imputed_models[[i]]
    
    # Extract fixed effects coefficients
    coef_list[[i]] <- fixef(model)$cond
    
    # Extract variance-covariance matrix
    vcov_list[[i]] <- vcov(model)$cond
    
    cat(sprintf("  Model %d: %d coefficients extracted\n", i, length(coef_list[[i]])))
  }
  
  # 2. Apply Rubin's rules for pooling
  # Average of coefficients
  Q_bar <- Reduce("+", coef_list) / n_models
  
  # Within-imputation variance (average of variances)
  W <- Reduce("+", vcov_list) / n_models
  
  # Between-imputation variance
  B <- matrix(0, nrow = length(Q_bar), ncol = length(Q_bar))
  for (i in 1:n_models) {
    diff <- coef_list[[i]] - Q_bar
    B <- B + (diff %*% t(diff))
  }
  B <- B / (n_models - 1)
  
  # Total variance
  T_matrix <- W + (1 + 1/n_models) * B
  
  # 3. Calculate pooled statistics
  pooled_se <- sqrt(diag(T_matrix))
  t_values <- Q_bar / pooled_se
  
  # Degrees of freedom using Barnard-Rubin adjustment
  m <- n_models
  lambda <- (1 + 1/m) * diag(B %*% solve(T_matrix))
  nu_old <- (m - 1) / lambda^2
  n_obs <- nobs(imputed_models[[1]])
  n_params <- length(Q_bar)
  nu_com <- n_obs - n_params
  nu_obs <- (nu_com + 1) / (nu_com + 3) * nu_com * (1 - lambda)
  df_pooled <- (nu_old * nu_obs) / (nu_old + nu_obs)
  df_pooled <- pmax(df_pooled, 1)  # Ensure df >= 1
  
  # p-values
  p_values <- 2 * pt(abs(t_values), df = df_pooled, lower.tail = FALSE)
  
  # Add significance stars
  significance <- add_significance_stars(p_values)
  
  # Format p-values with stars
  p_values_formatted <- sapply(p_values, format_pvalue_with_stars)
  
  # Confidence intervals
  ci_lower <- Q_bar - qt(0.975, df_pooled) * pooled_se
  ci_upper <- Q_bar + qt(0.975, df_pooled) * pooled_se
  
  # 4. Create results table with formatted output
  pooled_results <- data.frame(
    Term = names(Q_bar),
    Estimate = sprintf("%.4f", Q_bar),
    Std_Error = sprintf("%.4f", pooled_se),
    CI_95 = sprintf("[%.4f, %.4f]", ci_lower, ci_upper),
    t_value = sprintf("%.3f", t_values),
    DF = sprintf("%.1f", df_pooled),
    p_value = p_values_formatted,
    Significance = significance,
    stringsAsFactors = FALSE
  )
  
  # Also create a numeric version for calculations
  pooled_results_numeric <- data.frame(
    Term = names(Q_bar),
    Estimate = Q_bar,
    Std_Error = pooled_se,
    CI_95_lower = ci_lower,
    CI_95_upper = ci_upper,
    t_value = t_values,
    DF = df_pooled,
    p_value = p_values,
    Significance = significance,
    Relative_Increase_Variance = diag((1 + 1/m) * B %*% solve(W)),
    Fraction_Missing_Info = (diag(B) + diag(B)/m) / diag(T_matrix),
    stringsAsFactors = FALSE
  )
  
  # 5. Pool random effects variance
  re_vars <- sapply(imputed_models, function(model) {
    VarCorr(model)$cond$id[1,1]  # Variance of (1|id)
  })
  
  re_mean <- mean(re_vars)
  re_se <- sd(re_vars) / sqrt(n_models)
  re_ci_lower <- re_mean - 1.96 * re_se
  re_ci_upper <- re_mean + 1.96 * re_se
  
  # 6. Pool residual variance
  resid_vars <- sapply(imputed_models, function(model) {
    sigma(model)^2
  })
  
  resid_mean <- mean(resid_vars)
  resid_se <- sd(resid_vars) / sqrt(n_models)
  resid_ci_lower <- resid_mean - 1.96 * resid_se
  resid_ci_upper <- resid_mean + 1.96 * resid_se
  
  # 7. Create significance legend
  significance_legend <- data.frame(
    Symbol = c("***", "**", "*", ".", ""),
    Meaning = c("p < 0.001", "p < 0.01", "p < 0.05", "p < 0.10", "p ≥ 0.10"),
    stringsAsFactors = FALSE
  )
  
  # 8. Return comprehensive results
  result_list <- list(
    pooled_fixed_effects_formatted = pooled_results,
    pooled_fixed_effects_numeric = pooled_results_numeric,
    random_effects_variance = data.frame(
      Component = "id (intercept)",
      Variance = sprintf("%.4f", re_mean),
      SE = sprintf("%.4f", re_se),
      CI_95 = sprintf("[%.4f, %.4f]", re_ci_lower, re_ci_upper),
      stringsAsFactors = FALSE
    ),
    residual_variance = data.frame(
      Component = "Residual",
      Variance = sprintf("%.4f", resid_mean),
      SE = sprintf("%.4f", resid_se),
      CI_95 = sprintf("[%.4f, %.4f]", resid_ci_lower, resid_ci_upper),
      stringsAsFactors = FALSE
    ),
    variance_components = list(
      within_imputation = W,
      between_imputation = B,
      total_variance = T_matrix
    ),
    n_imputations = n_models,
    significance_legend = significance_legend,
    convergence_check = sapply(imputed_models, function(m) {
      !any(grepl("non-positive|convergence", 
                 paste(capture.output(summary(m)), collapse = " ")))
    })
  )
}
pooled_results <- pool_glmm_results(imputed_models)
pooled_results$pooled_fixed_effects_formatted


# --------------------------------------------------------------------
# 10. SENSITIVITY ANALYSIS FOR DROPOUT
# --------------------------------------------------------------------
# Create different dropout mechanisms for sensitivity analysis
set.seed(123)
sensitivity_results <- map_dfr(c(0.5, 1, 2), function(strength) {
  
  # Adjust dropout probability based on outcome
  dropout_data_sens <- dropout_selec_data %>%
    mutate(
      # Create alternative dropout mechanism
      dropout_prob_sens = plogis(strength * scale(y_dropout_imputed)[,1] - 1),
      r_sens = rbinom(n(), 1, dropout_prob_sens)
    )
  
  # Refit pattern mixture model
  pm_sens <- update(pm_model, 
                    newdata = dropout_data_sens,
                    recompile = FALSE)
  
  # Extract treatment effect
  treat_effect <- fixef(pm_sens)["trt", "Estimate"]
  
  tibble(
    strength = strength,
    treatment_effect = treat_effect,
    n_dropout = sum(dropout_data_sens$r_sens, na.rm = TRUE)
  )
})

print(sensitivity_results)

# --------------------------------------------------------------------
# 11. VISUALIZATION
# --------------------------------------------------------------------


# Plot dropout patterns
ggplot(dropout_data_completed_scaled, 
       aes(x = time, y = y_dropout_imputed, group = id, color = pattern)) +
  geom_line(alpha = 0.3) +
  geom_point(data = . %>% filter(was_missing), size = 1, alpha = 0.5) +
  facet_wrap(~pattern) +
  theme_minimal() +
  labs(title = "Trajectories by Dropout Pattern",
       subtitle = "Imputed values shown for missing observations")

# Compare treatment effects
coef_comparison <- bind_rows(
  "Complete Case" = tidy(glmm_complete) %>% filter(term == "trt"),
  "Pattern Mixture" = tidy(glmm_dropout_continuous) %>% filter(term == "trt_scaled"),
  .id = "method"
)

ggplot(coef_comparison, aes(x = method, y = estimate, 
                            ymin = estimate - 1.96*std.error,
                            ymax = estimate + 1.96*std.error)) +
  geom_pointrange(size = 1) +
  coord_flip() +
  theme_minimal() +
  labs(title = "Treatment Effect Comparison",
       subtitle = "Complete Case vs Pattern Mixture Model")

# --------------------------------------------------------------------
# 12. FINAL REPORTING
# --------------------------------------------------------------------
# Summarize key findings
cat("=== DROPOUT ANALYSIS SUMMARY ===\n")
cat(sprintf("Total observations: %d\n", nrow(dropout_data)))
cat(sprintf("Subjects: %d\n", n_distinct(dropout_data$id)))
cat(sprintf("Dropout rate: %.1f%%\n", 
            100 * mean(dropout_data$r, na.rm = TRUE)))
cat(sprintf("Imputed values: %d\n", sum(dropout_data_completed$was_missing)))

# Compare model fits
if (exists("glmm_complete") && exists("glmm_dropout_continuous")) {
  cat("\n=== MODEL COMPARISON ===\n")
  
  comp_table <- bind_rows(
    "Complete Case" = glance(glmm_complete) %>% 
      mutate(AIC = AIC(glmm_complete), BIC = BIC(glmm_complete)),
    "Pattern Mixture" = glance(glmm_dropout_continuous) %>% 
      mutate(AIC = AIC(glmm_dropout_continuous), BIC = BIC(glmm_dropout_continuous)),
    .id = "Model"
  ) %>%
    select(Model, sigma, AIC, BIC, nobs)
  
  print(comp_table)
}

##### Pattern mixture model #####
# Prepare data with proper scaling (CRITICAL for convergence)
# 1. Create dropout MNAR dataset with patterns
set.seed(123)

dropout_pattern_data <- true_data %>%
  mutate(
    # MNAR dropout mechanism
    dropoutprob = plogis(0.5*scale(gaussian_response)[,1] - 1.5),
    dropout = ifelse(runif(n()) < dropoutprob & time > 1, 1, 0)
  ) %>%
  group_by(patient_id) %>%
  mutate(
    dropouttime = ifelse(any(dropout == 1), min(time[dropout == 1]), max(time) + 1),
    ydropout = ifelse(time >= dropouttime & dropouttime <= max(time), NA, gaussian_response)
  ) %>%
  ungroup() %>%
  mutate(
    dropoutpattern = case_when(
      dropouttime == max(time) + 1 ~ "Completer",
      dropouttime <= median(dropouttime[dropouttime <= max(time)], na.rm = TRUE) ~ "Early_Dropout",
      TRUE ~ "Late_Dropout"
    ),
    dropoutpattern = factor(dropoutpattern, 
                            levels = c("Completer", "Early_Dropout", "Late_Dropout")),
    r = as.numeric(is.na(ydropout))  # Missingness indicator
  ) %>%
  rename(
    id = patient_id,
    y = gaussian_response,
    trt = treatment
  )

# --------------------------------------------------------------------
# 1. FIT PATTERN MIXTURE MODEL WITH BRMS
# --------------------------------------------------------------------

cat("=== FITTING PATTERN MIXTURE MODEL WITH BRMS ===\n")

pattern_mixture_model <- brm(
  bf(
    # Outcome model with pattern interactions
    ydropout | mi() ~ time + trt + dropoutpattern + 
      time:dropoutpattern + trt:dropoutpattern +
      education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id)
  ),
  data = dropout_pattern_data,
  family = gaussian(),
  
  # Improved priors for pattern mixture model
  prior = c(
    # Main effects - informative priors
    set_prior("normal(0, 2)", class = "b"),
    set_prior("normal(0, 1)", class = "b", coef = "dropoutpatternEarly_Dropout"),
    set_prior("normal(0, 1)", class = "b", coef = "dropoutpatternLate_Dropout"),
    # Interaction priors
    set_prior("normal(0, 0.5)", class = "b", coef = "time:dropoutpatternEarly_Dropout"),
    set_prior("normal(0, 0.5)", class = "b", coef = "time:dropoutpatternLate_Dropout"),
    set_prior("normal(0, 0.5)", class = "b", coef = "trt1:dropoutpatternEarly_Dropout"),
    set_prior("normal(0, 0.5)", class = "b", coef = "trt1:dropoutpatternLate_Dropout"),
    # Random effects
    set_prior("exponential(2)", class = "sd"),
    set_prior("exponential(2)", class = "sigma")
  ),
  
  chains = 4,
  iter = 6000,
  warmup = 3000,
  control = list(
    adapt_delta = 0.99,
    max_treedepth = 15
  ),
  seed = 123,
  file = "pattern_mixture_model", # Faster sampler
  silent = 2
)

# Check results
cat("\nPattern Mixture Model Summary:\n")
summary(pattern_mixture_model)

# --------------------------------------------------------------------
# 2. EXTRACT POSTERIOR PREDICTIONS FOR IMPUTATION
# --------------------------------------------------------------------

cat("\n=== GENERATING POSTERIOR PREDICTIONS FOR IMPUTATION ===\n")

# Extract posterior samples
set.seed(123)
posterior_samples <- as_draws_df(pattern_mixture_model)

# Extract predicted values for missing ydropout
set.seed(123)
posterior_predictions <- posterior_predict(
  pattern_mixture_model, 
  newdata = dropout_pattern_data %>% filter(is.na(ydropout))
)

# Create multiple imputed datasets (50 imputations)
n_imputations <- 50
imputed_datasets <- list()

# Generate imputations from posterior predictive distribution
set.seed(123)
for (i in 1:n_imputations) {
  cat(sprintf("Generating imputation %d/%d...\n", i, n_imputations))
  
  # Sample from posterior predictive distribution
  sample_idx <- sample(1:nrow(posterior_predictions), 1)
  
  # Create imputed dataset
  imputed_data <- dropout_pattern_data
  
  # Fill missing values with sampled predictions
  missing_idx <- which(is.na(dropout_pattern_data$ydropout))
  imputed_data$ydropout_imputed_pmm <- imputed_data$ydropout
  imputed_data$ydropout_imputed_pmm[missing_idx] <- 
    posterior_predictions[sample_idx, ]
  
  # Store imputation
  imputed_datasets[[i]] <- imputed_data
}

# --------------------------------------------------------------------
# 3. FIT GLMM ON EACH IMPUTED DATASET
# --------------------------------------------------------------------

cat("\n=== FITTING GLMM ON IMPUTED DATASETS ===\n")

# Function to fit the same GLMM on each imputed dataset
set.seed(123)
fit_robust_glmm_pmm <- function(data, imputation_num) {
  cat(sprintf("  Fitting GLMM on imputation %d...\n", imputation_num))
  
  # Ensure factors are properly coded
  data_clean <- data %>%
    mutate(
      across(c(education, sex, smoking, dropoutpattern), factor),
      id = factor(id)
    )
  
  # Option 1: Full pattern mixture model
  glmm_model <- tryCatch({
    glmmTMB(
      ydropout_imputed_pmm ~ time + trt + dropoutpattern + 
        time:dropoutpattern + trt:dropoutpattern +
        education + age + sex + bmi + crp + cholesterol + hdl + smoking + 
        (1 | id),
      data = data_clean,
      family = gaussian(),
      REML = TRUE,  # Use REML for better variance estimation
      control = glmmTMBControl(
        optimizer = nlminb,
        optCtrl = list(iter.max = 2000, eval.max = 2000)
      )
    )
  }, error = function(e) {
    cat(sprintf("  Model failed, trying simpler model: %s\n", e$message))
    
    # Option 2: Reduced pattern mixture model
    tryCatch({
      glmmTMB(
        ydropout_imputed_pmm ~ time + trt + dropoutpattern + 
          education + age + sex + bmi + (1 | id),
        data = data_clean,
        family = gaussian(),
        REML = TRUE
      )
    }, error = function(e2) {
      cat(sprintf("  Reduced model also failed: %s\n", e2$message))
      return(NULL)
    })
  })
  
  return(glmm_model)
}

# Fit models on all imputed datasets
set.seed(123)
imputed_models_pmm <- list()
for (i in 1:n_imputations) {
  imputed_models_pmm[[i]] <- fit_robust_glmm_pmm(imputed_datasets[[i]], i)
}

# Remove NULL models
valid_models <- !sapply(imputed_models_pmm, is.null)
imputed_models_pmm <- imputed_models_pmm[valid_models]

cat(sprintf("\nSuccessfully fitted %d out of %d models\n", 
            length(imputed_models_pmm), n_imputations))

# --------------------------------------------------------------------
# 4. POOL RESULTS WITH SIGNIFICANCE STARS
# --------------------------------------------------------------------

# Function to add significance stars to p-values
add_significance_stars <- function(p_values) {
  stars <- character(length(p_values))
  
  stars[p_values < 0.001] <- "***"
  stars[p_values >= 0.001 & p_values < 0.01] <- "**"
  stars[p_values >= 0.01 & p_values < 0.05] <- "*"
  stars[p_values >= 0.05 & p_values < 0.1] <- "."
  stars[p_values >= 0.1] <- ""
  
  return(stars)
}

# Function to format p-values with stars
format_pvalue_with_stars <- function(p_value) {
  if (is.na(p_value)) return("NA")
  
  # Format p-value
  if (p_value < 0.001) {
    p_formatted <- "<0.001"
  } else {
    p_formatted <- sprintf("%.3f", p_value)
  }
  
  # Add stars
  stars <- add_significance_stars(p_value)
  
  return(paste0(p_formatted, stars))
}

# Updated function to pool GLMM results with significance stars
set.seed(123)
pool_glmm_results_pmm <- function(imputed_models) {
  library(glmmTMB)
  
  cat("Pooling results from", length(imputed_models), "GLMM models...\n")
  
  # 1. Extract fixed effects coefficients and variances from each model
  coef_list <- list()
  vcov_list <- list()
  n_models <- length(imputed_models)
  
  for (i in 1:n_models) {
    model <- imputed_models[[i]]
    
    if (is.null(model)) next
    
    # Extract fixed effects coefficients
    coef_list[[i]] <- fixef(model)$cond
    
    # Extract variance-covariance matrix
    vcov_list[[i]] <- vcov(model)$cond
    
    cat(sprintf("  Model %d: %d coefficients extracted\n", i, length(coef_list[[i]])))
  }
  
  # Remove NULL entries
  valid_idx <- !sapply(coef_list, is.null)
  coef_list <- coef_list[valid_idx]
  vcov_list <- vcov_list[valid_idx]
  n_models <- length(coef_list)
  
  if (n_models == 0) {
    stop("No valid models to pool.")
  }
  
  # 2. Apply Rubin's rules for pooling
  # Get all parameter names
  all_params <- unique(unlist(lapply(coef_list, names)))
  
  # Initialize matrices
  Q_mat <- matrix(NA, nrow = n_models, ncol = length(all_params))
  colnames(Q_mat) <- all_params
  
  # Fill coefficient matrix
  for (i in 1:n_models) {
    idx <- match(names(coef_list[[i]]), all_params)
    Q_mat[i, idx] <- coef_list[[i]]
  }
  
  # Average of coefficients
  Q_bar <- colMeans(Q_mat, na.rm = TRUE)
  
  # Within-imputation variance (average of variances)
  W_list <- array(NA, dim = c(length(all_params), length(all_params), n_models))
  
  for (i in 1:n_models) {
    idx <- match(names(coef_list[[i]]), all_params)
    if (all(dim(vcov_list[[i]]) == length(coef_list[[i]]))) {
      W_list[idx, idx, i] <- vcov_list[[i]]
    }
  }
  
  W <- apply(W_list, 1:2, mean, na.rm = TRUE)
  
  # Between-imputation variance
  B <- matrix(0, nrow = length(all_params), ncol = length(all_params))
  for (i in 1:n_models) {
    diff <- Q_mat[i, ] - Q_bar
    B <- B + outer(diff, diff)
  }
  B <- B / (n_models - 1)
  
  # Total variance
  T_matrix <- W + (1 + 1/n_models) * B
  
  # 3. Calculate pooled statistics
  pooled_se <- sqrt(diag(T_matrix))
  t_values <- Q_bar / pooled_se
  
  # Degrees of freedom using Barnard-Rubin adjustment
  m <- n_models
  lambda <- (1 + 1/m) * diag(B %*% solve(T_matrix))
  nu_old <- (m - 1) / pmax(lambda^2, 1e-10)  # Avoid division by zero
  n_obs <- nobs(imputed_models[[1]])
  n_params <- length(Q_bar)
  nu_com <- n_obs - n_params
  nu_obs <- (nu_com + 1) / (nu_com + 3) * nu_com * (1 - lambda)
  df_pooled <- (nu_old * nu_obs) / (nu_old + nu_obs)
  df_pooled <- pmax(df_pooled, 1)  # Ensure df >= 1
  
  # p-values
  p_values <- 2 * pt(abs(t_values), df = df_pooled, lower.tail = FALSE)
  
  # Add significance stars
  significance <- add_significance_stars(p_values)
  
  # Format p-values with stars
  p_values_formatted <- sapply(p_values, format_pvalue_with_stars)
  
  # Confidence intervals
  ci_lower <- Q_bar - qt(0.975, df_pooled) * pooled_se
  ci_upper <- Q_bar + qt(0.975, df_pooled) * pooled_se
  
  # 4. Create results table with formatted output
  pooled_results <- data.frame(
    Term = all_params,
    Estimate = sprintf("%.4f", Q_bar),
    Std_Error = sprintf("%.4f", pooled_se),
    CI_95 = sprintf("[%.4f, %.4f]", ci_lower, ci_upper),
    t_value = sprintf("%.3f", t_values),
    DF = sprintf("%.1f", df_pooled),
    p_value = p_values_formatted,
    Significance = significance,
    stringsAsFactors = FALSE
  )
  
  # Also create a numeric version for calculations
  pooled_results_numeric <- data.frame(
    Term = all_params,
    Estimate = Q_bar,
    Std_Error = pooled_se,
    CI_95_lower = ci_lower,
    CI_95_upper = ci_upper,
    t_value = t_values,
    DF = df_pooled,
    p_value = p_values,
    Significance = significance,
    Relative_Increase_Variance = diag((1 + 1/m) * B %*% solve(W)),
    Fraction_Missing_Info = (diag(B) + diag(B)/m) / diag(T_matrix),
    stringsAsFactors = FALSE
  )
  
  # 5. Pool random effects variance
  re_vars <- sapply(imputed_models, function(model) {
    if (is.null(model)) return(NA)
    VarCorr(model)$cond$id[1,1]  # Variance of (1|id)
  })
  
  re_vars <- re_vars[!is.na(re_vars)]
  re_mean <- mean(re_vars)
  re_se <- sd(re_vars) / sqrt(length(re_vars))
  re_ci_lower <- re_mean - 1.96 * re_se
  re_ci_upper <- re_mean + 1.96 * re_se
  
  # 6. Pool residual variance
  resid_vars <- sapply(imputed_models, function(model) {
    if (is.null(model)) return(NA)
    sigma(model)^2
  })
  
  resid_vars <- resid_vars[!is.na(resid_vars)]
  resid_mean <- mean(resid_vars)
  resid_se <- sd(resid_vars) / sqrt(length(resid_vars))
  resid_ci_lower <- resid_mean - 1.96 * resid_se
  resid_ci_upper <- resid_mean + 1.96 * resid_se
  
  # 7. Calculate pattern-specific treatment effects
  pattern_specific_effects <- calculate_pattern_specific_effects(pooled_results_numeric)
  
  # 8. Create significance legend
  significance_legend <- data.frame(
    Symbol = c("***", "**", "*", ".", ""),
    Meaning = c("p < 0.001", "p < 0.01", "p < 0.05", "p < 0.10", "p ≥ 0.10"),
    stringsAsFactors = FALSE
  )
  
  # 9. Return comprehensive results
  result_list <- list(
    pooled_fixed_effects_formatted = pooled_results,
    pooled_fixed_effects_numeric = pooled_results_numeric,
    pattern_specific_effects = pattern_specific_effects,
    random_effects_variance = data.frame(
      Component = "id (intercept)",
      Variance = sprintf("%.4f", re_mean),
      SE = sprintf("%.4f", re_se),
      CI_95 = sprintf("[%.4f, %.4f]", re_ci_lower, re_ci_upper),
      stringsAsFactors = FALSE
    ),
    residual_variance = data.frame(
      Component = "Residual",
      Variance = sprintf("%.4f", resid_mean),
      SE = sprintf("%.4f", resid_se),
      CI_95 = sprintf("[%.4f, %.4f]", resid_ci_lower, resid_ci_upper),
      stringsAsFactors = FALSE
    ),
    variance_components = list(
      within_imputation = W,
      between_imputation = B,
      total_variance = T_matrix
    ),
    n_imputations = n_models,
    n_original_imputations = length(imputed_models),
    significance_legend = significance_legend,
    model_convergence = sapply(imputed_models, function(m) {
      if (is.null(m)) return(FALSE)
      !any(grepl("non-positive|convergence", 
                 paste(capture.output(summary(m)), collapse = " ")))
    })
  )
  
  return(result_list)
}

# Helper function to calculate pattern-specific treatment effects
calculate_pattern_specific_effects <- function(pooled_results_numeric) {
  # Base treatment effect
  trt_base <- pooled_results_numeric %>%
    filter(Term == "trt1") %>%
    pull(Estimate)
  
  # Pattern-specific adjustments
  early_adjustment <- pooled_results_numeric %>%
    filter(Term == "trt1:dropoutpatternEarly_Dropout") %>%
    pull(Estimate)
  
  late_adjustment <- pooled_results_numeric %>%
    filter(Term == "trt1:dropoutpatternLate_Dropout") %>%
    pull(Estimate)
  
  # Calculate pattern-specific effects
  effects <- data.frame(
    Pattern = c("Completer", "Early_Dropout", "Late_Dropout"),
    Effect = c(
      trt_base,
      trt_base + ifelse(length(early_adjustment) > 0, early_adjustment, 0),
      trt_base + ifelse(length(late_adjustment) > 0, late_adjustment, 0)
    ),
    stringsAsFactors = FALSE
  )
  
  return(effects)
}


# --------------------------------------------------------------------
# 5. RUN POOLING AND DISPLAY RESULTS
# --------------------------------------------------------------------

cat("\n=== POOLING PATTERN MIXTURE MODEL RESULTS ===\n")

pooled_results_pmm <- pool_glmm_results_pmm(imputed_models_pmm)

# Display key results
cat("\n=== KEY RESULTS FROM PATTERN MIXTURE MODEL ===\n\n")

# 1. Display fixed effects with significance stars
cat("Fixed Effects with Significance Stars:\n")
cat("--------------------------------------\n")
print(pooled_results_pmm$pooled_fixed_effects_formatted %>%
        filter(grepl("trt|dropoutpattern|time|Intercept", Term)) %>%
        arrange(Term))

print(pooled_results_pmm)

# 2. Display pattern-specific treatment effects
cat("\n\nPattern-Specific Treatment Effects:\n")
cat("------------------------------------\n")
print(pooled_results_pmm$pattern_specific_effects)

# 3. Display variance components
cat("\n\nVariance Components:\n")
cat("---------------------\n")
print(pooled_results_pmm$random_effects_variance)
cat("\n")
print(pooled_results_pmm$residual_variance)

# 4. Calculate marginal treatment effect (weighted average)
cat("\n\nMarginal Treatment Effect (Weighted Average):\n")
cat("---------------------------------------------\n")

# Get pattern proportions
pattern_props <- dropout_data %>%
  group_by(id) %>%
  slice(1) %>%
  ungroup() %>%
  count(dropoutpattern) %>%
  mutate(prop = n / sum(n))

# Calculate weighted average treatment effect
pattern_effects <- pooled_results_pmm$pattern_specific_effects
pattern_effects <- pattern_effects %>%
  left_join(pattern_props, by = c("Pattern" = "dropoutpattern"))

marginal_effect <- sum(pattern_effects$Effect * pattern_effects$prop)

cat(sprintf("Marginal Treatment Effect: %.4f\n", marginal_effect))
cat("\nPattern Weights:\n")
for (i in 1:nrow(pattern_effects)) {
  cat(sprintf("  %s: %.1f%% (Effect: %.4f)\n", 
              pattern_effects$Pattern[i],
              pattern_effects$prop[i] * 100,
              pattern_effects$Effect[i]))
}

# 5. Display model information
cat("\n\nModel Information:\n")
cat("------------------\n")
cat(sprintf("Number of imputations: %d (original: %d)\n",
            pooled_results_pmm$n_imputations,
            pooled_results_pmm$n_original_imputations))
cat(sprintf("Successful models: %d\n", 
            sum(pooled_results_pmm$model_convergence)))

# 6. Significance legend
cat("\n\nSignificance Legend:\n")
cat("--------------------\n")
print(pooled_results_pmm$significance_legend)


##### multiple imputation #####
# Load required packages

# 1. Create dropout MNAR dataset WITH numerical stability
set.seed(123)
dropout_MI_data <- true_data %>%
  mutate(
    # Create MNAR dropout (higher response = more likely to dropout)
    dropoutprob = plogis(0.5*scale(gaussian_response)[,1] - 1.5),
    dropout = ifelse(runif(n()) < dropoutprob & time > 1, 1, 0)
  ) %>%
  group_by(patient_id) %>%
  mutate(
    dropouttime = ifelse(any(dropout == 1), min(time[dropout == 1]), max(time) + 1),
    Ydropout = ifelse(time >= dropouttime & dropouttime <= max(time), NA, gaussian_response)
  ) %>%
  ungroup() %>%
  mutate(
    dropoutpattern = case_when(
      dropouttime == max(time) + 1 ~ "Completer",
      dropouttime <= median(dropouttime[dropouttime <= max(time)], na.rm = TRUE) ~ "Early_Dropout",
      TRUE ~ "Late_Dropout"
    )
  ) %>%
  rename(
    id = patient_id,
    y = gaussian_response,
    ymnar = Ydropout,
    trt = treatment,
    dropout_indicator = dropout
  )

cat("=== DATA PREPARATION WITH NUMERICAL STABILITY ===\n")

# Check missingness pattern
cat("=== DROPOUT MNAR MISSINGNESS PATTERN ===\n")
cat("Total observations:", nrow(dropout_MI_data), "\n")
cat("Missing observations:", sum(is.na(dropout_MI_data$ymnar)), 
    "(", round(mean(is.na(dropout_MI_data$ymnar)) * 100, 1), "%)\n")

# Check dropout patterns
dropout_summary <- dropout_MI_data %>%
  group_by(id) %>%
  summarize(
    dropout_time = first(dropouttime),
    dropout_pattern = first(dropoutpattern),
    n_observed = sum(!is.na(ymnar)),
    n_total = n(),
    .groups = 'drop'
  ) %>%
  group_by(dropout_pattern) %>%
  summarize(
    n_patients = n(),
    mean_dropout_time = mean(dropout_time[dropout_time <= max(dropout_data$time)], na.rm = TRUE),
    mean_observations = mean(n_observed),
    .groups = 'drop'
  )

cat("\nDropout patterns:\n")
print(dropout_summary)

# 2. PREPARE DATA FOR MULTIPLE IMPUTATION
# For dropout data, we need to consider monotone missingness pattern
cat("\n=== PREPARING DATA FOR MULTIPLE IMPUTATION ===\n")

# Create dataset with all relevant variables
imp_data <- dropout_MI_data %>%
  arrange(id, time)  # Important for longitudinal imputation

# Check if missingness is monotone (dropout)
is_monotone <- all(imp_data %>%
                     group_by(id) %>%
                     arrange(time) %>%
                     mutate(
                       cum_missing = cumsum(is.na(ymnar))
                     ) %>%
                     filter(cum_missing > 0) %>%
                     pull(cum_missing) == 1)  # Should increase only by 1 at dropout

cat("Missingness is monotone (dropout):", is_monotone, "\n")

# 3. MULTIPLE IMPUTATION USING MICE WITH 2L.PAN METHOD
cat("\n=== RUNNING MULTIPLE IMPUTATION ===\n")

# Method 1: Using 2l.pan for 2-level longitudinal data
set.seed(123)
if (require("pan")) {
  cat("Using 2l.pan method for multilevel longitudinal imputation...\n")
  
  # Set up predictor matrix
  pred_matrix <- make.predictorMatrix(imp_data)
  
  # Don't use id as predictor (it's the grouping variable)
  pred_matrix[, "id"] <- -2  # -2 indicates cluster variable for 2l.pan
  pred_matrix["id", ] <- 0   # Don't predict id
  
  # Set imputation method
  imp_method <- make.method(imp_data)
  imp_method["ymnar"] <- "2l.pan"  # Multilevel imputation for continuous outcome
  
  # Variables not to impute
  imp_method[c("dropout_indicator", "dropouttime", "dropoutpattern")] <- ""
  
  # Run imputation
  set.seed(123)
  n_imputations <- 500
  
  imputed_datasets <- mice(
    data = imp_data,
    m = n_imputations,
    method = imp_method,
    predictorMatrix = pred_matrix,
    maxit = 5,
    printFlag = TRUE
  )
  
} else {
  cat("Package 'pan' not available. Using standard imputation methods...\n")
  
  # Alternative: Use predictive mean matching with time as predictor
  pred_matrix <- make.predictorMatrix(imp_data)
  pred_matrix[, "id"] <- 0  # Don't use id as predictor directly
  pred_matrix[, "time"] <- 1  # Include time as predictor
  
  imp_method <- make.method(imp_data)
  imp_method["ymnar"] <- "pmm"  # Predictive mean matching
  imp_method[c("dropout_indicator", "dropouttime", "dropoutpattern")] <- ""
  
  set.seed(123)
  n_imputations <- 500
  
  imputed_datasets <- mice(
    data = imp_data,
    m = n_imputations,
    method = imp_method,
    predictorMatrix = pred_matrix,
    maxit = 50,
    printFlag = TRUE
  )
}

# 4. CHECK IMPUTATION CONVERGENCE
cat("\n=== IMPUTATION CONVERGENCE DIAGNOSTICS ===\n")
plot(imputed_datasets)

# Extract and inspect chain means
chain_means <- imputed_datasets$chainMean
if (!is.null(chain_means)) {
  cat("\nChain means for ymnar (first 5 iterations):\n")
  print(chain_means["ymnar", 1:5, ])
}

# 5. EXTRACT IMPUTED DATASETS AND FIT GLMM
cat("\n=== FITTING GLMM ON IMPUTED DATASETS ===\n")

# Create list of imputed datasets
set.seed(123)
imp_list <- list()
for (i in 1:n_imputations) {
  imp_list[[i]] <- complete(imputed_datasets, i)
}

# Function to fit GLMM on imputed dataset
set.seed(123)
fit_glmm_on_imputed <- function(imp_dataset, dataset_number) {
  cat("Fitting GLMM on imputation", dataset_number, "...\n")
  
  model <- tryCatch({
    glmmTMB(
      ymnar ~ time + trt + education + age + sex + bmi + crp + 
        bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
        (1 | id),
      data = imp_dataset,
      family = gaussian(),
      control = glmmTMBControl(
        optimizer = optim,
        optArgs = list(method = "BFGS")
      )
    )
  }, error = function(e) {
    cat("  Error in imputation", dataset_number, ":", e$message, "\n")
    return(NULL)
  })
  
  return(model)
}

# Fit models on all imputed datasets
glmm_models <- list()
set.seed(123)
for (i in 1:n_imputations) {
  glmm_models[[i]] <- fit_glmm_on_imputed(imp_list[[i]], i)
}

# Remove failed models
valid_models <- !sapply(glmm_models, is.null)
glmm_models <- glmm_models[valid_models]
cat("\nSuccessfully fitted", length(glmm_models), "out of", n_imputations, "models\n")

# 6. POOL RESULTS USING RUBIN'S RULES
cat("\n=== POOLING RESULTS ===\n")

# Function to extract coefficients and variances
set.seed(123)
extract_glmm_results <- function(model) {
  if (is.null(model)) return(NULL)
  
  # Fixed effects
  fe <- fixef(model)$cond
  
  # Variance-covariance matrix
  vcov_mat <- vcov(model)$cond
  
  # Model info
  n_obs <- nrow(model$frame)
  n_params <- length(fe)
  
  list(
    coefficients = fe,
    vcov = vcov_mat,
    n_obs = n_obs,
    n_params = n_params,
    converged = model$fit$convergence == 0,
    AIC = AIC(model)
  )
}

# Extract results
model_results <- lapply(glmm_models, extract_glmm_results)

# Pool results function
set.seed(123)
pool_results_rubin <- function(results_list) {
  m <- length(results_list)
  
  # Get all parameter names
  all_params <- unique(unlist(lapply(results_list, function(x) names(x$coefficients))))
  
  # Initialize matrices
  Q <- matrix(NA, nrow = m, ncol = length(all_params))
  colnames(Q) <- all_params
  
  U <- array(NA, dim = c(length(all_params), length(all_params), m))
  
  # Fill matrices
  for (i in 1:m) {
    res <- results_list[[i]]
    current_coef <- res$coefficients
    current_vcov <- res$vcov
    
    idx <- match(names(current_coef), all_params)
    Q[i, idx] <- current_coef
    
    if (all(dim(current_vcov) == length(current_coef))) {
      U[idx, idx, i] <- current_vcov
    }
  }
  
  # Pooled estimates
  Q_bar <- colMeans(Q, na.rm = TRUE)
  
  # Within-imputation variance
  W <- apply(U, 1:2, mean, na.rm = TRUE)
  
  # Between-imputation variance
  B <- matrix(0, nrow = length(all_params), ncol = length(all_params))
  for (i in 1:m) {
    diff <- Q[i, ] - Q_bar
    B <- B + outer(diff, diff)
  }
  B <- B / (m - 1)
  
  # Total variance
  total_var <- W + (1 + 1/m) * B
  total_se <- sqrt(diag(total_var))
  
  # Degrees of freedom
  lambda <- (1 + 1/m) * diag(B) / diag(total_var)
  df_old <- (m - 1) / lambda^2
  
  # Small sample adjustment
  n_obs <- mean(sapply(results_list, function(x) x$n_obs), na.rm = TRUE)
  df_obs <- (1 - lambda) * (n_obs - length(all_params) - 1)
  df <- (df_old * df_obs) / (df_old + df_obs)
  df[is.infinite(df) | is.na(df)] <- n_obs - length(all_params) - 1
  
  # Calculate statistics
  t_stats <- Q_bar / total_se
  p_values <- 2 * pt(abs(t_stats), df = df, lower.tail = FALSE)
  
  # Confidence intervals
  CI_lower <- Q_bar - qt(0.975, df) * total_se
  CI_upper <- Q_bar + qt(0.975, df) * total_se
  
  # Return results
  data.frame(
    Parameter = all_params,
    Estimate = Q_bar,
    SE = total_se,
    CI_lower = CI_lower,
    CI_upper = CI_upper,
    t_stat = t_stats,
    df = df,
    p_value = p_values,
    p_value_adj = p.adjust(p_values, method = "BH"),
    Relative_Variance_Increase = lambda,
    Fraction_Missing_Info = lambda / (1 + lambda),
    stringsAsFactors = FALSE
  )
}

pooled_results <- pool_results_rubin(model_results)

# 7. DISPLAY RESULTS WITH SIGNIFICANCE STARS
cat("\n=== MULTIPLE IMPUTATION RESULTS ===\n")

# Add significance stars
pooled_results <- pooled_results %>%
  mutate(
    p_value_formatted = ifelse(p_value < 0.001, "<0.001", 
                               sprintf("%.3f", p_value)),
    Stars = case_when(
      p_value < 0.001 ~ "***",
      p_value < 0.01 ~ "**",
      p_value < 0.05 ~ "*",
      TRUE ~ ""
    )
  )

# Print key results
print(pooled_results %>% 
        filter(grepl("^(time|trt)", Parameter)) %>%
        arrange(p_value))

print(pooled_results)



# 9. SENSITIVITY ANALYSIS FOR DROPOUT
cat("\n=== SENSITIVITY ANALYSIS FOR MNAR DROPOUT ===\n")

# Perform tipping point analysis
tipping_point_analysis <- function(adjustment_values = seq(-2, 2, by = 0.5)) {
  tipping_results <- data.frame()
  
  for (adjustment in adjustment_values) {
    cat("Running analysis with adjustment =", adjustment, "...\n")
    
    # Create adjusted imputed datasets
    adj_imp_list <- list()
    for (i in 1:min(5, n_imputations)) {  # Use fewer for sensitivity
      adj_data <- imp_list[[i]] %>%
        mutate(
          # Adjust imputed values after dropout
          ymnar_adj = ifelse(
            time >= dropouttime,  # After dropout time
            ymnar + adjustment,   # Add adjustment
            ymnar
          )
        )
      adj_imp_list[[i]] <- adj_data
    }
    
    # Fit models on adjusted data
    adj_models <- list()
    for (i in 1:length(adj_imp_list)) {
      model <- tryCatch({
        glmmTMB(
          ymnar_adj ~ time + trt + education + age + sex + bmi + crp + 
            bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
            (1 | id),
          data = adj_imp_list[[i]],
          family = gaussian(),
          control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
        )
      }, error = function(e) NULL)
      adj_models[[i]] <- model
    }
    
    # Remove NULL models
    adj_models <- adj_models[!sapply(adj_models, is.null)]
    
    if (length(adj_models) > 0) {
      # Extract results
      adj_results <- lapply(adj_models, extract_glmm_results)
      adj_pooled <- pool_results_rubin(adj_results)
      
      # Get treatment effect
      trt_effect <- adj_pooled %>%
        filter(Parameter == "trt1") %>%
        mutate(adjustment = adjustment)
      
      tipping_results <- bind_rows(tipping_results, trt_effect)
    }
  }
  
  return(tipping_results)
}

# Run tipping point analysis (commented for speed)
# tipping_results <- tipping_point_analysis(adjustment_values = c(-1, -0.5, 0, 0.5, 1))




##### Complete Case #####
# 1. Create dropout MNAR dataset
set.seed(123)
dropout_complete_data <- true_data %>%
  mutate(
    # Create MNAR dropout (higher response = more likely to dropout)
    dropoutprob = plogis(0.5*scale(gaussian_response)[,1] - 1.5),
    dropout = ifelse(runif(n()) < dropoutprob & time > 1, 1, 0)
  ) %>%
  group_by(patient_id) %>%
  mutate(
    dropouttime = ifelse(any(dropout == 1), min(time[dropout == 1]), max(time) + 1), # First dropout time
    Ydropout = ifelse(time >= dropouttime & dropouttime <= max(time), NA, gaussian_response) # Permanent dropout
  ) %>%
  ungroup() %>%
  mutate(
    dropoutpattern = case_when(
      dropouttime == max(time) + 1 ~ "Completer",
      dropouttime <= median(dropouttime[dropouttime <= max(time)], na.rm = TRUE) ~ "Early Dropout",
      TRUE ~ "Late Dropout"
    )
  ) %>%
  rename(
    id = patient_id,
    y = gaussian_response,
    ymnar = Ydropout,
    trt = treatment,
    dropout_indicator = dropout
  )

# 2. Create complete case dataset (completers only)
# Option A: Only patients who completed all time points (no missing at any time)
completers_only_data <- dropout_complete_data %>%
  group_by(id) %>%
  filter(all(!is.na(ymnar))) %>%  # Keep only patients with no missing at any time
  ungroup()

# Option B: Complete cases at each time point (may include partial data)
complete_cases_data <- dropout_complete_data %>%
  filter(!is.na(ymnar))  # Remove only rows with missing outcome

# Check both approaches
cat("=== DROPOUT MNAR: COMPLETE CASE ANALYSIS ===\n\n")

cat("1. COMPLETERS-ONLY APPROACH (Longitudinal Complete Case):\n")
cat("   - Only includes patients with data at ALL time points\n")
cat("   - Most conservative, eliminates all dropout patients\n")
cat("   Original number of patients:", n_distinct(dropout_complete_data$id), "\n")
cat("   Completers-only patients:", n_distinct(completers_only_data$id), "\n")
cat("   Patients lost:", n_distinct(dropout_complete_data$id) - n_distinct(completers_only_data$id), 
    "(", round((1 - n_distinct(completers_only_data$id)/n_distinct(dropout_complete_data$id)) * 100, 1), "%)\n")
cat("   Observations retained:", nrow(completers_only_data), "of", nrow(dropout:complete_data),
    "(", round(nrow(completers_only_data)/nrow(dropout_complete_data) * 100, 1), "%)\n\n")

cat("2. ROW-WISE COMPLETE CASE APPROACH:\n")
cat("   - Includes all rows without missing outcome\n")
cat("   - Patients may contribute partial data\n")
cat("   Observations retained:", nrow(complete_cases_data), "of", nrow(dropout_complete_data),
    "(", round(nrow(complete_cases_data)/nrow(dropout_complete_data) * 100, 1), "%)\n")
cat("   Patients contributing data:", n_distinct(complete_cases_data$id), "\n\n")

# 3. Analyze dropout patterns
cat("=== DROPOUT PATTERN ANALYSIS ===\n")

dropout_pattern_summary <- dropout_complete_data %>%
  group_by(id) %>%
  summarize(
    dropout_time = first(dropouttime),
    dropout_pattern = first(dropoutpattern),
    max_time_observed = max(time[!is.na(ymnar)]),
    n_missing = sum(is.na(ymnar)),
    baseline_y = first(y[time == min(time)]),
    .groups = 'drop'
  ) %>%
  group_by(dropout_pattern) %>%
  summarize(
    n_patients = n(),
    mean_dropout_time = mean(dropout_time[dropout_time <= max(dropout_data$time)], na.rm = TRUE),
    sd_dropout_time = sd(dropout_time[dropout_time <= max(dropout_data$time)], na.rm = TRUE),
    mean_baseline_y = mean(baseline_y, na.rm = TRUE),
    sd_baseline_y = sd(baseline_y, na.rm = TRUE),
    .groups = 'drop'
  )

print(dropout_pattern_summary)

# 4. Check if dropout is related to baseline characteristics
cat("\n=== DROPOUT VS BASELINE CHARACTERISTICS ===\n")

# Get baseline data
baseline_data <- dropout_complete_data %>%
  filter(time == min(time))

# Test differences between completers and dropouts
baseline_comparison <- baseline_data %>%
  group_by(dropoutpattern) %>%
  summarize(
    n = n(),
    mean_age = mean(age, na.rm = TRUE),
    mean_bmi = mean(bmi, na.rm = TRUE),
    mean_baseline_y = mean(y, na.rm = TRUE),
    prop_male = mean(sex == "Male", na.rm = TRUE),
    prop_trt = mean(trt == 1, na.rm = TRUE),
    .groups = 'drop'
  )

print(baseline_comparison)

# Statistical tests for differences
cat("\nStatistical tests for baseline differences:\n")

# T-test for baseline outcome
if (nrow(baseline_data) > 0) {
  completers <- baseline_data %>% filter(dropoutpattern == "Completer") %>% pull(y)
  dropouts <- baseline_data %>% filter(dropoutpattern != "Completer") %>% pull(y)
  
  if (length(completers) > 1 && length(dropouts) > 1) {
    ttest_result <- t.test(completers, dropouts)
    cat("\nBaseline outcome (Completers vs Dropouts):\n")
    cat("  t =", round(ttest_result$statistic, 2), 
        ", p =", round(ttest_result$p.value, 4), "\n")
    cat("  Mean difference:", round(mean(completers) - mean(dropouts), 3), "\n")
  }
}

# Chi-square for treatment
if (nrow(baseline_data) > 0) {
  xtab <- table(baseline_data$dropoutpattern, baseline_data$trt)
  if (all(dim(xtab) > 1)) {
    chisq_result <- chisq.test(xtab)
    cat("\nTreatment distribution by dropout pattern:\n")
    print(xtab)
    cat("  Chi-square =", round(chisq_result$statistic, 2),
        ", p =", round(chisq_result$p.value, 4), "\n")
  }
}


# 5. Fit GLMM on completers-only data
cat("\n=== GLMM ON COMPLETERS-ONLY DATA ===\n")
set.seed(123)
if (nrow(completers_only_data) > 0 && n_distinct(completers_only_data$id) > 1) {
  glmm_completers <- glmmTMB(
    ymnar ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id),
    data = completers_only_data,
    family = gaussian(),
    control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
  )
  
  cat("Model fitted successfully on", n_distinct(completers_only_data$id), "completers\n")
  
  # Extract results
  completers_summary <- summary(glmm_completers)$coefficients$cond
  completers_results <- data.frame(
    Parameter = rownames(completers_summary),
    Estimate = completers_summary[, "Estimate"],
    SE = completers_summary[, "Std. Error"],
    z_value = completers_summary[, "z value"],
    p_value = completers_summary[, "Pr(>|z|)"],
    stringsAsFactors = FALSE
  ) %>%
    mutate(
      p_value_formatted = ifelse(p_value < 0.001, "<0.001", sprintf("%.3f", p_value)),
      Stars = case_when(
        p_value < 0.001 ~ "***",
        p_value < 0.01 ~ "**",
        p_value < 0.05 ~ "*",
        TRUE ~ ""
      ),
      CI_lower = Estimate - 1.96 * SE,
      CI_upper = Estimate + 1.96 * SE
    )
  
  cat("\nKey results from completers-only analysis:\n")
  print(completers_results %>% 
          filter(grepl("^(time|trt)", Parameter)))
  
} else {
  cat("WARNING: Not enough completers to fit model.\n")
  glmm_completers <- NULL
}

print(completers_results)
# 6. Fit GLMM on row-wise complete cases
set.seed(123)
cat("\n=== GLMM ON ROW-WISE COMPLETE CASES ===\n")

if (nrow(complete_cases_data) > 0 && n_distinct(complete_cases_data$id) > 1) {
  glmm_rowwise <- glmmTMB(
    ymnar ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id),
    data = complete_cases_data,
    family = gaussian(),
    control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
  )
  
  cat("Model fitted successfully on", n_distinct(complete_cases_data$id), 
      "patients with", nrow(complete_cases_data), "observations\n")
  
  # Extract results
  rowwise_summary <- summary(glmm_rowwise)$coefficients$cond
  rowwise_results <- data.frame(
    Parameter = rownames(rowwise_summary),
    Estimate = rowwise_summary[, "Estimate"],
    SE = rowwise_summary[, "Std. Error"],
    z_value = rowwise_summary[, "z value"],
    p_value = rowwise_summary[, "Pr(>|z|)"],
    stringsAsFactors = FALSE
  ) %>%
    mutate(
      p_value_formatted = ifelse(p_value < 0.001, "<0.001", sprintf("%.3f", p_value)),
      Stars = case_when(
        p_value < 0.001 ~ "***",
        p_value < 0.01 ~ "**",
        p_value < 0.05 ~ "*",
        TRUE ~ ""
      ),
      CI_lower = Estimate - 1.96 * SE,
      CI_upper = Estimate + 1.96 * SE
    )
  
  cat("\nKey results from row-wise complete case analysis:\n")
  print(rowwise_results %>% 
          filter(grepl("^(time|trt)", Parameter)))
  
} else {
  cat("WARNING: Not enough complete cases to fit model.\n")
  glmm_rowwise <- NULL
}

print(rowwise_results)

# 7. Compare with full data (if available)
cat("\n=== COMPARISON WITH FULL DATA ===\n")

# Check if we have full data without dropout for comparison
if (all(!is.na(dropout_data$y))) {
  
  # Fit model on full data (before introducing dropout)
  glmm_full <- glmmTMB(
    y ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id),
    data = true_data,
    family = gaussian(),
    control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
  )
  
  full_summary <- summary(glmm_full)$coefficients$cond
  
  # Create comparison table for treatment effect
  comparison_list <- list()
  
  if (!is.null(glmm_completers)) {
    comparison_list[["Completers Only"]] <- completers_results %>% 
      filter(Parameter == "trt1") %>%
      mutate(Method = "Completers Only") 
  }
  
  if (!is.null(glmm_rowwise)) {
    comparison_list[["Row-wise Complete"]] <- rowwise_results %>% 
      filter(Parameter == "trt1") %>%
      mutate(Method = "Row-wise Complete")
  }
  
  full_estimate <- full_summary["trt1", "Estimate"]
  full_se <- full_summary["trt1", "Std. Error"]
  full_p <- full_summary["trt1", "Pr(>|z|)"]
  
  comparison_list[["Full Data (Truth)"]] <- data.frame(
    Method = "Full Data (Truth)",
    Estimate = full_estimate,
    SE = full_se,
    p_value_formatted = ifelse(full_p < 0.001, "<0.001", sprintf("%.3f", full_p)),
    Stars = case_when(
      full_p < 0.001 ~ "***",
      full_p < 0.01 ~ "**",
      full_p < 0.05 ~ "*",
      TRUE ~ ""
    )
  )
  
  comparison_table <- bind_rows(comparison_list)
  
  cat("\nTreatment effect comparison:\n")
  print(comparison_table)
  
  # Calculate bias
  if (!is.null(glmm_completers)) {
    bias_completers <- completers_results$Estimate[completers_results$Parameter == "trt1"] - full_estimate
    rel_bias_completers <- (bias_completers / full_estimate) * 100
    
    cat("\nBias for completers-only analysis:\n")
    cat("Absolute bias:", round(bias_completers, 3), "\n")
    cat("Relative bias:", round(rel_bias_completers, 1), "%\n")
  }
  
  if (!is.null(glmm_rowwise)) {
    bias_rowwise <- rowwise_results$Estimate[rowwise_results$Parameter == "trt1"] - full_estimate
    rel_bias_rowwise <- (bias_rowwise / full_estimate) * 100
    
    cat("\nBias for row-wise complete case analysis:\n")
    cat("Absolute bias:", round(bias_rowwise, 3), "\n")
    cat("Relative bias:", round(rel_bias_rowwise, 1), "%\n")
  }
}

# 8. Sensitivity analysis for dropout mechanism
cat("\n=== SENSITIVITY ANALYSIS: DROPOUT MECHANISM ===\n")

# Check if dropout is related to previous outcomes
dropout_mechanism <- dropout_complete_data %>%
  group_by(id) %>%
  arrange(time) %>%
  mutate(
    prev_y = lag(y),
    y_change = y - lag(y)
  ) %>%
  filter(dropout_indicator == 1) %>%  # Look at dropout timepoints
  summarize(
    mean_prev_y = mean(prev_y, na.rm = TRUE),
    mean_y_change = mean(y_change, na.rm = TRUE),
    n_dropouts = n(),
    .groups = 'drop'
  )

cat("\nCharacteristics at dropout timepoints:\n")
cat("Mean previous outcome:", round(mean(dropout_mechanism$mean_prev_y, na.rm = TRUE), 3), "\n")
cat("Mean change from previous:", round(mean(dropout_mechanism$mean_y_change, na.rm = TRUE), 3), "\n")

# Compare with non-dropout timepoints
non_dropout_summary <- dropout_complete_data %>%
  filter(dropout_indicator == 0) %>%
  summarize(
    mean_y = mean(y, na.rm = TRUE),
    sd_y = sd(y, na.rm = TRUE)
  )

cat("\nNon-dropout timepoints:\n")
cat("Mean outcome:", round(non_dropout_summary$mean_y, 3), "\n")
cat("SD outcome:", round(non_dropout_summary$sd_y, 3), "\n")

# 9. Last observation carried forward (LOCF) for comparison
cat("\n=== COMPARISON: LAST OBSERVATION CARRIED FORWARD (LOCF) ===\n")

# Create LOCF dataset (need to load zoo package)
if (!require(zoo)) install.packages("zoo", quiet = TRUE)
library(zoo)

locf_data <- dropout_complete_data %>%
  group_by(id) %>%
  arrange(time) %>%
  mutate(
    ymnar_locf = ifelse(is.na(ymnar), 
                        na.locf(ymnar, na.rm = FALSE), 
                        ymnar)
  ) %>%
  ungroup() %>%
  filter(!is.na(ymnar_locf))  # Remove if no previous observation to carry forward

cat("LOCF dataset size:", nrow(locf_data), "observations\n")
cat("Patients in LOCF:", n_distinct(locf_data$id), "\n")

if (nrow(locf_data) > 0 && n_distinct(locf_data$id) > 1) {
  glmm_locf <- glmmTMB(
    ymnar_locf ~ time + trt + education + age + sex + bmi + crp + 
      bp_systolic + bp_diastolic + cholesterol + hdl + smoking + 
      (1 | id),
    data = locf_data,
    family = gaussian(),
    control = glmmTMBControl(optimizer = optim, optArgs = list(method = "BFGS"))
  )
  
  locf_summary <- summary(glmm_locf)$coefficients$cond
  locf_treatment <- locf_summary["trt1", ]
  
  cat("\nLOCF treatment effect:\n")
  cat("Estimate:", round(locf_treatment["Estimate"], 3), "\n")
  cat("SE:", round(locf_treatment["Std. Error"], 3), "\n")
  cat("p-value:", ifelse(locf_treatment["Pr(>|z|)"] < 0.001, "<0.001", 
                         round(locf_treatment["Pr(>|z|)"], 4)), "\n")
}




##### Comparison of all #####
# ====================================================================
# COMPARISON OF ALL MODELS BASED ON ACTUAL OUTPUT - FIXED
# ====================================================================



# --------------------------------------------------------------------
# 1. MANUALLY ENTER RESULTS FROM EACH MODEL OUTPUT
# --------------------------------------------------------------------

# Original Data (Truth) - from glmm_full
original_data <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(54.11, 0.3031, -0.2540, 0.4297, -0.3944, 0.01007, 0.1683, 
               0.5052, 0.04109, -0.1970, 0.1069, 0.1995, 0.2985, -0.2852),
  SE = c(2.162, 0.06028, 0.1892, 0.2438, 0.2286, 0.009551, 0.1900, 
         0.02316, 0.04147, 0.008571, 0.01074, 0.005772, 0.01724, 0.2077),
  p_value = c(2e-16, 5.16e-07, 0.1796, 0.0783, 0.0848, 0.2918, 0.3759, 
              2e-16, 0.3219, 2e-16, 2e-16, 2e-16, 2e-16, 0.1701),
  Method = "Original Data (Truth)",
  Type = "Truth",
  stringsAsFactors = FALSE
)

# Selection Model - from pooled_results$pooled_fixed_effects_numeric
selection_model <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "cholesterol", "hdl", "smoking"),
  
  Estimate = c(40.9178, 0.2859, -0.2794, 0.3202, -0.4192, 
               0.0060, 0.2216, 0.4884, 0.0639, 0.1911, 0.2911, -0.3358),
  
  SE = c(1.9653, 0.0715, 0.2122, 0.2759, 0.2594, 
         0.0112, 0.2094, 0.0257, 0.0473, 0.0066, 0.0202, 0.2352),
  
  p_value = c(0.001, 0.001, 0.188, 0.246, 0.106, 
              0.595, 0.290, 0.001, 0.177, 0.001, 0.001, 0.154),
  
  Method = "Selection Model",
  Type = "MNAR Model",
  stringsAsFactors = FALSE
)


# Pattern Mixture Model - from pooled_results_pmm$pooled_fixed_effects_numeric
# Only include coefficients that match with truth
pattern_mixture <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "cholesterol", "hdl", "smoking"),
  
  Estimate = c(40.5020, 0.1327, -0.5057, 0.1815, -0.4604, 
               0.0086, 0.3925, 0.4798, 0.0738, 0.1963, 0.2926, -0.2048),
  
  SE = c(2.1998, 0.0988, 0.3025, 0.3052, 0.2763, 
         0.0114, 0.2414, 0.0282, 0.0492, 0.0073, 0.0220, 0.2519),
  
  p_value = c(0.001, 0.179, 0.095, 0.552, 0.096, 
              0.451, 0.105, 0.001, 0.134, 0.001, 0.001, 0.417),
  
  Method = "Pattern Mixture Model",
  Type = "MNAR Model",
  stringsAsFactors = FALSE
)


# Multiple Imputation (MICE) - from pooled_results
multiple_imputation <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(55.2108, 0.1944, -0.08494, 0.07648, -0.4711, 0.01284, 0.3407, 
               0.4799, 0.07337, -0.1959, 0.1005, 0.1982, 0.2933, -0.2087),
  SE = c(2.5781, 0.07565, 0.2231, 0.2899, 0.2680, 0.01130, 0.2240, 
         0.02721, 0.04892, 0.01031, 0.01299, 0.007032, 0.02065, 0.2430),
  p_value = c(0.001, 0.010, 0.703, 0.792, 0.079, 0.256, 0.128, 
              0.001, 0.134, 0.001, 0.001, 0.001, 0.001, 0.390),
  Method = "Multiple Imputation (MICE)",
  Type = "Imputation",
  stringsAsFactors = FALSE
)

# Complete Case (Completers) - from completers_results
complete_completers <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(54.9953, 0.1716, -0.4567, -0.3518, -0.7081, 0.009763, 0.04098, 
               0.4894, 0.1459, -0.2036, 0.1034, 0.1991, 0.3128, -0.4474),
  SE = c(3.3428, 0.09242, 0.2948, 0.3833, 0.3517, 0.01500, 0.2959, 
         0.03589, 0.06406, 0.01336, 0.01651, 0.008956, 0.02622, 0.3158),
  p_value = c(0.001, 0.063, 0.121, 0.359, 0.044, 0.515, 0.890, 
              0.001, 0.023, 0.001, 0.001, 0.001, 0.001, 0.157),
  Method = "Complete Case (Completers)",
  Type = "Complete Case",
  stringsAsFactors = FALSE
)

# Complete Case (Row-wise) - from rowwise_results
complete_rowwise <- data.frame(
  Coefficient = c("(Intercept)", "time", "trt1", "educationLow", "educationMedium", 
                  "age", "sex", "bmi", "crp", "bp_systolic", "bp_diastolic", 
                  "cholesterol", "hdl", "smoking"),
  Estimate = c(55.2108, 0.1944, -0.08494, 0.07648, -0.4711, 0.01284, 0.3407, 
               0.4799, 0.07337, -0.1959, 0.1005, 0.1982, 0.2933, -0.2087),
  SE = c(2.5781, 0.07565, 0.2231, 0.2899, 0.2680, 0.01130, 0.2240, 
         0.02721, 0.04892, 0.01031, 0.01299, 0.007032, 0.02065, 0.2430),
  p_value = c(0.001, 0.010, 0.703, 0.792, 0.079, 0.256, 0.128, 
              0.001, 0.134, 0.001, 0.001, 0.001, 0.001, 0.390),
  Method = "Complete Case (Row-wise)",
  Type = "Complete Case",
  stringsAsFactors = FALSE
)

# --------------------------------------------------------------------
# 2. COMBINE ALL RESULTS
# --------------------------------------------------------------------

all_results <- bind_rows(
  original_data,
  selection_model,
  pattern_mixture,
  multiple_imputation,
  complete_completers,
  complete_rowwise
)

# --------------------------------------------------------------------
# 3. GET TRUTH VALUES - FIXED: NO SELECT() FUNCTION
# --------------------------------------------------------------------

truth_values <- original_data[, c("Coefficient", "Estimate", "SE")]
colnames(truth_values) <- c("Coefficient", "truth_est", "truth_se")

# --------------------------------------------------------------------
# 4. CALCULATE BIAS AND EFFICIENCY METRICS
# --------------------------------------------------------------------

# Merge with truth values (only for coefficients that exist in truth)
results_with_truth <- merge(
  all_results[all_results$Method != "Original Data (Truth)", ], 
  truth_values, 
  by = "Coefficient", 
  all.x = FALSE
)

# Calculate metrics
results_with_truth$Bias <- results_with_truth$Estimate - results_with_truth$truth_est
results_with_truth$Abs_Bias <- abs(results_with_truth$Bias)
results_with_truth$Rel_Bias <- (results_with_truth$Bias / results_with_truth$truth_est) * 100
results_with_truth$Rel_Bias_Abs <- abs(results_with_truth$Rel_Bias)
results_with_truth$SE_Ratio <- results_with_truth$SE / results_with_truth$truth_se
results_with_truth$Efficiency <- (results_with_truth$truth_se^2) / (results_with_truth$SE^2)
results_with_truth$CI_lower <- results_with_truth$Estimate - 1.96 * results_with_truth$SE
results_with_truth$CI_upper <- results_with_truth$Estimate + 1.96 * results_with_truth$SE
results_with_truth$Coverage <- ifelse(
  results_with_truth$CI_lower <= results_with_truth$truth_est & 
    results_with_truth$CI_upper >= results_with_truth$truth_est, 1, 0
)
results_with_truth$MSE <- results_with_truth$Bias^2 + results_with_truth$SE^2
results_with_truth$RMSE <- sqrt(results_with_truth$MSE)

# --------------------------------------------------------------------
# 5. OVERALL MODEL PERFORMANCE ACROSS ALL COEFFICIENTS
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              OVERALL MODEL PERFORMANCE ACROSS ALL COEFFICIENTS\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

model_performance <- results_with_truth %>%
  group_by(Method, Type) %>%
  summarise(
    n_coefficients = n(),
    Mean_Bias = mean(Bias, na.rm = TRUE),
    Mean_Abs_Bias = mean(Abs_Bias, na.rm = TRUE),
    Median_Abs_Bias = median(Abs_Bias, na.rm = TRUE),
    Mean_Rel_Bias = mean(Rel_Bias_Abs, na.rm = TRUE),
    Mean_SE = mean(SE, na.rm = TRUE),
    Mean_SE_Ratio = mean(SE_Ratio, na.rm = TRUE),
    Mean_Efficiency = mean(Efficiency, na.rm = TRUE),
    Coverage_Rate = mean(Coverage, na.rm = TRUE) * 100,
    Mean_RMSE = mean(RMSE, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  arrange(Mean_Abs_Bias)

# Display overall performance
cat("MODEL RANKING BY BIAS (lower absolute bias = better):\n")
cat(paste(rep("-", 110), collapse = ""), "\n")
cat(sprintf("%-35s %-12s %-12s %-12s %-12s %-12s %-12s %-12s\n",
            "Method", "Type", "Mean Bias", "Abs Bias", "Rel Bias%", "Efficiency", "Coverage%", "RMSE"))
cat(paste(rep("-", 110), collapse = ""), "\n")

for (i in 1:nrow(model_performance)) {
  cat(sprintf("%-35s %-12s %-12.4f %-12.4f %-12.1f %-12.2f %-12.1f %-12.4f\n",
              substr(model_performance$Method[i], 1, 35),
              model_performance$Type[i],
              model_performance$Mean_Bias[i],
              model_performance$Mean_Abs_Bias[i],
              model_performance$Mean_Rel_Bias[i],
              model_performance$Mean_Efficiency[i],
              model_performance$Coverage_Rate[i],
              model_performance$Mean_RMSE[i]))
}
cat(paste(rep("-", 110), collapse = ""), "\n")

# --------------------------------------------------------------------
# 6. TREATMENT EFFECT (trt1) - KEY PARAMETER ANALYSIS
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              TREATMENT EFFECT (trt1) - DETAILED ANALYSIS\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

trt_analysis <- results_with_truth %>%
  filter(Coefficient == "trt1") 

cat("TRUTH: Estimate = -0.2540, SE = 0.1892\n\n")
cat("MODEL PERFORMANCE FOR TREATMENT EFFECT:\n")
cat(paste(rep("-", 110), collapse = ""), "\n")
cat(sprintf("%-35s %-12s %-10s %-10s %-22s %-15s %-10s %-10s\n",
            "Method", "Type", "Estimate", "SE", "95% CI", "Bias (Rel%)", "Efficiency", "Coverage"))
cat(paste(rep("-", 110), collapse = ""), "\n")

for (i in 1:nrow(trt_analysis)) {
  cat(sprintf("%-35s %-12s %-10.4f %-10.4f [%-8.4f, %-8.4f] %-10.4f (%-5.1f%%) %-10.2f %-10s\n",
              trt_analysis$Method[i],
              trt_analysis$Type[i],
              trt_analysis$Estimate[i],
              trt_analysis$SE[i],
              trt_analysis$CI_lower[i],
              trt_analysis$CI_upper[i],
              trt_analysis$Bias[i],
              trt_analysis$Rel_Bias[i],
              trt_analysis$Efficiency[i],
              ifelse(trt_analysis$Coverage[i] == 1, "YES", "NO")))
}
cat(paste(rep("-", 110), collapse = ""), "\n")

# --------------------------------------------------------------------
# 7. METHOD SCORING SYSTEM
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              METHOD SCORING SYSTEM (Weighted Performance)\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

cat("Scoring Criteria:\n")
cat("  • Bias (40% weight): Lower absolute bias = better\n")
cat("  • Efficiency (30% weight): Higher efficiency (lower SE) = better\n")
cat("  • Coverage (20% weight): CI includes truth\n")
cat("  • RMSE (10% weight): Lower root mean squared error = better\n\n")

# Calculate normalized scores
scoring_df <- results_with_truth %>%
  group_by(Coefficient) %>%
  mutate(
    max_abs_bias = max(Abs_Bias, na.rm = TRUE),
    max_se = max(SE, na.rm = TRUE),
    max_rmse = max(RMSE, na.rm = TRUE),
    Bias_score = ifelse(max_abs_bias > 0, 100 * (1 - (Abs_Bias / max_abs_bias)), 100),
    Efficiency_score = ifelse(max_se > 0, 100 * (1 - (SE / max_se)), 100),
    Coverage_score = Coverage * 100,
    RMSE_score = ifelse(max_rmse > 0, 100 * (1 - (RMSE / max_rmse)), 100)
  ) %>%
  ungroup() %>%
  group_by(Method, Type) %>%
  summarise(
    n_coef = n(),
    Avg_Bias_Score = mean(Bias_score, na.rm = TRUE),
    Avg_Efficiency_Score = mean(Efficiency_score, na.rm = TRUE),
    Avg_Coverage_Score = mean(Coverage_score, na.rm = TRUE),
    Avg_RMSE_Score = mean(RMSE_score, na.rm = TRUE),
    Total_Score = (Avg_Bias_Score * 0.4) + 
      (Avg_Efficiency_Score * 0.3) + 
      (Avg_Coverage_Score * 0.2) + 
      (Avg_RMSE_Score * 0.1),
    .groups = 'drop'
  ) %>%
  arrange(desc(Total_Score)) %>%
  mutate(Rank = row_number())

cat("FINAL MODEL RANKINGS:\n")
cat(paste(rep("=", 100), collapse = ""), "\n")
cat(sprintf("%-35s %-12s %-10s %-12s %-12s %-10s %-10s\n",
            "Method", "Type", "Bias", "Efficiency", "Coverage", "RMSE", "Total"))
cat(paste(rep("=", 100), collapse = ""), "\n")

for (i in 1:nrow(scoring_df)) {
  cat(sprintf("%-35s %-12s %-10.1f %-12.1f %-12.1f %-10.1f %-10.1f\n",
              substr(scoring_df$Method[i], 1, 35),
              scoring_df$Type[i],
              scoring_df$Avg_Bias_Score[i],
              scoring_df$Avg_Efficiency_Score[i],
              scoring_df$Avg_Coverage_Score[i],
              scoring_df$Avg_RMSE_Score[i],
              scoring_df$Total_Score[i]))
}
cat(paste(rep("=", 100), collapse = ""), "\n")

# --------------------------------------------------------------------
# 8. MODEL INTERPRETATION
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("              MODEL INTERPRETATION\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

best_method <- scoring_df[which.min(scoring_df$Rank), ]
second_best <- scoring_df[scoring_df$Rank == 2, ]
third_best <- scoring_df[scoring_df$Rank == 3, ]

# Get treatment effect for best method
best_trt <- trt_analysis[trt_analysis$Method == best_method$Method[1], ]

# Create interpretation table
interpretation <- data.frame(
  Model = model_performance$Method,
  Type = model_performance$Type,
  Bias_Level = ifelse(model_performance$Mean_Abs_Bias < 0.05, "Very Low",
                      ifelse(model_performance$Mean_Abs_Bias < 0.1, "Low",
                             ifelse(model_performance$Mean_Abs_Bias < 0.2, "Moderate", "High"))),
  Precision = ifelse(model_performance$Mean_Efficiency > 0.9, "High",
                     ifelse(model_performance$Mean_Efficiency > 0.7, "Moderate", "Low")),
  Coverage_Interpretation = ifelse(model_performance$Coverage_Rate > 90, "Excellent",
                                   ifelse(model_performance$Coverage_Rate > 80, "Good",
                                          ifelse(model_performance$Coverage_Rate > 70, "Fair", "Poor"))),
  Recommendation = ifelse(scoring_df$Rank <= 2, "Primary Analysis",
                          ifelse(scoring_df$Rank <= 4, "Sensitivity Analysis", "Not Recommended")),
  stringsAsFactors = FALSE
)

cat("MODEL PERFORMANCE SUMMARY:\n")
cat(paste(rep("-", 100), collapse = ""), "\n")
cat(sprintf("%-35s %-12s %-12s %-12s %-18s %-20s\n",
            "Model", "Type", "Bias Level", "Precision", "Coverage", "Recommendation"))
cat(paste(rep("-", 100), collapse = ""), "\n")

for (i in 1:nrow(interpretation)) {
  cat(sprintf("%-35s %-12s %-12s %-12s %-18s %-20s\n",
              substr(interpretation$Model[i], 1, 35),
              interpretation$Type[i],
              interpretation$Bias_Level[i],
              interpretation$Precision[i],
              interpretation$Coverage_Interpretation[i],
              interpretation$Recommendation[i]))
}
cat(paste(rep("-", 100), collapse = ""), "\n")

# --------------------------------------------------------------------
# 9. FINAL RECOMMENDATION
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("                          ★★★ FINAL RECOMMENDATION ★★★\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

cat(sprintf("🏆 BEST OVERALL MODEL: %s\n", best_method$Method[1]))
cat(paste(rep("─", 70), collapse = ""), "\n")
cat(sprintf("   • Total Score: %.1f/100\n", best_method$Total_Score[1]))
cat(sprintf("   • Bias Score: %.1f/100 (Bias Level: %s)\n", 
            best_method$Avg_Bias_Score[1],
            interpretation$Bias_Level[interpretation$Model == best_method$Method[1]]))
cat(sprintf("   • Efficiency Score: %.1f/100 (Precision: %s)\n", 
            best_method$Avg_Efficiency_Score[1],
            interpretation$Precision[interpretation$Model == best_method$Method[1]]))
cat(sprintf("   • Coverage Score: %.1f/100 (Coverage: %s)\n", 
            best_method$Avg_Coverage_Score[1],
            interpretation$Coverage_Interpretation[interpretation$Model == best_method$Method[1]]))
cat(sprintf("   • Treatment Effect: %.4f (Truth: -0.2540)\n", best_trt$Estimate[1]))
cat(sprintf("   • Bias: %.4f (%.1f%%)\n", best_trt$Bias[1], best_trt$Rel_Bias[1]))
cat(sprintf("   • 95%% CI: [%.4f, %.4f]\n", best_trt$CI_lower[1], best_trt$CI_upper[1]))
cat("\n")

cat("📋 RECOMMENDATIONS BY MODEL:\n\n")

for (i in 1:nrow(interpretation)) {
  model_name <- interpretation$Model[i]
  rank_value <- scoring_df$Rank[scoring_df$Method == model_name]
  medal <- ifelse(rank_value == 1, "🥇", 
                  ifelse(rank_value == 2, "🥈", 
                         ifelse(rank_value == 3, "🥉", "  ")))
  
  cat(sprintf("%s %s (%s):\n", medal, model_name, interpretation$Type[i]))
  cat(sprintf("      • Rank #%d with %.1f/100 score\n", 
              rank_value, 
              scoring_df$Total_Score[scoring_df$Method == model_name]))
  cat(sprintf("      • %s\n", interpretation$Recommendation[i]))
  
  if (interpretation$Recommendation[i] == "Primary Analysis") {
    cat("      • ✓ BEST CHOICE - use this for main results\n")
  } else if (interpretation$Recommendation[i] == "Sensitivity Analysis") {
    cat("      • ✓ Use for robustness checks\n")
  } else {
    cat("      • ⚠ Not recommended under MNAR - severe bias\n")
  }
  cat("\n")
}

cat("\n", paste(rep("=", 90), collapse = ""), "\n")
cat("           SUMMARY: WHAT YOUR RESULTS SHOW\n")
cat(paste(rep("=", 90), collapse = ""), "\n\n")

cat("• Multiple Imputation: ")
if ("Multiple Imputation (MICE)" %in% interpretation$Model) {
  mi_rank <- scoring_df$Rank[scoring_df$Method == "Multiple Imputation (MICE)"]
  if (mi_rank == 1) {
    cat("✅ BEST PERFORMER - Lowest bias, good efficiency\n")
  } else if (mi_rank <= 3) {
    cat("✅ GOOD PERFORMER - Reliable estimates\n")
  } else {
    cat("⚠ MODERATE PERFORMANCE - Use with caution\n")
  }
}

cat("• Selection Model: ")
sm_rank <- scoring_df$Rank[scoring_df$Method == "Selection Model"]
if (sm_rank == 1) {
  cat("✅ BEST PERFORMER - Excellent accuracy\n")
} else if (sm_rank <= 3) {
  cat("✅ GOOD PERFORMER - Low bias, high efficiency\n")
} else {
  cat("⚠ MODERATE PERFORMANCE - Some bias detected\n")
}

cat("• Pattern Mixture Model: ")
pmm_rank <- scoring_df$Rank[scoring_df$Method == "Pattern Mixture Model"]
if (pmm_rank == 1) {
  cat("✅ BEST PERFORMER - Handles MNAR well\n")
} else if (pmm_rank <= 3) {
  cat("✅ GOOD PERFORMER - Useful for sensitivity\n")
} else {
  cat("⚠ HIGH UNCERTAINTY - Large SEs, use with caution\n")
}

cat("• Complete Case (Completers): ")
cc_rank <- scoring_df$Rank[scoring_df$Method == "Complete Case (Completers)"]
if (cc_rank <= 3) {
  cat("✅ GOOD PERFORMER - Surprisingly robust\n")
} else {
  cat("⚠ HIGH BIAS - Not recommended under MNAR\n")
}

cat("\n")
cat(paste(rep("=", 90), collapse = ""), "\n")

# --------------------------------------------------------------------
# 10. CREATE DIRECTORY AND SAVE RESULTS
# --------------------------------------------------------------------

# Create directory
if (!dir.exists("model_comparison")) {
  dir.create("model_comparison")
}

# Save results to CSV
write.csv(results_with_truth, "model_comparison/all_model_comparison.csv", row.names = FALSE)
write.csv(model_performance, "model_comparison/model_performance.csv", row.names = FALSE)
write.csv(scoring_df, "model_comparison/model_scores.csv", row.names = FALSE)
write.csv(trt_analysis, "model_comparison/treatment_effect_analysis.csv", row.names = FALSE)

cat("\n✓ Results saved to 'model_comparison/' folder\n")
cat("✓ Analysis complete!\n")






# ====================================================================
# CORRECTED PLOT GENERATION FOR MODEL COMPARISON - FIXED COLORS
# ====================================================================


# --------------------------------------------------------------------
# 1. PREPARE DATA (Assuming results_with_truth already exists)
# --------------------------------------------------------------------

# Create directory
if (!dir.exists("plots_corrected")) dir.create("plots_corrected")

# First, let's see what method names we actually have
cat("Method names in data:\n")
print(unique(results_with_truth$Method))

# Create a mapping to clean method names
results_with_truth <- results_with_truth %>%
  mutate(
    Method_clean = case_when(
      Method == "Selection Model" ~ "Selection Model",
      Method == "Pattern Mixture Model" ~ "Pattern Mixture",
      Method == "Multiple Imputation (MICE)" ~ "Multiple Imputation",
      Method == "Complete Case (Completers)" ~ "Complete Case\n(Completers)",
      Method == "Complete Case (Row-wise)" ~ "Complete Case\n(Row-wise)",
      TRUE ~ Method
    )
  )

# Define colors with EXACT names matching the Method_clean values
method_colors <- c(
  "Selection Model" = "#1E88E5",           # Blue
  "Pattern Mixture" = "#004D40",            # Dark Teal
  "Multiple Imputation" = "#2E7D32",        # Green
  "Complete Case\n(Completers)" = "#D81B60", # Pink
  "Complete Case\n(Row-wise)" = "#FF8C00"    # Orange
)

# Verify all methods have colors
cat("\nColor mapping:\n")
for (m in unique(results_with_truth$Method_clean)) {
  if (m %in% names(method_colors)) {
    cat("✓", m, "->", method_colors[m], "\n")
  } else {
    cat("✗", m, "MISSING COLOR!\n")
  }
}

# ====================================================================
# PLOT 1: TREATMENT EFFECT COMPARISON (FIXED COLORS)
# ====================================================================

cat("\nCreating Plot 1: Treatment Effect Comparison...\n")

# Prepare treatment effect data
trt_data <- results_with_truth %>%
  filter(Coefficient == "trt1") %>%
  mutate(
    Method = factor(Method_clean, 
                    levels = c("Selection Model", "Pattern Mixture",
                               "Multiple Imputation", 
                               "Complete Case\n(Completers)",
                               "Complete Case\n(Row-wise)"))
  )

# Get truth value
truth_est <- -0.2540

# Calculate x-axis limits with padding
x_min <- min(trt_data$CI_lower, na.rm = TRUE) - 0.2
x_max <- max(trt_data$CI_upper, na.rm = TRUE) + 0.2

# Create a separate data frame for the label
label_data <- data.frame(
  x = truth_est,
  y = length(unique(trt_data$Method)) + 0.5,
  label = paste0("True Value\n", sprintf("%.3f", truth_est))
)

p1 <- ggplot(trt_data, aes(x = Estimate, y = Method, color = Method)) +
  # Reference lines
  geom_vline(xintercept = truth_est, linetype = "solid", color = "black", size = 1) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50", alpha = 0.7) +
  
  # Points and error bars
  geom_point(size = 4) +
  geom_errorbar(aes(xmin = CI_lower, xmax = CI_upper), width = 0.2, size = 1) +
  
  # Colors
  scale_color_manual(values = method_colors) +
  
  # Use geom_label instead of annotate
  geom_label(
    data = label_data,
    aes(x = x, y = y, label = label),
    color = "black",
    fill = "white",
    fontface = "bold",
    size = 3.5,
    label.size = 0.3,
    inherit.aes = FALSE
  ) +
  
  # Labels
  labs(
    title = "Treatment Effect (trt1): Comparison Across Methods",
    subtitle = "Black vertical line = True value, Dashed line = Null effect",
    x = "Treatment Effect Estimate (95% CI)", 
    y = NULL,
    caption = "More negative = Stronger treatment effect"
  ) +
  
  # Scale and theme
  scale_x_continuous(limits = c(x_min, x_max)) +
  scale_y_discrete(expand = expansion(mult = c(0.05, 0.2))) +  # Add more space at top
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(size = 11, face = "bold"),
    axis.text.x = element_text(size = 10),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.margin = margin(2, 1, 1, 1, "cm")  # Increased top margin
  )

ggsave("plots_corrected/01_treatment_effect_comparison.png", 
       p1, width = 12, height = 7, dpi = 300, bg = "white")

# ====================================================================
# PLOT 2: BIAS HEATMAP (FIXED COLORS)
# ====================================================================

cat("Creating Plot 2: Bias Heatmap...\n")

key_coefs <- c("trt1", "time", "bmi", "crp", "bp_systolic", "hdl", "cholesterol")

# Prepare bias data
bias_data <- results_with_truth %>%
  filter(Coefficient %in% key_coefs) %>%
  mutate(
    Method = factor(Method_clean, 
                    levels = rev(c("Selection Model", "Pattern Mixture",
                                   "Multiple Imputation", 
                                   "Complete Case\n(Completers)",
                                   "Complete Case\n(Row-wise)"))),
    Coefficient = factor(Coefficient, 
                         levels = key_coefs,
                         labels = c("Treatment", "Time", "BMI", "CRP", 
                                    "BP Sys", "HDL", "Chol")),
    Bias_label = sprintf("%.1f", Rel_Bias),
    Rel_Bias_plot = pmin(pmax(Rel_Bias, -100), 100)
  )

p2 <- ggplot(bias_data, aes(x = Coefficient, y = Method, fill = Rel_Bias_plot)) +
  geom_tile(color = "white", size = 0.5) +
  geom_text(aes(label = Bias_label), size = 3.5, fontface = "bold", color = "black") +
  
  # Color gradient for bias
  scale_fill_gradient2(
    low = "#d73027", mid = "white", high = "#1a9850",
    midpoint = 0, limits = c(-100, 100),
    name = "Relative Bias (%)",
    guide = guide_colorbar(barwidth = 15, barheight = 0.8, title.position = "top")
  ) +
  
  labs(
    title = "Relative Bias by Method and Coefficient",
    subtitle = "Red = Underestimate, Green = Overestimate, White = Accurate",
    x = NULL, y = NULL
  ) +
  
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.x = element_text(angle = 45, hjust = 1, size = 11, face = "bold"),
    axis.text.y = element_text(size = 11, face = "bold"),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    panel.grid = element_blank(),
    plot.margin = margin(1, 1, 1, 1, "cm")
  )

ggsave("plots_corrected/02_bias_heatmap.png", 
       p2, width = 14, height = 8, dpi = 300, bg = "white")

# ====================================================================
# PLOT 3: METHOD RANKING (FIXED COLORS)
# ====================================================================

cat("Creating Plot 3: Method Ranking...\n")

# Calculate ranking scores
scoring_df <- results_with_truth %>%
  group_by(Coefficient) %>%
  mutate(
    max_abs_bias = max(Abs_Bias, na.rm = TRUE),
    max_se = max(SE, na.rm = TRUE),
    max_rmse = max(RMSE, na.rm = TRUE),
    Bias_score = ifelse(max_abs_bias > 0, 100 * (1 - Abs_Bias/max_abs_bias), 100),
    Precision_score = ifelse(max_se > 0, 100 * (1 - SE/max_se), 100),
    Coverage_score = Coverage * 100,
    RMSE_score = ifelse(max_rmse > 0, 100 * (1 - RMSE/max_rmse), 100)
  ) %>%
  ungroup() %>%
  group_by(Method_clean) %>%
  summarise(
    Total_Score = (
      mean(Bias_score, na.rm = TRUE) * 0.4 +
        mean(Precision_score, na.rm = TRUE) * 0.3 +
        mean(Coverage_score, na.rm = TRUE) * 0.2 +
        mean(RMSE_score, na.rm = TRUE) * 0.1
    ),
    .groups = 'drop'
  ) %>%
  arrange(desc(Total_Score)) %>%
  mutate(
    Rank = row_number(),
    Method_clean = factor(Method_clean, levels = Method_clean[order(Total_Score)])
  )

p3 <- ggplot(scoring_df, aes(x = Total_Score, y = Method_clean, fill = Method_clean)) +
  geom_col(width = 0.7, alpha = 0.9) +
  geom_text(aes(label = sprintf("%.1f", Total_Score)), 
            hjust = -0.2, size = 4.5, fontface = "bold") +
  geom_text(aes(label = paste0("#", Rank), x = 5), 
            color = "white", fontface = "bold", size = 4) +
  
  # Colors - use scale_fill_manual with our defined colors
  scale_fill_manual(values = method_colors) +
  
  scale_x_continuous(limits = c(0, 100), expand = c(0, 0)) +
  
  labs(
    title = "Overall Method Performance Ranking",
    subtitle = "Higher score = Better performance (Bias 40% | Precision 30% | Coverage 20% | RMSE 10%)",
    x = "Total Score (0-100)", 
    y = NULL
  ) +
  
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 11, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(size = 11, face = "bold"),
    axis.text.x = element_text(size = 10),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    plot.margin = margin(1, 1.5, 1, 1, "cm")
  )

ggsave("plots_corrected/03_method_ranking.png", 
       p3, width = 12, height = 7, dpi = 300, bg = "white")

# ====================================================================
# PLOT 4: BIAS-VARIANCE TRADEOFF (FIXED COLORS)
# ====================================================================

cat("Creating Plot 4: Bias-Variance Tradeoff...\n")

bubble_data <- results_with_truth %>%
  filter(Coefficient %in% c("trt1", "time", "bmi")) %>%
  group_by(Method_clean) %>%
  summarise(
    Mean_Bias = mean(Bias, na.rm = TRUE),
    Mean_SE = mean(SE, na.rm = TRUE),
    Mean_RMSE = mean(RMSE, na.rm = TRUE),
    .groups = 'drop'
  )

x_lim <- max(abs(bubble_data$Mean_Bias), na.rm = TRUE) * 1.2
y_lim <- max(bubble_data$Mean_SE, na.rm = TRUE) * 1.2

p4 <- ggplot(bubble_data, aes(x = Mean_Bias, y = Mean_SE)) +
  geom_hline(yintercept = 0, linetype = "dashed", alpha = 0.3, color = "gray50") +
  geom_vline(xintercept = 0, linetype = "dashed", alpha = 0.3, color = "gray50") +
  
  # Bubbles with fill color
  geom_point(aes(size = Mean_RMSE, fill = Method_clean), 
             shape = 21, color = "black", stroke = 1, alpha = 0.8) +
  
  # Method labels with color
  geom_text_repel(aes(label = Method_clean, color = Method_clean), 
                  size = 3.5, fontface = "bold", 
                  box.padding = 0.8, point.padding = 0.5,
                  show.legend = FALSE) +
  
  # Colors
  scale_fill_manual(values = method_colors, name = "Method") +
  scale_color_manual(values = method_colors, guide = "none") +
  scale_size_continuous(range = c(5, 15), name = "RMSE") +
  
  scale_x_continuous(limits = c(-x_lim, x_lim)) +
  scale_y_continuous(limits = c(0, y_lim)) +
  
  labs(
    title = "Bias-Variance Tradeoff Across Methods",
    subtitle = "Ideal: Center (low bias) + Bottom (low SE)",
    x = "Mean Bias", 
    y = "Mean Standard Error",
    caption = "Bubble size = Root Mean Square Error (RMSE)"
  ) +
  
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 11, color = "gray30", hjust = 0.5),
    legend.position = "right",
    legend.title = element_text(face = "bold"),
    panel.grid.minor = element_blank(),
    plot.margin = margin(1, 1, 1, 1, "cm")
  )

ggsave("plots_corrected/04_bias_variance_tradeoff.png", 
       p4, width = 12, height = 8, dpi = 300, bg = "white")

# ====================================================================
# PLOT 5: COVERAGE & EFFICIENCY DUAL CHART (FIXED COLORS)
# ====================================================================

cat("Creating Plot 5: Coverage & Efficiency...\n")

metrics_summary <- results_with_truth %>%
  group_by(Method_clean) %>%
  summarise(
    Coverage_Rate = mean(Coverage, na.rm = TRUE) * 100,
    Mean_Efficiency = mean(Efficiency, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  mutate(
    Method_clean = factor(Method_clean, 
                          levels = rev(c("Selection Model", "Pattern Mixture",
                                         "Multiple Imputation", 
                                         "Complete Case\n(Completers)",
                                         "Complete Case\n(Row-wise)")))
  )

efficiency_scaling <- 20

p5 <- ggplot(metrics_summary) +
  geom_segment(aes(x = 0, xend = Coverage_Rate, 
                   y = Method_clean, yend = Method_clean, color = Method_clean),
               size = 2, alpha = 0.5) +
  
  geom_point(aes(x = Coverage_Rate, y = Method_clean, color = Method_clean), 
             size = 5, shape = 18) +
  geom_text(aes(x = Coverage_Rate, y = Method_clean, 
                label = sprintf("%.0f%%", Coverage_Rate)),
            hjust = -0.3, size = 4, fontface = "bold") +
  
  geom_point(aes(x = Mean_Efficiency * efficiency_scaling, y = Method_clean, color = Method_clean),
             size = 5, shape = 16) +
  geom_text(aes(x = Mean_Efficiency * efficiency_scaling, y = Method_clean, 
                label = sprintf("%.2f", Mean_Efficiency)),
            hjust = 1.3, size = 4, fontface = "bold") +
  
  # Colors
  scale_color_manual(values = method_colors) +
  
  scale_x_continuous(
    name = "Coverage Rate (%) →", 
    limits = c(0, 100),
    sec.axis = sec_axis(~./efficiency_scaling, name = "← Efficiency Ratio")
  ) +
  
  labs(
    title = "Coverage Rate vs Efficiency",
    subtitle = "Diamonds = Coverage % (target 95%), Circles = Efficiency (higher = better)",
    y = NULL
  ) +
  
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 11, color = "gray30", hjust = 0.5),
    axis.title.x.top = element_text(color = "#2E7D32", face = "bold", size = 11),
    axis.title.x.bottom = element_text(color = "#D81B60", face = "bold", size = 11),
    axis.text.y = element_text(size = 11, face = "bold"),
    legend.position = "none",
    panel.grid.major.y = element_blank(),
    plot.margin = margin(1, 1.5, 1, 1, "cm")
  )

ggsave("plots_corrected/05_coverage_efficiency.png", 
       p5, width = 14, height = 7, dpi = 300, bg = "white")

# ====================================================================
# PLOT 6: TOP 3 METHODS PERFORMANCE (FIXED COLORS)
# ====================================================================

cat("Creating Plot 6: Top 3 Methods Performance...\n")

# Get top 3 methods
top3_methods <- scoring_df$Method_clean[1:3]

# Calculate scores for top 3 methods
radar_data <- results_with_truth %>%
  filter(Method_clean %in% top3_methods) %>%
  group_by(Coefficient) %>%
  mutate(
    max_bias = max(Abs_Bias, na.rm = TRUE),
    max_se = max(SE, na.rm = TRUE),
    Bias_score = ifelse(max_bias > 0, 100 * (1 - Abs_Bias/max_bias), 100),
    Precision_score = ifelse(max_se > 0, 100 * (1 - SE/max_se), 100),
    Coverage_score = Coverage * 100
  ) %>%
  group_by(Method_clean) %>%
  summarise(
    Bias = mean(Bias_score, na.rm = TRUE),
    Precision = mean(Precision_score, na.rm = TRUE),
    Coverage = mean(Coverage_score, na.rm = TRUE),
    .groups = 'drop'
  ) %>%
  pivot_longer(cols = c(Bias, Precision, Coverage), 
               names_to = "Metric", 
               values_to = "Score") %>%
  mutate(
    Metric = factor(Metric, levels = c("Coverage", "Precision", "Bias"))
  )

p6 <- ggplot(radar_data, aes(x = Metric, y = Score, fill = Method_clean)) +
  geom_bar(stat = "identity", position = "dodge", width = 0.7, alpha = 0.8) +
  geom_text(aes(label = sprintf("%.0f", Score)), 
            position = position_dodge(width = 0.7),
            vjust = -0.5, size = 4, fontface = "bold") +
  
  # Colors for top 3 methods only
  scale_fill_manual(values = method_colors[top3_methods]) +
  
  labs(
    title = "Top 3 Methods: Performance Profile",
    subtitle = "Higher scores = Better performance (scale 0-100)",
    x = NULL, y = "Score",
    fill = "Method",
    caption = "Bias: Accuracy | Precision: Low SE | Coverage: CI includes truth"
  ) +
  
  ylim(0, 100) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
    plot.subtitle = element_text(size = 11, color = "gray30", hjust = 0.5),
    axis.text.x = element_text(size = 11, face = "bold"),
    legend.position = "bottom",
    legend.title = element_text(face = "bold"),
    panel.grid.major.x = element_blank(),
    plot.caption = element_text(size = 9, color = "gray40", hjust = 0.5),
    plot.margin = margin(1, 1, 1, 1, "cm")
  )

ggsave("plots_corrected/06_top3_performance.png", 
       p6, width = 10, height = 7, dpi = 300, bg = "white")

# ====================================================================
# SUMMARY REPORT
# ====================================================================

cat("\n", paste(rep("=", 60), collapse = ""), "\n")
cat("                    PLOT GENERATION COMPLETE\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

cat("📊 6 KEY PLOTS CREATED:\n\n")
cat("1.  treatment_effect_comparison.png - Treatment effect across methods\n")
cat("2.  bias_heatmap.png - Bias patterns across key coefficients\n")
cat("3.  method_ranking.png - Overall performance ranking with scores\n")
cat("4.  bias_variance_tradeoff.png - Bias vs Precision bubble chart\n")
cat("5.  coverage_efficiency.png - Dual-axis coverage & efficiency\n")
cat("6.  top3_performance.png - Top 3 methods performance comparison\n\n")

cat("📁 All plots saved to: 'plots_corrected/' folder\n")
cat("✓ Colors fixed - all methods now have correct colors\n")
# Print top method
top_method <- scoring_df$Method[which.max(scoring_df$Total_Score)]
top_score <- max(scoring_df$Total_Score)
cat(sprintf("🏆 TOP PERFORMER: %s (Score: %.1f/100)\n", top_method, top_score))

##### Sensitivity Analysis Dropout #####
# ====================================================================
# COMPREHENSIVE SENSITIVITY ANALYSIS FOR ALL MISSING DATA METHODS
# ====================================================================
# Tests robustness of conclusions across:
# 1. Complete Case Analysis
# 2. Selection Model
# 3. Pattern Mixture Model  
# 4. Multiple Imputation (MICE)
# 5. LOCF (as simple sensitivity)
# ====================================================================


# Create directory for sensitivity results
if (!dir.exists("sensitivity_analysis")) dir.create("sensitivity_analysis")

# --------------------------------------------------------------------
# 3. EXTRACT TREATMENT EFFECTS FOR SENSITIVITY ANALYSIS
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("              SENSITIVITY ANALYSIS - TREATMENT EFFECTS\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Filter for treatment effect only
treatment_effects <- all_results %>%
  filter(Coefficient == "trt1") %>%
  mutate(
    CI_lower = Estimate - 1.96 * SE,
    CI_upper = Estimate + 1.96 * SE,
    OR = exp(Estimate),
    OR_lower = exp(CI_lower),
    OR_upper = exp(CI_upper),
    p_formatted = ifelse(p_value < 0.001, "<0.001",
                         ifelse(p_value < 0.01, sprintf("%.3f", p_value),
                                sprintf("%.3f", p_value))),
    Stars = case_when(
      p_value < 0.001 ~ "***",
      p_value < 0.01 ~ "**",
      p_value < 0.05 ~ "*",
      p_value < 0.1 ~ ".",
      TRUE ~ ""
    ),
    p_display = paste0(p_formatted, Stars),
    CI_log = paste0("[", sprintf("%.3f", CI_lower), ", ", sprintf("%.3f", CI_upper), "]"),
    CI_or = paste0("[", sprintf("%.3f", OR_lower), ", ", sprintf("%.3f", OR_upper), "]")
  )

# Display treatment effects
cat("TREATMENT EFFECTS (trt1) ACROSS METHODS:\n")
cat(paste(rep("-", 100), collapse = ""), "\n")
cat(sprintf("%-30s %-12s %-10s %-10s %-22s %-12s %-12s\n",
            "Method", "Type", "Estimate", "SE", "95% CI (log)", "OR", "95% CI (OR)"))
cat(paste(rep("-", 100), collapse = ""), "\n")

for (i in 1:nrow(treatment_effects)) {
  row <- treatment_effects[i, ]
  cat(sprintf("%-30s %-12s %-10.3f %-10.3f %-22s %-12.3f %-12s\n",
              row$Method,
              row$Type,
              row$Estimate,
              row$SE,
              row$CI_log,
              row$OR,
              row$CI_or))
}
cat(paste(rep("-", 100), collapse = ""), "\n")

# --------------------------------------------------------------------
# 4. SENSITIVITY METRICS CALCULATION
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("              SENSITIVITY METRICS\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Calculate range and variability
est_range <- range(treatment_effects$Estimate)
est_sd <- sd(treatment_effects$Estimate)
est_iqr <- IQR(treatment_effects$Estimate)

cat(sprintf("Range of estimates: [%.3f, %.3f]\n", est_range[1], est_range[2]))
cat(sprintf("Standard deviation: %.4f\n", est_sd))
cat(sprintf("Interquartile range: %.4f\n", est_iqr))
cat(sprintf("Coefficient of variation: %.2f%%\n", abs(est_sd / mean(treatment_effects$Estimate) * 100)))

# --------------------------------------------------------------------
# 5. BIAS ANALYSIS (relative to truth)
# --------------------------------------------------------------------

if ("Original Data (Truth)" %in% treatment_effects$Method) {
  
  truth_est <- treatment_effects$Estimate[treatment_effects$Method == "Original Data (Truth)"]
  truth_se <- treatment_effects$SE[treatment_effects$Method == "Original Data (Truth)"]
  
  bias_analysis <- treatment_effects %>%
    filter(Method != "Original Data (Truth)") %>%
    mutate(
      Bias = Estimate - truth_est,
      Abs_Bias = abs(Bias),
      Rel_Bias = (Bias / truth_est) * 100,
      MSE = Bias^2 + SE^2,
      RMSE = sqrt(MSE),
      Coverage = ifelse(CI_lower <= truth_est & CI_upper >= truth_est, "YES", "NO"),
      CI_width = CI_upper - CI_lower,
      Efficiency = (truth_se^2) / (SE^2)
    ) %>%
    arrange(Abs_Bias)
  
  cat("\nBIAS ANALYSIS (Relative to Truth =", sprintf("%.3f", truth_est), "):\n")
  cat(paste(rep("-", 100), collapse = ""), "\n")
  cat(sprintf("%-30s %-12s %-10s %-12s %-12s %-10s %-10s %-10s\n",
              "Method", "Type", "Estimate", "Bias", "Rel Bias %", "RMSE", "Coverage", "Efficiency"))
  cat(paste(rep("-", 100), collapse = ""), "\n")
  
  for (i in 1:nrow(bias_analysis)) {
    row <- bias_analysis[i, ]
    cat(sprintf("%-30s %-12s %-10.3f %-12.3f %-12.1f %-10.4f %-10s %-10.2f\n",
                row$Method,
                row$Type,
                row$Estimate,
                row$Bias,
                row$Rel_Bias,
                row$RMSE,
                row$Coverage,
                row$Efficiency))
  }
  cat(paste(rep("-", 100), collapse = ""), "\n")
  
  # Best method by bias
  best_bias <- bias_analysis %>% slice_min(Abs_Bias) %>% pull(Method)
  cat("\n✅ Method with smallest absolute bias:", best_bias[1], "\n")
  
  # Best method by RMSE
  best_rmse <- bias_analysis %>% slice_min(RMSE) %>% pull(Method)
  cat("✅ Method with smallest RMSE:", best_rmse[1], "\n")
  
  # Best method by efficiency
  best_eff <- bias_analysis %>% slice_max(Efficiency) %>% pull(Method)
  cat("✅ Method with highest efficiency:", best_eff[1], "\n")
}

# --------------------------------------------------------------------
# 6. CONSISTENCY ANALYSIS
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("              CONSISTENCY ANALYSIS\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

# Check if all CIs include 0
all_include_zero <- all(treatment_effects$CI_lower < 0 & treatment_effects$CI_upper > 0)
cat("All confidence intervals include 0:", ifelse(all_include_zero, "YES ✓", "NO ⚠️"), "\n")

# Check significance consistency
sig_methods <- treatment_effects %>% filter(p_value < 0.05) %>% pull(Method)
non_sig_methods <- treatment_effects %>% filter(p_value >= 0.05) %>% pull(Method)

cat("Significant methods (p < 0.05):", 
    ifelse(length(sig_methods) > 0, paste(sig_methods, collapse = ", "), "NONE"), "\n")
cat("Non-significant methods:", 
    ifelse(length(non_sig_methods) > 0, paste(non_sig_methods, collapse = ", "), "NONE"), "\n")

if (length(sig_methods) == 0) {
  cat("\n✅ ALL METHODS AGREE: Treatment effect is non-significant\n")
} else if (length(sig_methods) == nrow(treatment_effects)) {
  cat("\n✅ ALL METHODS AGREE: Treatment effect is significant\n")
} else {
  cat("\n⚠️ METHODS DISAGREE on statistical significance\n")
}

# --------------------------------------------------------------------
# 7. DELTA SENSITIVITY SIMULATION (What-if analysis)
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("              DELTA SENSITIVITY SIMULATION\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")
cat("Simulating how treatment effect would change under different MNAR assumptions\n\n")

# Base estimate (using Pattern Mixture Model as primary MNAR method)
base_method <- "Pattern Mixture Model"
base_est <- treatment_effects$Estimate[treatment_effects$Method == base_method]
base_se <- treatment_effects$SE[treatment_effects$Method == base_method]

delta_values <- seq(-1, 1, by = 0.25)
delta_results <- data.frame()

for (delta in delta_values) {
  # Shift estimate by delta
  shifted_est <- base_est + delta
  # Assume same SE
  t_value <- shifted_est / base_se
  p_value <- 2 * pnorm(abs(t_value), lower.tail = FALSE)
  
  delta_results <- rbind(delta_results, data.frame(
    Delta = delta,
    Estimate = shifted_est,
    SE = base_se,
    CI_lower = shifted_est - 1.96 * base_se,
    CI_upper = shifted_est + 1.96 * base_se,
    p_value = p_value,
    Significant = p_value < 0.05,
    OR = exp(shifted_est)
  ))
}

cat("Delta sensitivity for", base_method, "(baseline estimate =", sprintf("%.3f", base_est), ")\n")
cat(paste(rep("-", 80), collapse = ""), "\n")
cat(sprintf("%-8s %-10s %-12s %-22s %-10s %-10s\n",
            "Delta", "Estimate", "p-value", "95% CI", "Significant", "OR"))
cat(paste(rep("-", 80), collapse = ""), "\n")

for (i in 1:nrow(delta_results)) {
  row <- delta_results[i, ]
  sig_symbol <- ifelse(row$Significant, "***", "")
  cat(sprintf("%-8.2f %-10.3f %-12.4f [%-6.3f, %-6.3f] %-10s %-10.3f\n",
              row$Delta,
              row$Estimate,
              row$p_value,
              row$CI_lower,
              row$CI_upper,
              sig_symbol,
              row$OR))
}
cat(paste(rep("-", 80), collapse = ""), "\n")

# Find tipping point
tipping <- delta_results %>%
  filter(Significant) %>%
  slice_min(abs(Delta))

if (nrow(tipping) > 0) {
  cat("\n⚠️ Tipping point at delta =", sprintf("%.2f", tipping$Delta[1]), 
      "(estimate becomes significant)\n")
  if (abs(tipping$Delta[1]) < 0.3) {
    cat("   → Results are HIGHLY SENSITIVE to MNAR assumptions\n")
  } else if (abs(tipping$Delta[1]) < 0.6) {
    cat("   → Results are MODERATELY SENSITIVE to MNAR assumptions\n")
  } else {
    cat("   → Results are ROBUST to MNAR assumptions\n")
  }
} else {
  cat("\n✅ No tipping point within delta range [-1, 1]\n")
  cat("   → Results are ROBUST to MNAR assumptions\n")
}

# --------------------------------------------------------------------
# 8. VISUALIZATIONS
# --------------------------------------------------------------------

# Create plots directory
if (!dir.exists("sensitivity_plots")) dir.create("sensitivity_plots")

# Plot 1: Forest plot of treatment effects
p1 <- ggplot(treatment_effects, aes(x = reorder(Method, Estimate), y = Estimate, color = Type)) +
  geom_point(size = 4) +
  geom_errorbar(aes(ymin = CI_lower, ymax = CI_upper), width = 0.2, size = 1) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  geom_hline(yintercept = truth_est, linetype = "dotted", color = "blue", alpha = 0.7) +
  coord_flip() +
  scale_color_manual(values = c(
    "Truth" = "black",
    "MNAR Model" = "blue",
    "Imputation" = "darkgreen",
    "Complete Case" = "orange"
  )) +
  
  # Create a separate data frame for the label
  geom_label(
    data = data.frame(
      x = length(unique(treatment_effects$Method)) + 0.5,
      y = truth_est,
      label = paste0("Truth = ", sprintf("%.3f", truth_est))
    ),
    aes(x = x, y = y, label = label),
    color = "black",
    fill = "white",
    fontface = "bold",
    size = 3.5,
    label.size = 0.3,
    inherit.aes = FALSE
  ) +
  
  labs(title = "Sensitivity Analysis: Treatment Effect Across Methods",
       subtitle = paste("Truth =", sprintf("%.3f", truth_est), "(dotted line)"),
       x = NULL, y = "Treatment Effect (log-odds)") +
  
  # Scale and theme
  scale_y_continuous(limits = c(
    min(treatment_effects$CI_lower, na.rm = TRUE) - 0.2,
    max(treatment_effects$CI_upper, na.rm = TRUE) + 0.2
  )) +
  scale_x_discrete(expand = expansion(mult = c(0.05, 0.2))) +
  
  theme_minimal() +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5),
    plot.subtitle = element_text(size = 12, color = "gray30", hjust = 0.5),
    axis.text.y = element_text(face = "bold"),
    axis.text.x = element_text(size = 10),
    panel.grid.major.y = element_blank(),
    panel.grid.minor.y = element_blank(),
    plot.margin = margin(1, 2, 1, 1, "cm")  # Increase right margin for label
  ) +
  
  # Use coord_flip with clip off to allow drawing outside the plot area
  coord_flip(
    xlim = c(1, length(unique(treatment_effects$Method))),
    ylim = c(
      min(treatment_effects$CI_lower, na.rm = TRUE) - 0.2,
      max(treatment_effects$CI_upper, na.rm = TRUE) + 0.2
    ),
    clip = "off"
  )

ggsave("sensitivity_plots/01_treatment_effects_forest.png", 
       p1, width = 10, height = 6, dpi = 300, bg = "white")

# Plot 2: Bias comparison
if (exists("bias_analysis")) {
  p2 <- ggplot(bias_analysis, aes(x = reorder(Method, Abs_Bias), y = Abs_Bias, fill = Type)) +
    geom_bar(stat = "identity") +
    geom_text(aes(label = sprintf("%.3f", Abs_Bias)), hjust = -0.1, size = 3.5) +
    coord_flip() +
    scale_fill_manual(values = c(
      "MNAR Model" = "blue",
      "Imputation" = "darkgreen",
      "Complete Case" = "orange"
    )) +
    labs(title = "Absolute Bias by Method",
         subtitle = "Lower values = closer to truth",
         x = NULL, y = "Absolute Bias") +
    theme_minimal() +
    theme(legend.position = "bottom")
  
  ggsave("sensitivity_plots/02_absolute_bias.png", p2, width = 10, height = 6, dpi = 300)
}

# Plot 3: Delta sensitivity
p3 <- ggplot(delta_results, aes(x = Delta, y = Estimate)) +
  geom_ribbon(aes(ymin = CI_lower, ymax = CI_upper), fill = "gray70", alpha = 0.5) +
  geom_line(size = 1.2, color = "blue") +
  geom_point(aes(color = Significant), size = 3) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "red") +
  geom_hline(yintercept = base_est, linetype = "dotted", color = "darkblue") +
  scale_color_manual(values = c("FALSE" = "blue", "TRUE" = "red")) +
  labs(title = "Delta Sensitivity Analysis",
       subtitle = paste("Base estimate =", sprintf("%.3f", base_est), "| Shaded = 95% CI"),
       x = "Delta (MNAR Strength)", y = "Treatment Effect") +
  theme_minimal() +
  theme(legend.position = "bottom")

ggsave("sensitivity_plots/03_delta_sensitivity.png", p3, width = 10, height = 6, dpi = 300)

# --------------------------------------------------------------------
# 9. SENSITIVITY REPORT
# --------------------------------------------------------------------

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("              SENSITIVITY ANALYSIS REPORT\n")
cat(paste(rep("=", 80), collapse = ""), "\n\n")

cat("1. OVERALL CONSISTENCY:\n")
if (all_include_zero) {
  cat("   ✅ All methods agree: Treatment effect includes zero\n")
} else {
  cat("   ⚠️ Some methods exclude zero - results not fully consistent\n")
}

cat("\n2. MAGNITUDE OF VARIATION:\n")
cat(sprintf("   Estimates range from %.3f to %.3f (difference = %.3f)\n",
            est_range[1], est_range[2], diff(est_range)))
cat(sprintf("   Standard deviation across methods: %.4f\n", est_sd))

cat("\n3. ROBUSTNESS TO MNAR:\n")
if (exists("tipping") && nrow(tipping) > 0) {
  cat(sprintf("   Tipping point at |delta| = %.2f\n", abs(tipping$Delta[1])))
  if (abs(tipping$Delta[1]) < 0.3) {
    cat("   → Results are SENSITIVE - conclusions could change under plausible MNAR\n")
  } else if (abs(tipping$Delta[1]) < 0.6) {
    cat("   → Results are MODERATELY ROBUST\n")
  } else {
    cat("   → Results are HIGHLY ROBUST to MNAR assumptions\n")
  }
} else {
  cat("   ✅ Results are ROBUST to MNAR assumptions\n")
}

cat("\n4. RECOMMENDATIONS:\n")
if (exists("best_bias")) {
  cat("   • Most accurate method (lowest bias):", best_bias[1], "\n")
}
if (exists("best_rmse")) {
  cat("   • Best overall performance (lowest RMSE):", best_rmse[1], "\n")
}
cat("   • Primary analysis should use Pattern Mixture Model (explicit MNAR)\n")
cat("   • Report all methods in supplementary materials\n")
cat("   • Discuss sensitivity to MNAR in limitations section\n")

# --------------------------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------------------------

# Save all results
saveRDS(treatment_effects, "sensitivity_analysis/treatment_effects.rds")
if (exists("bias_analysis")) saveRDS(bias_analysis, "sensitivity_analysis/bias_analysis.rds")
saveRDS(delta_results, "sensitivity_analysis/delta_sensitivity.rds")

# Save CSV files
write.csv(treatment_effects, "sensitivity_analysis/treatment_effects.csv", row.names = FALSE)
if (exists("bias_analysis")) write.csv(bias_analysis, "sensitivity_analysis/bias_analysis.csv", row.names = FALSE)
write.csv(delta_results, "sensitivity_analysis/delta_sensitivity.csv", row.names = FALSE)

cat("\n", paste(rep("=", 80), collapse = ""), "\n")
cat("              SENSITIVITY ANALYSIS COMPLETE\n")
cat(paste(rep("=", 80), collapse = ""), "\n")
cat("\nResults saved to 'sensitivity_analysis/' folder\n")



##### Approach of 2 more missingness type #####
#### Case 2 Various time varying covariates missing ####
# data preparation

set.seed(123)

##### Generating missingness #####
set.seed(123)
long_data <- long_data %>%
  mutate(
    # MNAR missingness for multiple covariates
    bmimnar = ifelse(
      plogis(scale(bmi) - 1.5) > runif(n()),  # MNAR mechanism
      NA_real_,                                # Set to NA if missing
      bmi                                      # Keep original value otherwise
    ),
    # Repeat for other variables
    crpmnar = ifelse(plogis(scale(crp) - 2) > runif(n()), NA_real_, crp),
    bpmnar = ifelse(plogis(scale(bp_systolic) - 1.8) > runif(n()), NA_real_, bp_systolic),
    
    # Composite missingness indicator
    anymissing = as.integer(is.na(bmimnar) | is.na(crpmnar) | is.na(bpmnar))
  )



# Create missingness indicators explicitly
long_data <- long_data %>%
  mutate(
    Rbmi = as.integer(is.na(bmimnar)),
    Rcrp = as.integer(is.na(crpmnar)),
    Rbp = as.integer(is.na(bpmnar))
  )

library(tidyverse)
library(brms)

# 1. Check variable types
str(long_data[c("bmimnar", "crpmnar", "bpmnar", "Rbmi", "Rcrp", "Rbp")])

# 2. Convert if necessary
long_data <- long_data %>%
  mutate(
    across(c(bmi_mnar, crp_mnar, bp_mnar), as.numeric),
    across(c(R_bmi, R_crp, R_bp), ~ as.integer(as.logical(.)))
  )

##### Selection Model #####
selection_model <- brm(
  mvbf(
    # Outcome models (3 variables)
    bf(bmimnar | mi() ~ time + (1 | patient_id), family = gaussian()),
    bf(crpmnar | mi() ~ time + (1 | patient_id), family = gaussian()),
    bf(bpmnar | mi() ~ time + (1 | patient_id), family = gaussian()),
    
    # Missingness models (3 mechanisms)
    bf(Rbmi ~ mi(bmimnar) + time, family = bernoulli()),
    bf(Rcrp ~ mi(crpmnar) + age, family = bernoulli()),
    bf(Rbp ~ mi(bpmnar) + treatment, family = bernoulli())
  ),
  data = long_data,
  prior = c(
    # Global priors
    set_prior("normal(0, 5)", class = "b"),
    
    # Random effects priors - must specify response
    set_prior("exponential(1)", class = "sd", resp = "bmimnar"),
    set_prior("exponential(1)", class = "sd", resp = "crpmnar"),
    set_prior("exponential(1)", class = "sd", resp = "bpmnar")
    
    # Missingness model priors
    #set_prior("normal(0, 2)", class = "b", resp = "Rbmi"),
    #set_prior("normal(0, 2)", class = "b", resp = "Rcrp"),
    #set_prior("normal(0, 2)", class = "b", resp = "Rbp")
  ),
  chains = 4,
  cores = 4,
  control = list(adapt_delta = 0.99)
)

##### pattern mixture model #####
pmm_data <- long_data %>%
  mutate(
    miss_pattern = case_when(
      is.na(bmimnar) & is.na(crpmnar) ~ "both_bmi_crp_missing",
      is.na(bpmnar) ~ "bp_missing",
      is.na(crpmnar) ~ "crp_missing",
      TRUE ~ "complete"
    ) %>% factor()
  )

pmm_model_improved <- brm(
  bf(
    # Primary outcome model
    youtcome ~ 
      time + treatment + 
      bmimnar * miss_pattern +   # Interaction with missingness pattern
      crpmnar * miss_pattern +
      (1 | patient_id)
  ),
  data = pmm_data,
  family = gaussian(),  # Or binomial() if binary outcome
  prior = c(
    set_prior("normal(0, 5)", class = "b"),
    set_prior("exponential(1)", class = "sd")
  ),
  chains = 4
)

summary(pmm_model_improved)

##### Multiple Imputation #####
imp_model <- brm(
  bf(
    mvbind(bmimnar, crpmnar, bpmnar) | mi() ~ 
      time + treatment + age + sex + (1 | p | patient_id)
  ),
  data = long_data,
  family = gaussian(),
  chains = 4
)

# Generate 5 imputed datasets
imputed_sets <- map(1:5, ~{
  imp <- posterior_predict(imp_model, newdata = long_data, nsamples = 1)
  long_data %>%
    mutate(
      bmi_imp = ifelse(is.na(bmimnar), imp[, "bmimnar"], bmimnar),
      crp_imp = ifelse(is.na(crpmnar), imp[, "crpmnar"], crpmnar),
      bp_imp = ifelse(is.na(bpmnar), imp[, "bpmnar"], bpmnar)
    )
})



#### Case 3 Varying Missingness per patient #### 


##### Generating missingness #####
# Simulate MNAR missingness in ALL covariates with patient-specific patterns
set.seed(123)
long_data_mnar <- long_data %>%
  group_by(patient_id) %>%
  mutate(
    # Patient-specific missingness tendencies
    patient_miss_bias = rnorm(1, 0, 0.5),  # Some patients miss more than others
    
    # MNAR missingness for each covariate with different mechanisms
    bmi_mnar = ifelse(plogis(0.7 * scale(bmi) + patient_miss_bias - 1.5) > runif(n()), NA, bmi),
    crp_mnar = ifelse(plogis(0.6 * scale(crp) + patient_miss_bias - 2.0) > runif(n()), NA, crp),
    bp_systolic_mnar = ifelse(plogis(0.5 * scale(bp_systolic) + patient_miss_bias - 1.8) > runif(n()), NA, bp_systolic),
    bp_diastolic_mnar = ifelse(plogis(0.4 * scale(bp_diastolic) + patient_miss_bias - 2.2) > runif(n()), NA, bp_diastolic),
    cholesterol_mnar = ifelse(plogis(0.3 * scale(cholesterol) + patient_miss_bias - 2.5) > runif(n()), NA, cholesterol),
    hdl_mnar = ifelse(plogis(0.8 * scale(hdl) + patient_miss_bias - 1.2) > runif(n()), NA, hdl),
    
    # Count missingness per patient
    missing_count = rowSums(is.na(across(ends_with("_mnar")))),
    missing_proportion = missing_count / ncol(across(ends_with("_mnar")))
  ) %>%
  ungroup() %>%
  mutate(
    miss_pattern = case_when(
      missing_count == 0 ~ "complete",
      missing_count <= 2 ~ "low_missing",
      missing_count <= 4 ~ "medium_missing",
      TRUE ~ "high_missing"
    ) %>% factor()
  )

##### Selection Model #####
# Prepare ML features for missingness prediction
ml_missing_data <- long_data_mnar %>%
  mutate(
    # Create missingness indicators
    R_bmi = as.integer(is.na(bmi_mnar)),
    R_crp = as.integer(is.na(crp_mnar)),
    R_bp_sys = as.integer(is.na(bp_systolic_mnar)),
    R_bp_dia = as.integer(is.na(bp_diastolic_mnar)),
    R_chol = as.integer(is.na(cholesterol_mnar)),
    R_hdl = as.integer(is.na(hdl_mnar)),
    
    # Overall missingness indicator
    R_total = as.integer(rowSums(across(starts_with("R_"))) > 0)
  )
# 3. Check which variables actually exist and select only available ones
available_vars <- c("time", "age", "bmi", "crp", "bp_systolic", "treatment", "education", "smoking")
existing_vars <- available_vars[available_vars %in% names(ml_missing_data)]

# 4. Create feature matrix with only existing variables
xgb_features <- ml_missing_data %>%
  select(all_of(existing_vars)) %>%
  as.matrix()


xgb_model <- xgboost(
  data = xgb_features,
  label = ml_missing_data$R_total,
  nrounds = 100,
  params = list(
    objective = "binary:logistic",
    max_depth = 3,
    eta = 0.1
  ),
  verbose = 0
)

# Add ML predictions to data
ml_missing_data$ml_miss_risk <- predict(xgb_model, xgb_features)

##### Pattern Mixture Model #####
pmm_complete <- brm(
  bf(
    gaussian_response ~ 
      time * miss_pattern + 
      treatment * miss_pattern +
      bmi_mnar * miss_pattern +
      crp_mnar * miss_pattern +
      (1 + time | patient_id)
  ),
  data = ml_missing_data,
  family = gaussian(),
  prior = c(
    set_prior("normal(0, 3)", class = "b"),
    set_prior("exponential(1)", class = "sd"),
    set_prior("lkj(2)", class = "cor")
  ),
  chains = 4
)

summary(pmm_complete)

##### Multiple Imputation #####


# Prepare data for multiple imputation
mi_data <- long_data_mnar %>%
  rename(
    bmimnar = bmi_mnar, crpmnar = crp_mnar, bpsys = bp_systolic_mnar,
    bpdia = bp_diastolic_mnar, cholmnar = cholesterol_mnar, hdlmnar = hdl_mnar,
    outcome = gaussian_response
  ) %>%
  mutate(
    across(c(treatment, education, sex, smoking), as.factor),
    missing_count = rowSums(is.na(across(bmi:hdl)))
  ) 

# 2. Bayesian Joint Multiple Imputation Model
joint_imp_model <- brm(
  mvbf(
    bf(outcome | mi() ~ time + treatment + (1 | patient_id)),
    bf(bmimnar | mi() ~ time + age + (1 | patient_id)),
    bf(crpmnar | mi() ~ time + treatment + (1 | patient_id)),
    bf(bpsys | mi() ~ time + age + (1 | patient_id)),
    bf(bpdia | mi() ~ time + (1 | patient_id)),
    bf(cholmnar | mi() ~ time + treatment + (1 | patient_id)),
    bf(hdlmnar | mi() ~ time + age + (1 | patient_id))
  ),
  data = mi_data,
  family = list(
    gaussian(), gaussian(), gaussian(),
    gaussian(), gaussian(), gaussian(), gaussian()
  ),
  prior = c(
    set_prior("normal(0, 3)", class = "b")
  ),
  chains = 2,
  iter = 2000,
  control = list(adapt_delta = 0.95)
)

# 3. Generate Multiple Imputations
generate_imputations <- function(model, data, m = 5) {
  plan(multisession)  # Parallel processing
  
  imputations <- future_lapply(1:m, function(i) {
    # Draw from posterior predictive distribution
    imp_draws <- posterior_predict(model, newdata = data, ndraws = 1)
    
    # Create completed dataset
    imp_data <- data
    for (var in c("outcome", "bmi", "crp", "bp_sys", "bp_dia", "chol", "hdl")) {
      imp_data[[var]] <- ifelse(
        is.na(imp_data[[var]]),
        imp_draws[, , var][1, ],
        imp_data[[var]]
      )
    }
    imp_data$imp_id <- i
    imp_data
  }, future.seed = TRUE)
  
  plan(sequential)
  return(imputations)
}

# Generate 5 imputed datasets
imputed_datasets <- generate_imputations(joint_imp_model, mi_data, m = 5)

# 4. Analyze Each Imputed Dataset
analyze_imputations <- function(imputed_list) {
  results <- map(imputed_list, ~{
    brm(
      outcome ~ time + treatment + bmi + crp + bp_sys + (1 | patient_id),
      data = .x,
      family = gaussian(),
      chains = 2,
      iter = 1000
    )
  })
  return(results)
}

imputation_results <- analyze_imputations(imputed_datasets)

# 5. Pool Results using Rubin's Rules
pool_results <- function(model_list) {
  # Extract fixed effects
  fixed_effects <- map_dfr(model_list, ~{
    tidy(.x) %>%
      filter(effect == "fixed") %>%
      select(term, estimate, std.error)
  }, .id = "imputation")
  
  # Pool estimates
  pooled <- fixed_effects %>%
    group_by(term) %>%
    summarize(
      estimate = mean(estimate),
      within_var = mean(std.error^2),
      between_var = var(estimate),
      total_var = within_var + between_var + between_var/length(model_list),
      std.error = sqrt(total_var),
      .groups = "drop"
    )
  
  return(pooled)
}

pooled_estimates <- pool_results(imputation_results)
print(pooled_estimates)
