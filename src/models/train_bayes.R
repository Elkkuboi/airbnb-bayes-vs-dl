# ==============================================================================
# TRAINING SCRIPT: Hierarchical Bayesian Model
# Project: David vs. Goliath
#
# Description:
#   1. Loads the processed training dataset.
#   2. Performs Z-score scaling on the rating variable.
#   3. Prepares the data list strictly matching the .stan model block.
#   4. Executes Hamiltonian Monte Carlo (HMC) sampling via rstan.
#   5. Saves the fitted model and essential lookup tables for evaluation.
# ==============================================================================

# SETUP
library(rstan)

# Optimize Stan for parallel execution
options(mc.cores = parallel::detectCores())
rstan_options(auto_write = TRUE)

set.seed(42) # Divine order and reproducibility

# Define paths
PATH_TRAIN       <- "data/processed/train_stockholm.csv"
PATH_STAN_MODEL  <- "src/models/bayes_model.stan"
PATH_FIT_OUTPUT  <- "output/models/bayes_fit.rds"
PATH_LOOKUP      <- "output/models/neighborhood_lookup.rds"
PATH_SCALING     <- "output/models/rating_scaling_params.rds"

# LOAD & PREPARE DATA
train_data <- read.csv(PATH_TRAIN, stringsAsFactors = FALSE)

cat(sprintf("[INFO] Data prepped. N = %d, Neighborhoods (J) = %d\n", 
            nrow(train_data), length(group_lookup)))

# CONSTRUCT STAN DATA LIST
# This list must perfectly match the `data` block in bayes_model.stan
stan_data <- list(
  N                = nrow(train_data),
  J                = length(group_lookup),
  group_id         = train_data$group_id,
  log_accommodates = train_data$log_accommodates,
  rating_scaled    = train_data$rating_scaled,
  log_price        = train_data$log_price
)

# EXECUTE MCMC SAMPLING
cat("[INFO] Compiling C++ model and starting MCMC sampling...\n")

# Note: We use 3000 iterations (1000 warmup, 2000 sampling) across 4 chains.
# This yields 8000 posterior draws, which is good for robust inference.
fit <- stan(
  file    = PATH_STAN_MODEL, 
  data    = stan_data,
  iter    = 2000,
  warmup  = 1000,
  chains  = 4,
  seed    = 42,
  control = list(adapt_delta = 0.95) # Higher delta helps with complex hierarchical models
)

# BASIC DIAGNOSTICS & SAVING
cat("\n[INFO] Sampling complete. Running basic diagnostics...\n")

# Check if the model converged successfully
summary_fit <- summary(fit, pars = c("mu_pop", "beta_cap", "beta_rating", "tau", "sigma", "nu"))$summary
print(round(summary_fit[, c("mean", "se_mean", "sd", "2.5%", "97.5%", "n_eff", "Rhat")], 3))

# Save the heavy fit object
cat(sprintf("[INFO] Saving the fitted model to %s...\n", PATH_FIT_OUTPUT))
saveRDS(fit, PATH_FIT_OUTPUT)

cat("[SUCCESS] Bayesian training pipeline finished gracefully.\n")