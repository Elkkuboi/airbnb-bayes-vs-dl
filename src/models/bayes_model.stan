// =============================================================================
// STAN MODEL: Hierarchical Linear Regression with Student-t Likelihood
// Project: David vs. Goliath (Bayes vs. Deep Learning)
// 
// Description:
// Models log_price using log_accommodates and standardized review ratings.
// Employs a hierarchical structure (varying intercepts) for neighborhoods.
// Uses a non-centered parameterization for efficient MCMC sampling in 
// sparse data regimes. A Student-t likelihood is used to robustly handle outliers.
// =============================================================================

data {
  int<lower=1> N;                               // Total number of observations
  int<lower=1> J;                               // Number of neighborhoods
  array[N] int<lower=1, upper=J> group_id;      // Neighborhood mapping for each observation
  
  vector[N] log_accommodates;                   // Predictor 1: Log capacity
  vector[N] rating_scaled;                      // Predictor 2: Standardized rating
  vector[N] log_price;                          // Target: Log price
}

parameters {
  // Population-level parameters (Global effects)
  real mu_pop;                                  // Global intercept (average log-price)
  real beta_cap;                                // Global slope for log_accommodates
  real beta_rating;                             // Global slope for rating
  
  // Group-level variance parameter
  real<lower=0> tau;                            // Variation between neighborhoods (shrinkage parameter)
  
  // Raw group-level parameters (Non-centered formulation)
  // z_alpha follows Standard Normal. It represents the deviation of each 
  // neighborhood from the global mean, scaled by tau.
  vector[J] z_alpha;                            
  
  // Likelihood parameters (Student-t)
  real<lower=0> sigma;                          // Scale of the residuals (error term)
  real<lower=1> nu;                             // Degrees of freedom (controls tail thickness)
}

transformed parameters {
  // Recovering the actual neighborhood intercepts (Centered form)
  // alpha_j = mu_pop + tau * z_alpha_j
  vector[J] alpha;
  alpha = mu_pop + z_alpha * tau;
}

model {
  // PRIORS
  // Weakly informative priors based on domain knowledge of log-prices
  mu_pop ~ normal(7, 2);                        // Global mean prior (exp(7) ~ 1100 SEK)
  beta_cap ~ normal(0, 1);                      // Slope prior for capacity
  beta_rating ~ normal(0, 1);                   // Slope prior for rating
  
  tau ~ exponential(1);                         // Prior for between-group variance
  sigma ~ exponential(1);                       // Prior for within-group variance (residuals)
  nu ~ gamma(2, 0.1);                           // Prior for Student-t degrees of freedom (allows heavy tails)
  
  z_alpha ~ std_normal();                       // Standard normal prior for non-centered deviations
  
  // LIKELIHOOD
  // Vectorized computation of the linear predictor
  vector[N] mu;
  mu = alpha[group_id] + beta_cap * log_accommodates + beta_rating * rating_scaled;
  
  // Robust Student-t observation model
  log_price ~ student_t(nu, mu, sigma);
}


generated quantities {
  // POSTERIOR PREDICTIVE CHECKS & MODEL EVALUATION
  // These are critical for scientific validation (LOO-CV and PPC)
  
  vector[N] log_lik;                            // Log-likelihood for WAIC / LOO-CV
  vector[N] y_rep;                              // Simulated data from the posterior
  
  for (i in 1:N) {
    // Recompute mu for the current observation
    real mu_i = alpha[group_id[i]] + beta_cap * log_accommodates[i] + beta_rating * rating_scaled[i];
    
    // 1. Calculate pointwise log-likelihood
    log_lik[i] = student_t_lpdf(log_price[i] | nu, mu_i, sigma);
    
    // 2. Generate new predictions (y_rep) using the current posterior draw
    // rng = random number generator
    y_rep[i] = student_t_rng(nu, mu_i, sigma);
  }
}
