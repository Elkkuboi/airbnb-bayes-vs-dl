# ==============================================================================
# The Anatomy of David (Bayes Model)
# Project: Airbnb Bayes vs. DL
# Description:
#   1. Generates MCMC Diagnostics Table.
#   2. Plots Posterior Predictive Checks (PPC).
#   3. Plots Marginal Effects (Density with 95% CI).
#   4. Plots the Caterpillar Plot (Spatial Shrinkage).
# ==============================================================================

library(rstan)

# SETUP PATHS & DIRECTORIES
dir.create("output/figures", showWarnings = FALSE, recursive = TRUE)
dir.create("output/tables", showWarnings = FALSE, recursive = TRUE)

# LOAD DATA & MODEL
cat("[INFO] Loading model, data, and lookup tables...\n")
bayes_fit <- readRDS("output/models/bayes_fit.rds")
group_lookup <- readRDS("output/models/neighborhood_lookup.rds")
train_data <- read.csv("data/processed/train_stockholm.csv", stringsAsFactors = FALSE)

# ==============================================================================
# MCMC DIAGNOSTICS TABLE
# ==============================================================================
cat("Generating MCMC Diagnostics Table...\n")

pars_to_show <- c("mu_pop", "beta_cap", "beta_rating", "sigma")
fit_summary <- summary(bayes_fit, pars = pars_to_show)$summary

# Rakennetaan puhdas, tieteellinen taulukko
diag_table <- data.frame(
  Parameter = c("Global Intercept", "Effect of Capacity", "Effect of Rating", "Residual Error"),
  Symbol = c("mu_pop", "beta_cap", "beta_rating", "sigma"),
  Mean = round(fit_summary[, "mean"], 3),
  CI_2.5 = round(fit_summary[, "2.5%"], 3),
  CI_97.5 = round(fit_summary[, "97.5%"], 3),
  n_eff = round(fit_summary[, "n_eff"], 0),
  Rhat = round(fit_summary[, "Rhat"], 3)
)

write.csv(diag_table, "output/tables/bayes_mcmc_diagnostics.csv", row.names = FALSE)
print(diag_table)
cat("[SUCCESS] Diagnostics table saved.\n\n")

# ==============================================================================
# POSTERIOR PREDICTIVE CHECK (PPC)
# ==============================================================================
cat("Generating Posterior Predictive Check (PPC) plot...\n")
pdf("output/figures/fig1_bayes_ppc.pdf", width = 8, height = 6)
par(family = "serif", mar = c(5, 5, 4, 2) + 0.1)

y_true <- train_data$log_price
y_rep <- extract(bayes_fit, pars = "y_rep")$y_rep

# Pick 100 points at random
set.seed(42)
sample_idx <- sample(1:nrow(y_rep), 100)

plot(density(y_true), main = "Posterior Predictive Check (PPC)",
     xlab = "Log-Price", ylab = "Density",
     lwd = 3, col = "black", ylim = c(0, 0.8), xlim = range(y_true))

# Draw generated data
for (i in sample_idx) {
  lines(density(y_rep[i, ]), col = rgb(0.2, 0.5, 0.8, 0.1), lwd = 1)
}
# real data
lines(density(y_true), lwd = 3, col = "black")

legend("topright", legend = c("Observed Data (y)", "Simulated Data (y_rep)"),
       col = c("black", rgb(0.2, 0.5, 0.8, 0.5)), lwd = c(3, 2), bty = "n")

dev.off()

# ==============================================================================
# MARGINAL EFFECTS (DENSITY PLOTS)
# ==============================================================================
cat("Generating Marginal Effects plot...\n")
pdf("output/figures/fig2_bayes_marginal_effects.pdf", width = 10, height = 5)
par(mfrow = c(1, 2), family = "serif", mar = c(5, 4, 4, 2) + 0.1)

beta_cap <- extract(bayes_fit, pars = "beta_cap")$beta_cap
beta_rating <- extract(bayes_fit, pars = "beta_rating")$beta_rating

# Capacity
d_cap <- density(beta_cap)
plot(d_cap, main = "Marginal Effect: Capacity", xlab = expression(beta["capacity"]),
     ylab = "Posterior Density", col = "darkblue", lwd = 2)
polygon(d_cap, col = rgb(0, 0, 0.5, 0.2), border = NA)
ci_cap <- quantile(beta_cap, probs = c(0.025, 0.975))
abline(v = ci_cap, col = "black", lty = 3, lwd = 2)
abline(v = mean(beta_cap), col = "red", lty = 1, lwd = 2)

# Rating
d_rating <- density(beta_rating)
plot(d_rating, main = "Marginal Effect: Quality Rating", xlab = expression(beta["rating"]),
     ylab = "Posterior Density", col = "darkgreen", lwd = 2)
polygon(d_rating, col = rgb(0, 0.5, 0, 0.2), border = NA)
ci_rating <- quantile(beta_rating, probs = c(0.025, 0.975))
abline(v = ci_rating, col = "black", lty = 3, lwd = 2)
abline(v = mean(beta_rating), col = "red", lty = 1, lwd = 2)

dev.off()

# ==============================================================================
# THE CATERPILLAR PLOT IN SEK
# ==============================================================================
cat("Generating Caterpillar Plot...\n")
pdf("output/figures/fig3_bayes_caterpillar.pdf", width = 8, height = 10)
par(family = "serif", mar = c(5, 12, 4, 2) + 0.1)

alpha <- extract(bayes_fit, pars = "alpha")$alpha
alpha_sek <- exp(alpha) # Convert back to actual Swedish Crowns

alpha_means <- colMeans(alpha_sek)
alpha_ci <- apply(alpha_sek, 2, quantile, probs = c(0.025, 0.975))

# Order by mean price
order_idx <- order(alpha_means)
sorted_means <- alpha_means[order_idx]
sorted_ci <- alpha_ci[, order_idx]
sorted_names <- group_lookup[order_idx]

J <- length(group_lookup)
plot(sorted_means, 1:J, type = "n",
     xlim = range(sorted_ci), ylim = c(1, J),
     main = "Neighborhood Baseline Prices (SEK)",
     xlab = "Estimated Base Price with 95% Credible Intervals", 
     ylab = "", yaxt = "n")

abline(h = 1:J, col = rgb(0.8, 0.8, 0.8, 0.5), lty = "dotted")
segments(x0 = sorted_ci[1, ], y0 = 1:J, x1 = sorted_ci[2, ], y1 = 1:J, col = "darkblue", lwd = 2)
points(sorted_means, 1:J, pch = 16, col = "red", cex = 1.2)
axis(2, at = 1:J, labels = sorted_names, las = 2, cex.axis = 0.9)

# Global mean line
mu_pop_sek <- exp(mean(extract(bayes_fit, pars = "mu_pop")$mu_pop))
abline(v = mu_pop_sek, col = "black", lty = 2, lwd = 2)

dev.off()


cat("[INFO] Generating Traceplots (MCMC Convergence)...\n")
pdf("output/figures/fig4_bayes_traceplots.pdf", width = 10, height = 6)
trace_p <- traceplot(bayes_fit, pars = c("mu_pop", "tau", "beta_cap", "beta_rating", "sigma"), 
                     inc_warmup = TRUE, alpha = 0.7)
print(trace_p)
dev.off()
cat("[SUCCESS] Traceplots saved to output/figures/fig4_bayes_traceplots.pdf\n")

cat("[SUCCESS] All Bayesian figures saved to output/figures/.\n")

