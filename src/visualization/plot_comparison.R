# ==============================================================================
# The Final Battle
# Project: Airbnb Bayes vs. DL
# Description:
#   1. Computes Bayesian point estimates for the test set.
#   2. Calculates Global MAE and RMSE in actual SEK.
#   3. Generates "The Killer Chart" (Error vs. Neighborhood Sample Size).
#   4. Compares residual distributions to expose extreme errors.
# ==============================================================================

library(rstan)

dir.create("output/figures", showWarnings = FALSE)
dir.create("output/tables", showWarnings = FALSE)

cat("Loading datasets and models...\n")
train_data <- read.csv("data/processed/train_stockholm.csv", stringsAsFactors = FALSE)
test_data <- read.csv("data/processed/test_stockholm.csv", stringsAsFactors = FALSE)
pytorch_preds <- read.csv("output/tables/pytorch_predictions.csv", stringsAsFactors = FALSE)
bayes_fit <- readRDS("output/models/bayes_fit.rds")

# CALCULATE BAYESIAN PREDICTIONS FOR TEST SET
cat("Computing Bayesian predictions for the test set...\n")
alpha_post <- extract(bayes_fit, pars="alpha")$alpha
alpha_mean <- colMeans(alpha_post)
beta_cap_mean <- mean(extract(bayes_fit, pars="beta_cap")$beta_cap)
beta_rating_mean <- mean(extract(bayes_fit, pars="beta_rating")$beta_rating)

# merge Pytorch results
test_merged <- merge(test_data, pytorch_preds, by="id")

# pricing
bayes_log_pred <- alpha_mean[test_merged$group_id] + 
  (beta_cap_mean * test_merged$log_accommodates) + 
  (beta_rating_mean * test_merged$rating_scaled)

sigma_post <- extract(bayes_fit, pars="sigma")$sigma
sigma_mean <- mean(sigma_post)
test_merged$bayes_pred_sek <- exp(bayes_log_pred + 0.5 * sigma_mean^2)
test_merged$true_price_sek <- test_merged$price_clean

# GLOBAL SCORECARD (MAE & RMSE)

calc_mae <- function(true, pred) mean(abs(true - pred))
calc_rmse <- function(true, pred) sqrt(mean((true - pred)^2))

global_results <- data.frame(
  Metric = c("MAE (SEK)", "RMSE (SEK)"),
  Bayes_HBM = c(calc_mae(test_merged$true_price_sek, test_merged$bayes_pred_sek),
                calc_rmse(test_merged$true_price_sek, test_merged$bayes_pred_sek)),
  PyTorch_DNN = c(calc_mae(test_merged$true_price_sek, test_merged$dnn_pred_sek),
                  calc_rmse(test_merged$true_price_sek, test_merged$dnn_pred_sek))
)

# round and save
global_results$Bayes_HBM <- round(global_results$Bayes_HBM, 2)
global_results$PyTorch_DNN <- round(global_results$PyTorch_DNN, 2)
write.csv(global_results, "output/tables/global_performance.csv", row.names = FALSE)
print(global_results)

# THE KILLER CHART

# N
train_counts <- table(train_data$group_id)
count_df <- data.frame(group_id = as.integer(names(train_counts)),
                       train_n = as.integer(train_counts))

test_merged <- merge(test_merged, count_df, by="group_id", all.x=TRUE)

# divide data into baskets
breaks <- c(0, 100, 200, 300, Inf)
labels <- c("< 100", "100-200", "200-300", "> 300")
test_merged$size_bin <- cut(test_merged$train_n, breaks=breaks, labels=labels)

# MAE per basket
binned_error <- aggregate(
  cbind(abs(true_price_sek - bayes_pred_sek), abs(true_price_sek - dnn_pred_sek)) ~ size_bin, 
  data = test_merged, FUN = mean
)
colnames(binned_error) <- c("Sample_Size", "Bayes_MAE", "DNN_MAE")

pdf("output/figures/fig7_killer_chart.pdf", width = 8, height = 6)
par(family = "serif", mar = c(5, 5, 4, 2) + 0.1)

# draw The Killer Chart
plot(1:4, binned_error$DNN_MAE, type="b", col="darkred", lwd=3, pch=17, cex=1.5,
     xaxt="n", ylim=c(min(binned_error[,-1]) * 0.9, max(binned_error[,-1]) * 1.1),
     main="MAE vs. Neighborhood Sample Size",
     xlab="Number of Observations in Training Data (Per Neighborhood)",
     ylab="Mean Absolute Error (SEK)")

lines(1:4, binned_error$Bayes_MAE, type="b", col="darkblue", lwd=3, pch=16, cex=1.5)
axis(1, at=1:4, labels=labels)

grid(nx = NA, ny = NULL, col = "lightgray", lty = "dotted", lwd = 1.5)
legend("topright", legend=c("PyTorch (DNN)", "Bayes (HBM)"), 
       col=c("darkred", "darkblue"), lwd=3, pch=c(17, 16), bty="n", cex=1.1)
dev.off()




# ==============================================================================
# RESIDUAL ANALYSIS (Density Plot of Errors)
# ==============================================================================
cat("[INFO] Generating Residual Density Plot...\n")

bayes_res <- test_merged$true_price_sek - test_merged$bayes_pred_sek
dnn_res <- test_merged$true_price_sek - test_merged$dnn_pred_sek

pdf("output/figures/fig8_residual_density.pdf", width = 8, height = 6)
par(family = "serif", mar = c(5, 5, 4, 2) + 0.1)

# count densities
d_bayes <- density(bayes_res, na.rm=TRUE)
d_dnn <- density(dnn_res, na.rm=TRUE)

x_limit <- max(abs(quantile(c(bayes_res, dnn_res), probs=c(0.05, 0.95), na.rm=TRUE)))

plot(d_dnn, main = "Density of Prediction Errors (True - Predicted)",
     xlab = "Prediction Error in SEK (Negative = Overpriced, Positive = Underpriced)",
     ylab = "Density (Frequency of Error)",
     col = "darkred", lwd = 3,
     xlim = c(-x_limit * 1.5, x_limit * 1.5), 
     ylim = c(0, max(c(d_bayes$y, d_dnn$y)) * 1.1),
     zero.line = FALSE)

polygon(d_dnn, col = rgb(0.8, 0.2, 0.2, 0.3), border = NA)

lines(d_bayes, col = "darkblue", lwd = 3)
polygon(d_bayes, col = rgb(0.1, 0.3, 0.6, 0.3), border = NA)

abline(v = 0, col = "black", lwd = 2, lty = 2)

legend("topleft", legend = c("PyTorch (DNN)", "Bayes (HBM)"),
       fill = c(rgb(0.8, 0.2, 0.2, 0.4), rgb(0.1, 0.3, 0.6, 0.4)),
       border = c("darkred", "darkblue"), bty = "n", cex = 1.1)

dev.off()

cat("[SUCCESS] All comparative analysis completed! Check output/figures/ and output/tables/.\n")