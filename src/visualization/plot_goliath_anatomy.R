# ==============================================================================
# The Anatomy of Goliath
# Project: Airbnb Bayes vs. DL
# ==============================================================================

dir.create("output/figures", showWarnings = FALSE)

# --- 1. ACTUAL VS PREDICTED SCATTER PLOT ---
cat("[INFO] Generating Goliath Scatter Plot...\n")
test_data <- read.csv("data/processed/test_stockholm.csv", stringsAsFactors = FALSE)
pytorch_preds <- read.csv("output/tables/pytorch_predictions.csv", stringsAsFactors = FALSE)
test_merged <- merge(test_data, pytorch_preds, by = "id")

true_price <- test_merged$price_clean
pred_price <- test_merged$dnn_pred_sek

pdf("output/figures/fig5_goliath_scatter.pdf", width = 7, height = 7)
par(family = "serif", mar = c(5, 5, 4, 2) + 0.1)

plot(true_price, pred_price, 
     main = "Goliath Point Predictions vs. Ground Truth",
     xlab = "True Price (SEK) [Log Scale]", 
     ylab = "Predicted Price (SEK) [Log Scale]",
     pch = 16, col = rgb(0.8, 0.2, 0.2, 0.4), cex = 0.8,
     log = "xy", xlim = c(200, 15000), ylim = c(200, 15000))

abline(a = 0, b = 1, col = "black", lwd = 2, lty = 2)
grid(equilogs = FALSE)
dev.off()

# --- 2. ENTITY EMBEDDINGS PCA (THE WOW-FACTOR) ---
cat("[INFO] Generating Embedding PCA Plot...\n")
pca_data <- read.csv("output/tables/goliath_pca_embeddings.csv", stringsAsFactors = FALSE)

pdf("output/figures/fig6_goliath_embeddings.pdf", width = 10, height = 8)
par(family = "serif", mar = c(5, 5, 4, 2) + 0.1)

# Piirretään tyhjä pohja ja lisätään nimet pisteiden tilalle
plot(pca_data$PCA1, pca_data$PCA2, type = "n",
     main = "Latent Space: 2D PCA Projection of Neighborhood Embeddings",
     xlab = "Principal Component 1", ylab = "Principal Component 2")

# Lisätään hienovaraiset gridit
abline(h = 0, v = 0, col = "lightgray", lty = 2)

# Piirretään alueiden nimet. Ne alueet, jotka ovat tässä kartassa lähekkäin, 
# ovat neuroverkon mielestä "sukulaisia" hintarakenteeltaan!
text(pca_data$PCA1, pca_data$PCA2, labels = pca_data$neighborhood, 
     cex = 0.8, col = "darkred", font = 2)

dev.off()
cat("[SUCCESS] Goliath anatomy figures saved to output/figures/.\n")