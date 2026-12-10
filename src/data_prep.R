# ==============================================================================
# DATA PREPARATION SCRIPT
# Project: Airbnb Bayes vs. DL
# Author: Elias Ervamaa
# Description: 
#   1. Loads raw Airbnb data.
#   2. Cleans prices and filters outliers.
#   3. Performs Log-transformations.
#   4. Executes Stratified Train/Test Split (80/20).
#   5. Imputes missing values using Train parameters only.
#   6. Saves processed files for modeling.
# ==============================================================================

# CONFIGURATION & SETUP
set.seed(42)

# File paths
PATH_RAW   <- "data/raw/listings.csv"
PATH_TRAIN <- "data/processed/train_stockholm.csv"
PATH_TEST  <- "data/processed/test_stockholm.csv"
PATH_STATS <- "data/processed/scaling_params.rds"
PATH_LOOKUP      <- "output/models/neighborhood_lookup.rds"
PATH_SCALING     <- "output/models/rating_scaling_params.rds"

#LOAD & CLEAN RAW DATA
raw_data <- read.csv(PATH_RAW, stringsAsFactors = FALSE)

# Select columns of interest
cols_to_keep <- c("id", "neighbourhood_cleansed", "accommodates", 
                  "price", "review_scores_rating", "room_type",
                  "latitude", "longitude")
df <- raw_data[, cols_to_keep]

cat(sprintf("[INFO] Raw important rows: %d\n", nrow(df)))



# FILTERING
# Clean Price Column (Remove '$' and ',')
df$price_clean <- as.numeric(gsub("[$,]", "", df$price))

# Filter: 
# 1. Valid prices (0 < price < 50000)
# 2. Accommodates > 0
# 3. Only Valid Neighborhoods (n >= 2 for splitting)
df <- df[!is.na(df$price_clean) & df$price_clean > 0 & df$price_clean < 50000, ]
df <- df[df$accommodates > 0, ]

# Count per neighborhood
hood_counts <- table(df$neighbourhood_cleansed)
valid_hoods <- names(hood_counts[hood_counts >= 2])
df <- df[df$neighbourhood_cleansed %in% valid_hoods, ]

cat(sprintf("[INFO] Cleaned rows: %d (Outliers & rare hoods removed)\n", nrow(df)))



# TRANSFORMATIONS
# Log-transform right-skewed variables
# We use log(x) for price and log(x + 0.1) for accommodates to handle edge cases safely
df$log_price <- log(df$price_clean)
df$log_accommodates <- log(df$accommodates) # Assuming accomodates is never 0 due to filter


# TRAIN-TEST SPLIT
# Split indices by neighborhood
indices_by_hood <- split(seq_len(nrow(df)), df$neighbourhood_cleansed)

# Function to sample 80% indices from a vector
get_train_indices <- function(indices) {
  n <- length(indices)
  size <- floor(0.8 * n)
  if (size == 0) return(indices[1]) # Keep at least 1 if extremely small
  sample(indices, size = size)
}

# Apply sampling to each group
train_idx_list <- lapply(indices_by_hood, get_train_indices)
train_rows <- unlist(train_idx_list)

# Create Datasets
train_data <- df[train_rows, ]
test_data  <- df[-train_rows, ]

# Validate split
cat(sprintf("[INFO] Train rows: %d | Test rows: %d\n", nrow(train_data), nrow(test_data)))




# IMPUTATION
# Calculate median rating only from Training data
median_rating <- median(train_data$review_scores_rating, na.rm = TRUE)

# Apply to Train
train_data$rating_filled <- ifelse(is.na(train_data$review_scores_rating), 
                                   median_rating, 
                                   train_data$review_scores_rating)

# Apply to Test (Using Train median!)
test_data$rating_filled <- ifelse(is.na(test_data$review_scores_rating), 
                                  median_rating, 
                                  test_data$review_scores_rating)

# EMBEDDING NEIGHBOURHOODS
group_lookup <- sort(unique(train_data$neighbourhood_cleansed))
train_data$group_id <- as.integer(factor(train_data$neighbourhood_cleansed, levels = group_lookup))
test_data$group_id  <- as.integer(factor(test_data$neighbourhood_cleansed, levels = group_lookup))
# Pytorch
train_data$group_idx_pytorch <- train_data$group_id - 1
test_data$group_idx_pytorch  <- test_data$group_id - 1

# normalized rating
rating_mean <- mean(train_data$rating_filled)
rating_sd   <- sd(train_data$rating_filled)
train_data$rating_scaled <- (train_data$rating_filled - rating_mean) / rating_sd
test_data$rating_scaled <- (test_data$rating_filled - rating_mean) / rating_sd

# Save scaling parameters so we can apply the EXACT same transformation to the test set
scaling_params <- list(mean = rating_mean, sd = rating_sd)
saveRDS(scaling_params, PATH_SCALING)
saveRDS(group_lookup, PATH_LOOKUP)

# SAVE OUTPUTS
cat("[INFO] Saving processed datasets...\n")

# We save the cleaned columns plus transformations
cols_final <- c("id", "neighbourhood_cleansed", "room_type",
                "price_clean", "log_price", 
                "accommodates", "log_accommodates",
                "review_scores_rating", "rating_filled",
                "group_id", "group_idx_pytorch",
                "rating_scaled", "latitude", "longitude")

write.csv(train_data[, cols_final], PATH_TRAIN, row.names = FALSE)
write.csv(test_data[, cols_final], PATH_TEST, row.names = FALSE)

# Save scaling parameters for later use (e.g. for creating new predictions)
saveRDS(list(median_rating = median_rating), PATH_STATS)

cat("[SUCCESS] Data preparation complete.\n")
cat(sprintf("   -> Train: %s\n", PATH_TRAIN))
cat(sprintf("   -> Test:  %s\n", PATH_TEST))