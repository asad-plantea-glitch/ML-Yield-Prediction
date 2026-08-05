################################################################################
# Yield Prediction Using Machine Learning
# Models: Random Forest (RF) and Support Vector Machine (SVM)
################################################################################

# ------------------------------------------------------------------------------
# 1. Load required packages
# ------------------------------------------------------------------------------
required_packages <- c(
  "readr", "readxl", "dplyr", "caret", "ranger",
  "e1071", "ggplot2", "tidyr", "patchwork"
)

missing_packages <- required_packages[
  !sapply(required_packages, requireNamespace, quietly = TRUE)
]

if (length(missing_packages) > 0) {
  install.packages(missing_packages)
}

invisible(lapply(required_packages, library, character.only = TRUE))

# ------------------------------------------------------------------------------
# 2. Project directories
# ------------------------------------------------------------------------------
# The script is designed to run from the repository root:
# Yield-Prediction-ML/
#
# If using RStudio, set the working directory to the repository root before
# running this script.

project_dir <- getwd()
data_dir    <- file.path(project_dir, "data")
output_dir  <- file.path(project_dir, "outputs")

if (!dir.exists(output_dir)) {
  dir.create(output_dir, recursive = TRUE)
}

# ------------------------------------------------------------------------------
# 3. Load and merge data
# ------------------------------------------------------------------------------
traits_file <- file.path(data_dir, "Phenotypic_traits.csv")
yield_file  <- file.path(data_dir, "Yield.xlsx")

if (!file.exists(traits_file)) {
  stop("Missing file: ", traits_file)
}

if (!file.exists(yield_file)) {
  stop("Missing file: ", yield_file)
}

traits <- readr::read_csv(traits_file, show_col_types = FALSE)
pheno  <- readxl::read_excel(yield_file)

if (!"Genotype" %in% names(traits) || !"Genotype" %in% names(pheno)) {
  stop("Both input files must contain a column named 'Genotype'.")
}

if (!"Yield" %in% names(pheno)) {
  stop("Yield.xlsx must contain a column named 'Yield'.")
}

all_data <- dplyr::left_join(pheno, traits, by = "Genotype")

# Remove rows with missing response values
all_data <- all_data %>%
  filter(!is.na(Yield))

# Keep Genotype for data integrity, but exclude it from model predictors
model_data <- all_data %>%
  select(-Genotype)

# ------------------------------------------------------------------------------
# 4. Create yield classes for classification
# ------------------------------------------------------------------------------
low_cutoff  <- quantile(model_data$Yield, 0.33, na.rm = TRUE)
high_cutoff <- quantile(model_data$Yield, 0.66, na.rm = TRUE)

model_data <- model_data %>%
  mutate(
    Yield_Class = case_when(
      Yield >= high_cutoff ~ "High",
      Yield <= low_cutoff  ~ "Low",
      TRUE                 ~ "Medium"
    ),
    Yield_Class = factor(Yield_Class, levels = c("Low", "Medium", "High"))
  )

# ------------------------------------------------------------------------------
# 5. Cross-validation setup
# ------------------------------------------------------------------------------
set.seed(123)

train_control <- caret::trainControl(
  method = "cv",
  number = 10,
  savePredictions = "final"
)

# ------------------------------------------------------------------------------
# 6. Regression models
# ------------------------------------------------------------------------------
rf_model <- caret::train(
  Yield ~ . - Yield_Class,
  data = model_data,
  method = "ranger",
  trControl = train_control,
  tuneLength = 5,
  importance = "permutation"
)

svm_model <- caret::train(
  Yield ~ . - Yield_Class,
  data = model_data,
  method = "svmRadial",
  trControl = train_control,
  tuneLength = 5,
  preProcess = c("center", "scale")
)

# ------------------------------------------------------------------------------
# 7. Classification models
# ------------------------------------------------------------------------------
rf_class <- caret::train(
  Yield_Class ~ . - Yield,
  data = model_data,
  method = "ranger",
  trControl = train_control,
  tuneLength = 5
)

svm_class <- caret::train(
  Yield_Class ~ . - Yield,
  data = model_data,
  method = "svmRadial",
  trControl = train_control,
  tuneLength = 5,
  preProcess = c("center", "scale")
)

# ------------------------------------------------------------------------------
# 8. Helper function: obtain predictions for the best tuning parameters
# ------------------------------------------------------------------------------
get_best_predictions <- function(model) {

  pred <- model$pred
  best_tune <- model$bestTune

  for (parameter in names(best_tune)) {
    pred <- pred[pred[[parameter]] == best_tune[[parameter]], , drop = FALSE]
  }

  pred
}

# ------------------------------------------------------------------------------
# 9. Regression performance plots
# ------------------------------------------------------------------------------
plot_regression <- function(model, name, point_color) {

  pred <- get_best_predictions(model)

  obs  <- pred$obs
  yhat <- pred$pred

  r2 <- cor(obs, yhat, use = "complete.obs")^2
  rmse <- sqrt(mean((obs - yhat)^2, na.rm = TRUE))
  mae <- mean(abs(obs - yhat), na.rm = TRUE)

  plot_data <- data.frame(
    Observed = obs,
    Predicted = yhat
  )

  p <- ggplot(plot_data, aes(Observed, Predicted)) +
    geom_point(color = point_color, size = 2.5, alpha = 0.8) +
    geom_abline(
      slope = 1,
      intercept = 0,
      linetype = "dashed"
    ) +
    geom_smooth(
      method = "lm",
      se = FALSE,
      color = "black"
    ) +
    annotate(
      "text",
      x = min(obs, na.rm = TRUE),
      y = max(yhat, na.rm = TRUE),
      label = paste0(
        "R² = ", round(r2, 3),
        "\nRMSE = ", round(rmse, 3),
        "\nMAE = ", round(mae, 3)
      ),
      hjust = 0,
      vjust = 1,
      size = 3.8
    ) +
    labs(
      title = paste(name, "Observed vs Predicted"),
      x = "Observed Yield",
      y = "Predicted Yield"
    ) +
    theme_minimal(base_size = 14)

  ggsave(
    filename = file.path(output_dir, paste0(name, "_Regression.png")),
    plot = p,
    width = 6,
    height = 5,
    dpi = 600,
    bg = "white"
  )

  p
}

p_rf_reg  <- plot_regression(rf_model, "RF", "forestgreen")
p_svm_reg <- plot_regression(svm_model, "SVM", "firebrick")

# ------------------------------------------------------------------------------
# 10. Cross-validation performance
# ------------------------------------------------------------------------------
cv_data <- bind_rows(
  rf_model$resample %>% mutate(Model = "RF"),
  svm_model$resample %>% mutate(Model = "SVM")
)

cv_long <- cv_data %>%
  pivot_longer(
    cols = c(Rsquared, RMSE),
    names_to = "Metric",
    values_to = "Value"
  )

p_cv <- ggplot(cv_long, aes(Model, Value, fill = Model)) +
  geom_boxplot(alpha = 0.85) +
  facet_wrap(~ Metric, scales = "free") +
  labs(title = "10-fold Cross-Validation Performance") +
  theme_minimal(base_size = 14)

ggsave(
  filename = file.path(output_dir, "CV_Boxplot.png"),
  plot = p_cv,
  width = 8,
  height = 6,
  dpi = 600,
  bg = "white"
)

# ------------------------------------------------------------------------------
# 11. Confusion matrices
# ------------------------------------------------------------------------------
plot_confusion_matrix <- function(model, name, fill_color) {

  pred <- predict(model, newdata = model_data)

  cm <- caret::confusionMatrix(
    data = pred,
    reference = model_data$Yield_Class
  )

  cm_df <- as.data.frame(cm$table)

  p <- ggplot(cm_df, aes(Prediction, Reference, fill = Freq)) +
    geom_tile(color = "white") +
    geom_text(aes(label = Freq), size = 4) +
    scale_fill_gradient(low = "white", high = fill_color) +
    labs(
      title = paste(name, "Confusion Matrix"),
      x = "Predicted Class",
      y = "Observed Class"
    ) +
    theme_minimal(base_size = 14)

  ggsave(
    filename = file.path(output_dir, paste0(name, "_Confusion.png")),
    plot = p,
    width = 5,
    height = 4,
    dpi = 600,
    bg = "white"
  )

  p
}

p_rf_cm  <- plot_confusion_matrix(rf_class, "RF", "forestgreen")
p_svm_cm <- plot_confusion_matrix(svm_class, "SVM", "firebrick")

# ------------------------------------------------------------------------------
# 12. Random Forest feature importance
# ------------------------------------------------------------------------------
rf_importance <- varImp(rf_model)$importance

rf_df <- data.frame(
  Feature = rownames(rf_importance),
  Importance = rf_importance$Overall
) %>%
  arrange(desc(Importance)) %>%
  slice_head(n = 15)

p_rf_imp <- ggplot(
  rf_df,
  aes(x = reorder(Feature, Importance), y = Importance)
) +
  geom_col(fill = "forestgreen") +
  coord_flip() +
  labs(
    title = "Random Forest Feature Importance",
    x = "Traits",
    y = "Importance"
  ) +
  theme_minimal(base_size = 14)

ggsave(
  filename = file.path(output_dir, "RF_Feature_Importance.png"),
  plot = p_rf_imp,
  width = 6,
  height = 5,
  dpi = 600,
  bg = "white"
)

# ------------------------------------------------------------------------------
# 13. SVM feature importance
# ------------------------------------------------------------------------------
# SVM does not provide the same direct variable-importance measure as RF.
# Therefore, absolute Pearson correlation with Yield is used here as a
# correlation-based supplementary ranking rather than model-derived SVM
# importance.

feature_data <- model_data %>%
  select(-Yield, -Yield_Class)

numeric_features <- feature_data %>%
  select(where(is.numeric))

cor_vals <- sapply(
  numeric_features,
  function(x) cor(x, model_data$Yield, use = "complete.obs")
)

svm_df <- data.frame(
  Feature = names(cor_vals),
  Importance = abs(cor_vals)
) %>%
  arrange(desc(Importance)) %>%
  slice_head(n = 15)

p_svm_imp <- ggplot(
  svm_df,
  aes(x = reorder(Feature, Importance), y = Importance)
) +
  geom_col(fill = "firebrick") +
  coord_flip() +
  labs(
    title = "SVM Feature Ranking",
    x = "Traits",
    y = "|Correlation with Yield|"
  ) +
  theme_minimal(base_size = 14)

ggsave(
  filename = file.path(output_dir, "SVM_Feature_Importance.png"),
  plot = p_svm_imp,
  width = 6,
  height = 5,
  dpi = 600,
  bg = "white"
)


# ------------------------------------------------------------------------------
# 14. Save model summaries
# ------------------------------------------------------------------------------
capture.output(
  summary(rf_model),
  file = file.path(output_dir, "RF_Model_Summary.txt")
)

capture.output(
  summary(svm_model),
  file = file.path(output_dir, "SVM_Model_Summary.txt")
)

capture.output(
  summary(rf_class),
  file = file.path(output_dir, "RF_Classification_Summary.txt")
)

capture.output(
  summary(svm_class),
  file = file.path(output_dir, "SVM_Classification_Summary.txt")
)

cat("\nAnalysis completed successfully.\n")
cat("Results saved in:", output_dir, "\n")
