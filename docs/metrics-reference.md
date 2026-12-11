# Metric reference

LONO 2.2.0 ships **1000** metrics.

## Classification (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `accuracy` | labels | higher | TP + TN over N |
| `balanced_accuracy` | labels | higher | mean per-class recall |
| `balanced_error_rate` | labels | lower | 1 - balanced accuracy |
| `class_imbalance_ratio` | labels | higher | largest class / smallest class |
| `cohens_kappa` | labels | higher | (Po - Pe) / (1 - Pe) |
| `diagnostic_odds_ratio` | labels | higher | TP x TN / (FP x FN) |
| `dice_macro` | labels | higher | macro Dice |
| `dice_micro` | labels | higher | micro Dice |
| `dice_score` | labels | higher | 2TP / (2TP + FP + FN) |
| `dice_weighted` | labels | higher | weighted Dice |
| `dominance` | labels | higher | recall - false positive rate |
| `error_rate` | labels | lower | 1 - accuracy |
| `f1_class_0` | labels | higher | F1 of class 0 |
| `f1_macro` | labels | higher | macro F1 |
| `f1_majority_class` | labels | higher | F1 of the most populated class |
| `f1_micro` | labels | higher | micro F1 |
| `f1_minority_class` | labels | higher | F1 of the least populated class |
| `f1_score` | labels | higher | 2PR / (P + R) |
| `f1_weighted` | labels | higher | weighted F1 |
| `false_discovery_rate` | labels | lower | FP / (FP + TP) |
| `false_negative_rate` | labels | lower | FN / (FN + TP) |
| `false_negative_rate_macro` | labels | lower | macro false negative rate |
| `false_negative_rate_micro` | labels | lower | micro false negative rate |
| `false_negative_rate_weighted` | labels | lower | weighted false negative rate |
| `false_omission_rate` | labels | lower | FN / (FN + TN) |
| `false_positive_rate` | labels | lower | FP / (FP + TN) |
| `false_positive_rate_macro` | labels | lower | macro false positive rate |
| `false_positive_rate_micro` | labels | lower | micro false positive rate |
| `false_positive_rate_weighted` | labels | lower | weighted false positive rate |
| `fbeta_0_25` | labels | higher | F-beta, beta = 0.25 |
| `fbeta_0_5` | labels | higher | F-beta, beta = 0.5 |
| `fbeta_0_5_macro` | labels | higher | macro F-beta with beta=0.5 |
| `fbeta_0_5_micro` | labels | higher | micro F-beta with beta=0.5 |
| `fbeta_0_5_weighted` | labels | higher | weighted F-beta with beta=0.5 |
| `fbeta_1_5` | labels | higher | F-beta, beta = 1.5 |
| `fbeta_2` | labels | higher | F-beta, beta = 2 |
| `fbeta_2_0_macro` | labels | higher | macro F-beta with beta=2.0 |
| `fbeta_2_0_micro` | labels | higher | micro F-beta with beta=2.0 |
| `fbeta_2_0_weighted` | labels | higher | weighted F-beta with beta=2.0 |
| `fbeta_3` | labels | higher | F-beta, beta = 3 |
| `fbeta_4` | labels | higher | F-beta, beta = 4 |
| `fowlkes_mallows_index` | labels | higher | TP / sqrt((TP+FP)(TP+FN)) |
| `geometric_mean_score` | labels | higher | geometric mean of per-class recall |
| `hamming_loss` | labels | lower | fraction of differing labels |
| `hamming_score` | labels | higher | 1 - Hamming loss |
| `index_balanced_accuracy` | labels | higher | (1 + a(TPR-TNR)) TPR TNR |
| `informedness` | labels | higher | recall + specificity - 1 |
| `jaccard_macro` | labels | higher | macro Jaccard |
| `jaccard_micro` | labels | higher | micro Jaccard |
| `jaccard_score` | labels | higher | TP / (TP + FP + FN) |
| `jaccard_weighted` | labels | higher | weighted Jaccard |
| `markedness` | labels | higher | precision + NPV - 1 |
| `matthews_corrcoef` | labels | higher | correlation of truth and prediction |
| `multilabel_f1_macro` | multilabel | higher | macro F1 over labels |
| `multilabel_f1_micro` | multilabel | higher | micro F1 over labels |
| `multilabel_f1_samples` | multilabel | higher | per-sample F1 over labels |
| `multilabel_f1_weighted` | multilabel | higher | support-weighted F1 over labels |
| `multilabel_hamming_loss` | multilabel | lower | fraction of differing indicator cells |
| `multilabel_jaccard_micro` | multilabel | higher | micro Jaccard over labels |
| `multilabel_precision_macro` | multilabel | higher | macro precision over labels |
| `multilabel_precision_micro` | multilabel | higher | micro precision over labels |
| `multilabel_precision_samples` | multilabel | higher | per-sample precision over labels |
| `multilabel_precision_weighted` | multilabel | higher | support-weighted precision over labels |
| `multilabel_recall_macro` | multilabel | higher | macro recall over labels |
| `multilabel_recall_micro` | multilabel | higher | micro recall over labels |
| `multilabel_recall_samples` | multilabel | higher | per-sample recall over labels |
| `multilabel_recall_weighted` | multilabel | higher | support-weighted recall over labels |
| `multilabel_zero_one_loss` | multilabel | lower | 1 - subset accuracy |
| `negative_likelihood_ratio` | labels | higher | false negative rate / specificity |
| `negative_predictive_value` | labels | higher | TN / (TN + FN) |
| `npv_class_0` | labels | higher | negative predictive value of class 0 |
| `npv_macro` | labels | higher | macro negative predictive value |
| `npv_micro` | labels | higher | micro negative predictive value |
| `npv_weighted` | labels | higher | weighted negative predictive value |
| `positive_likelihood_ratio` | labels | higher | recall / false positive rate |
| `precision` | labels | higher | PP / (PP + FP) on the positive class |
| `precision_class_0` | labels | higher | precision of class 0 |
| `precision_macro` | labels | higher | macro precision |
| `precision_majority_class` | labels | higher | precision of the most populated class |
| `precision_micro` | labels | higher | micro precision |
| `precision_minority_class` | labels | higher | precision of the least populated class |
| `precision_weighted` | labels | higher | weighted precision |
| `prediction_bias` | labels | higher | predicted positives over N |
| `prevalence` | labels | higher | actual positives over N |
| `recall` | labels | higher | TP / (TP + FN) on the positive class |
| `recall_class_0` | labels | higher | recall of class 0 |
| `recall_macro` | labels | higher | macro recall |
| `recall_majority_class` | labels | higher | recall of the most populated class |
| `recall_micro` | labels | higher | micro recall |
| `recall_minority_class` | labels | higher | recall of the least populated class |
| `recall_weighted` | labels | higher | weighted recall |
| `specificity` | labels | higher | TN / (TN + FP) |
| `specificity_class_0` | labels | higher | specificity of class 0 |
| `specificity_macro` | labels | higher | macro specificity |
| `specificity_micro` | labels | higher | micro specificity |
| `specificity_weighted` | labels | higher | weighted specificity |
| `subset_accuracy` | multilabel | higher | fraction of exactly matching label sets |
| `threat_score` | labels | higher | TP / (TP + FP + FN) |
| `youden_j` | labels | higher | recall + specificity - 1 |
| `zero_one_loss` | labels | lower | fraction of imperfect samples |

## Regression (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `adjusted_r2` | continuous | higher | R2 adjusted for the number of features |
| `arctan_loss` | continuous | lower | arctan loss, c = 1 |
| `cauchy_loss` | continuous | lower | Cauchy loss, c = 1 |
| `coefficient_of_variation_rmse` | continuous | lower | RMSE / mean(y) |
| `concordance_correlation_coefficient` | continuous | higher | Lin's concordance correlation |
| `durbin_watson` | continuous | higher | Durbin-Watson autocorrelation statistic |
| `epsilon_insensitive` | continuous | lower | epsilon-insensitive loss, eps = 0.1 |
| `epsilon_insensitive_0_01` | continuous | lower | epsilon-insensitive loss with epsilon=0.01 |
| `epsilon_insensitive_0_05` | continuous | lower | epsilon-insensitive loss with epsilon=0.05 |
| `epsilon_insensitive_0_2` | continuous | lower | epsilon-insensitive loss with epsilon=0.2 |
| `epsilon_insensitive_0_5` | continuous | lower | epsilon-insensitive loss with epsilon=0.5 |
| `excess_kurtosis_residuals` | continuous | lower | raw excess kurtosis of residuals |
| `explained_variance_score` | continuous | higher | 1 - Var(residual) / Var(y) |
| `fair_loss` | continuous | lower | fair loss, c = 1 |
| `gamma_deviance` | continuous | lower | Gamma deviance |
| `huber_loss` | continuous | lower | Huber loss, delta = 1 |
| `huber_loss_delta_0_25` | continuous | lower | Huber loss with delta=0.25 |
| `huber_loss_delta_0_5` | continuous | lower | Huber loss with delta=0.5 |
| `huber_loss_delta_10_0` | continuous | lower | Huber loss with delta=10.0 |
| `huber_loss_delta_2_0` | continuous | lower | Huber loss with delta=2.0 |
| `huber_loss_delta_5_0` | continuous | lower | Huber loss with delta=5.0 |
| `jarque_bera_statistic` | continuous | lower | Jarque-Bera normality statistic |
| `kurtosis_residuals` | continuous | lower | excess kurtosis of residuals |
| `log_cosh_loss` | continuous | lower | log(cosh(y - yhat)) |
| `mae` | continuous | lower | mean |y - yhat| |
| `mae_over_iqr` | continuous | lower | MAE / IQR(y) |
| `mae_over_range` | continuous | lower | MAE / range(y) |
| `mae_weighted_by_actual` | continuous | lower | |y|-weighted MAE |
| `mape` | continuous | lower | mean |y - yhat| / |y| |
| `mape_weighted_by_actual` | continuous | lower | |y|-weighted MAPE |
| `mase` | continuous | lower | MAE / naive scale |
| `max_error` | continuous | lower | largest absolute residual |
| `mean_absolute_deviation` | continuous | higher | mean |y - mean(y)| |
| `mean_absolute_error_relative_to_mean` | continuous | lower | MAE / mean |y| |
| `mean_absolute_log_error` | continuous | lower | mean |log(yhat) - log(y)| |
| `mean_bias_error` | continuous | lower | mean(yhat - y) |
| `mean_lp_loss_p1_5` | continuous | lower | L1.5 norm of the residuals: (mean |y - yhat|^p)^(1/p) |
| `mean_lp_loss_p3_0` | continuous | lower | L3.0 norm of the residuals: (mean |y - yhat|^p)^(1/p) |
| `mean_lp_loss_p4_0` | continuous | lower | L4.0 norm of the residuals: (mean |y - yhat|^p)^(1/p) |
| `mean_lp_loss_p5_0` | continuous | lower | L5.0 norm of the residuals: (mean |y - yhat|^p)^(1/p) |
| `mean_lp_loss_p6_0` | continuous | lower | L6.0 norm of the residuals: (mean |y - yhat|^p)^(1/p) |
| `mean_lp_loss_p8_0` | continuous | lower | L8.0 norm of the residuals: (mean |y - yhat|^p)^(1/p) |
| `mean_relative_error` | continuous | lower | mean (yhat - y) / y |
| `mean_squared_error_relative_to_variance` | continuous | lower | MSE / Var(y) |
| `median_absolute_deviation` | continuous | higher | median |y - median(y)| |
| `median_absolute_error` | continuous | lower | median |y - yhat| |
| `median_absolute_error_relative_to_median` | continuous | lower | MdAE / median |y| |
| `median_ae_over_iqr` | continuous | lower | MdAE / IQR(y) |
| `median_ape` | continuous | lower | median |y - yhat| / |y| |
| `median_bias_error` | continuous | lower | median(yhat - y) |
| `median_relative_error` | continuous | lower | median (yhat - y) / y |
| `mse` | continuous | lower | mean (y - yhat)^2 |
| `mse_weighted_by_actual` | continuous | lower | |y|-weighted MSE |
| `msle` | continuous | lower | mean squared log error |
| `mspe` | continuous | lower | mean squared percentage error |
| `normalized_mae_mean` | continuous | lower | MAE / mean |y| |
| `normalized_rmse_range` | continuous | lower | RMSE / range(y) |
| `normalized_rmse_std` | continuous | lower | RMSE / std(y) |
| `pinball_loss_q0_05` | continuous | lower | pinball loss at quantile 0.05 |
| `pinball_loss_q0_1` | continuous | lower | pinball loss at quantile 0.1 |
| `pinball_loss_q0_25` | continuous | lower | pinball loss at quantile 0.25 |
| `pinball_loss_q0_5` | continuous | lower | pinball loss at quantile 0.5 |
| `pinball_loss_q0_75` | continuous | lower | pinball loss at quantile 0.75 |
| `pinball_loss_q0_9` | continuous | lower | pinball loss at quantile 0.9 |
| `pinball_loss_q0_95` | continuous | lower | pinball loss at quantile 0.95 |
| `poisson_deviance` | continuous | lower | Poisson deviance |
| `pseudo_huber_loss` | continuous | lower | pseudo-Huber loss, delta = 1 |
| `r2_log` | continuous | higher | R2 computed on log1p values |
| `r2_ranks` | continuous | higher | squared Spearman correlation |
| `r2_score` | continuous | higher | 1 - SSE / SST |
| `r2_sqrt` | continuous | higher | R2 computed on square roots |
| `r2_uncentered` | continuous | higher | 1 - SSE / sum(y^2) |
| `r2_weighted_by_actual` | continuous | higher | |y|-weighted R2 |
| `relative_absolute_error` | continuous | lower | SAE / sum |y - mean(y)| |
| `relative_squared_error` | continuous | lower | SSE / SST |
| `residual_autocorrelation_lag1` | continuous | lower | residual autocorrelation at lag 1 |
| `residual_autocorrelation_lag2` | continuous | lower | residual autocorrelation at lag 2 |
| `residual_standard_error` | continuous | lower | sqrt(SSE / (n - p - 1)) |
| `residual_sum_of_squares` | continuous | lower | sum of squared residuals |
| `rmse` | continuous | lower | sqrt of MSE |
| `rmse_over_iqr` | continuous | lower | RMSE / IQR(y) |
| `rmse_weighted_by_actual` | continuous | lower | |y|-weighted RMSE |
| `rmsle` | continuous | lower | root mean squared log error |
| `rmspe` | continuous | lower | root mean squared percentage error |
| `rmsse` | continuous | lower | RMSE / naive RMS scale |
| `shapiro_francia_statistic` | continuous | higher | Shapiro-Francia normality statistic |
| `skewness_residuals` | continuous | lower | adjusted Fisher-Pearson skewness of residuals |
| `smape` | continuous | lower | mean 2|y - yhat| / (|y| + |yhat|) |
| `smooth_l1_loss` | continuous | lower | smooth L1 loss, beta = 1 |
| `squared_epsilon_insensitive` | continuous | lower | squared epsilon-insensitive loss |
| `std_of_residuals` | continuous | lower | standard deviation of yhat - y |
| `total_sum_of_squares` | continuous | higher | sum of squared deviations from the mean |
| `tweedie_deviance` | continuous | lower | Tweedie deviance, power = 1.5 |
| `tweedie_deviance_p0_0` | continuous | lower | Tweedie deviance with power=0.0 |
| `tweedie_deviance_p0_5` | continuous | lower | Tweedie deviance with power=0.5 |
| `tweedie_deviance_p1_0` | continuous | lower | Tweedie deviance with power=1.0 |
| `tweedie_deviance_p2_5` | continuous | lower | Tweedie deviance with power=2.5 |
| `tweedie_deviance_p3_0` | continuous | lower | Tweedie deviance with power=3.0 |
| `variance_of_residuals` | continuous | lower | variance of yhat - y |
| `wape` | continuous | lower | sum |y - yhat| / sum |y| |

## Ranking (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `average_precision` | scores | higher | area under the precision-recall steps |
| `average_precision_at_1` | scores | higher | average precision truncated at 1 |
| `average_precision_at_10` | scores | higher | average precision truncated at 10 |
| `average_precision_at_100` | scores | higher | average precision truncated at 100 |
| `average_precision_at_10_percent` | scores | higher | average precision at the top 10% |
| `average_precision_at_20` | scores | higher | average precision truncated at 20 |
| `average_precision_at_3` | scores | higher | average precision truncated at 3 |
| `average_precision_at_5` | scores | higher | average precision truncated at 5 |
| `coverage_error` | multilabel | lower | average number of labels to retrieve for full recall |
| `dcg` | scores | higher | discounted cumulative gain over the full list |
| `dcg_at_10` | scores | higher | DCG in the top 10 |
| `dcg_at_20` | scores | higher | DCG in the top 20 |
| `dcg_at_5` | scores | higher | DCG in the top 5 |
| `err_at_1` | scores | higher | expected reciprocal rank within 1 |
| `err_at_10` | scores | higher | expected reciprocal rank within 10 |
| `err_at_10_percent` | scores | higher | expected reciprocal rank within the top 10% |
| `err_at_20` | scores | higher | expected reciprocal rank within 20 |
| `err_at_3` | scores | higher | expected reciprocal rank within 3 |
| `err_at_5` | scores | higher | expected reciprocal rank within 5 |
| `f1_at_1` | scores | higher | F1 in the top 1 |
| `f1_at_10` | scores | higher | F1 in the top 10 |
| `f1_at_10_percent` | scores | higher | F1 at the top 10% |
| `f1_at_20` | scores | higher | F1 in the top 20 |
| `f1_at_3` | scores | higher | F1 in the top 3 |
| `f1_at_5` | scores | higher | F1 in the top 5 |
| `f1_at_5_percent` | scores | higher | F1 at the top 5% |
| `gini_coefficient` | scores | higher | 2 x ROC AUC - 1 |
| `hit_rate_at_1` | scores | higher | 1 if a relevant item is in the top 1 |
| `hit_rate_at_10` | scores | higher | 1 if a relevant item is in the top 10 |
| `hit_rate_at_10_percent` | scores | higher | hit rate at the top 10% |
| `hit_rate_at_20` | scores | higher | 1 if a relevant item is in the top 20 |
| `hit_rate_at_3` | scores | higher | 1 if a relevant item is in the top 3 |
| `hit_rate_at_5` | scores | higher | 1 if a relevant item is in the top 5 |
| `ks_statistic` | scores | higher | max |TPR - FPR| |
| `label_ranking_average_precision` | multilabel | higher | mean average precision over label rankings |
| `label_ranking_loss` | multilabel | lower | fraction of incorrectly ordered label pairs |
| `lift_at_1` | scores | higher | precision in the top 1 divided by prevalence |
| `lift_at_10` | scores | higher | precision in the top 10 divided by prevalence |
| `lift_at_10_percent` | scores | higher | precision at the top 10% divided by prevalence |
| `lift_at_20` | scores | higher | precision in the top 20 divided by prevalence |
| `lift_at_3` | scores | higher | precision in the top 3 divided by prevalence |
| `lift_at_5` | scores | higher | precision in the top 5 divided by prevalence |
| `mean_reciprocal_rank` | scores | higher | reciprocal rank of the first relevant result |
| `mrr_at_1` | scores | higher | reciprocal rank of the first hit within 1 |
| `mrr_at_10` | scores | higher | reciprocal rank of the first hit within 10 |
| `mrr_at_10_percent` | scores | higher | reciprocal rank within the top 10% |
| `mrr_at_20` | scores | higher | reciprocal rank of the first hit within 20 |
| `mrr_at_3` | scores | higher | reciprocal rank of the first hit within 3 |
| `mrr_at_5` | scores | higher | reciprocal rank of the first hit within 5 |
| `ndcg` | scores | higher | normalised DCG over the full list |
| `ndcg_at_1` | scores | higher | NDCG in the top 1 (exponential gain) |
| `ndcg_at_10` | scores | higher | NDCG in the top 10 (exponential gain) |
| `ndcg_at_10_percent` | scores | higher | NDCG within the top 10% |
| `ndcg_at_20` | scores | higher | NDCG in the top 20 (exponential gain) |
| `ndcg_at_3` | scores | higher | NDCG in the top 3 (exponential gain) |
| `ndcg_at_5` | scores | higher | NDCG in the top 5 (exponential gain) |
| `ndcg_linear_at_1` | scores | higher | NDCG within 1 with linear gain |
| `ndcg_linear_at_10` | scores | higher | NDCG within 10 with linear gain |
| `ndcg_linear_at_20` | scores | higher | NDCG within 20 with linear gain |
| `ndcg_linear_at_3` | scores | higher | NDCG within 3 with linear gain |
| `ndcg_linear_at_5` | scores | higher | NDCG within 5 with linear gain |
| `partial_auc_fpr_10` | scores | higher | normalised partial AUC for FPR <= 0.10 |
| `partial_auc_fpr_20` | scores | higher | normalised partial AUC for FPR <= 0.20 |
| `pr_auc` | scores | higher | area under the precision-recall curve |
| `precision_at_1` | scores | higher | precision in the top 1 |
| `precision_at_10` | scores | higher | precision in the top 10 |
| `precision_at_100` | scores | higher | precision in the top 100 |
| `precision_at_10_percent` | scores | higher | precision at the top 10% |
| `precision_at_1_percent` | scores | higher | precision at the top 1% |
| `precision_at_20` | scores | higher | precision in the top 20 |
| `precision_at_3` | scores | higher | precision in the top 3 |
| `precision_at_5` | scores | higher | precision in the top 5 |
| `precision_at_5_percent` | scores | higher | precision at the top 5% |
| `precision_at_recall_50` | scores | higher | precision where recall reaches 50% |
| `precision_at_recall_80` | scores | higher | precision where recall reaches 80% |
| `precision_at_recall_90` | scores | higher | precision where recall reaches 90% |
| `r_precision` | scores | higher | precision at the number of relevant items |
| `rbp_at_1` | scores | higher | rank-biased precision (p=0.8) within 1 |
| `rbp_at_10` | scores | higher | rank-biased precision (p=0.8) within 10 |
| `rbp_at_20` | scores | higher | rank-biased precision (p=0.8) within 20 |
| `rbp_at_3` | scores | higher | rank-biased precision (p=0.8) within 3 |
| `rbp_at_5` | scores | higher | rank-biased precision (p=0.8) within 5 |
| `recall_at_1` | scores | higher | recall in the top 1 |
| `recall_at_10` | scores | higher | recall in the top 10 |
| `recall_at_100` | scores | higher | recall in the top 100 |
| `recall_at_10_percent` | scores | higher | recall at the top 10% |
| `recall_at_1_percent` | scores | higher | recall at the top 1% |
| `recall_at_20` | scores | higher | recall in the top 20 |
| `recall_at_3` | scores | higher | recall in the top 3 |
| `recall_at_5` | scores | higher | recall in the top 5 |
| `recall_at_5_percent` | scores | higher | recall at the top 5% |
| `recall_at_precision_50` | scores | higher | recall where precision reaches 50% |
| `recall_at_precision_80` | scores | higher | recall where precision reaches 80% |
| `recall_at_precision_90` | scores | higher | recall where precision reaches 90% |
| `reciprocal_rank` | scores | higher | 1 / rank of the first relevant result |
| `roc_auc` | scores | higher | area under the ROC curve |
| `top_10_accuracy` | proba | higher | true class in the top 10 scores |
| `top_2_accuracy` | proba | higher | true class in the top 2 scores |
| `top_3_accuracy` | proba | higher | true class in the top 3 scores |
| `top_5_accuracy` | proba | higher | true class in the top 5 scores |

## Probability (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `ace_10` | proba | higher | adaptive calibration error with 10 bins |
| `ace_15` | proba | higher | adaptive calibration error with 15 bins |
| `ace_20` | proba | higher | adaptive calibration error with 20 bins |
| `ace_25` | proba | higher | adaptive calibration error with 25 bins |
| `ace_5` | proba | higher | adaptive calibration error with 5 bins |
| `adaptive_ece_10` | proba | higher | adaptive calibration error with 10 frequency bins |
| `adaptive_ece_15` | proba | higher | adaptive calibration error with 15 frequency bins |
| `adaptive_ece_20` | proba | higher | adaptive calibration error with 20 frequency bins |
| `brier_binary` | proba | lower | mean squared probability error for the positive class |
| `brier_macro` | proba | lower | class-averaged squared probability error |
| `brier_reliability` | proba | lower | reliability term of the Brier decomposition |
| `brier_resolution` | proba | higher | resolution term of the Brier decomposition |
| `brier_score` | proba | lower | mean squared probability error over classes |
| `brier_skill_score` | proba | higher | 1 - Brier / Brier of the base rate |
| `brier_uncertainty` | proba | higher | uncertainty term of the Brier decomposition |
| `calibration_in_the_large` | proba | lower | |mean(p) - mean(y)| |
| `calibration_intercept` | proba | higher | intercept of y on logit(p), ideal 0 |
| `calibration_ratio` | proba | higher | mean(p) / mean(y), ideal 1 |
| `calibration_slope` | proba | higher | slope of y on logit(p), ideal 1 |
| `class_wise_brier_0` | proba | lower | one-vs-rest Brier score for class 0 |
| `class_wise_brier_1` | proba | lower | one-vs-rest Brier score for class 1 |
| `class_wise_brier_2` | proba | lower | one-vs-rest Brier score for class 2 |
| `class_wise_log_loss_0` | proba | lower | one-vs-rest log loss for class 0 |
| `class_wise_log_loss_1` | proba | lower | one-vs-rest log loss for class 1 |
| `class_wise_log_loss_2` | proba | lower | one-vs-rest log loss for class 2 |
| `conditional_entropy` | proba | higher | entropy of outcomes given confidence bins |
| `coverage_90` | intervals | higher | empirical coverage of a 90% interval |
| `crps_empirical` | samples | lower | CRPS from forecast samples |
| `crps_laplace` | distribution_real | lower | CRPS for a Laplace forecast |
| `crps_laplace_unit_scale` | distribution_real | lower | CRPS for a Laplace forecast with unit scale |
| `crps_normal` | distribution_real | lower | CRPS for a Normal forecast |
| `crps_normal_unit_scale` | distribution_real | lower | CRPS for a Normal forecast with unit scale |
| `discrimination_slope` | proba | higher | mean(p | y=1) - mean(p | y=0) |
| `ece_10` | proba | higher | expected calibration error with 10 bins |
| `ece_15` | proba | higher | expected calibration error with 15 bins |
| `ece_20` | proba | higher | expected calibration error with 20 bins |
| `ece_25` | proba | higher | expected calibration error with 25 bins |
| `ece_5` | proba | higher | expected calibration error with 5 bins |
| `focal_loss_gamma_0_5` | proba | lower | focal loss with gamma=0.5 |
| `focal_loss_gamma_1_0` | proba | lower | focal loss with gamma=1.0 |
| `focal_loss_gamma_2_0` | proba | lower | focal loss with gamma=2.0 |
| `focal_loss_gamma_3_0` | proba | lower | focal loss with gamma=3.0 |
| `focal_loss_gamma_5_0` | proba | lower | focal loss with gamma=5.0 |
| `hosmer_lemeshow_statistic` | proba | lower | Hosmer-Lemeshow goodness-of-fit statistic |
| `interval_score_90` | intervals | lower | interval score for a 90% prediction interval |
| `interval_width_90` | intervals | lower | mean width of the 90% interval |
| `ks_calibration` | proba | lower | maximum calibration-curve distance |
| `log_loss` | proba | lower | mean negative log likelihood of the true class |
| `log_loss_smoothed_0_01` | proba | lower | log loss with label smoothing 0.01 |
| `log_loss_smoothed_0_05` | proba | lower | log loss with label smoothing 0.05 |
| `log_loss_smoothed_0_1` | proba | lower | log loss with label smoothing 0.1 |
| `log_loss_smoothed_0_2` | proba | lower | log loss with label smoothing 0.2 |
| `log_score` | proba | higher | logarithmic score of the true class |
| `macro_log_loss` | proba | lower | class-averaged log loss |
| `margin` | proba | higher | mean gap between the top two probabilities |
| `max_confidence` | proba | higher | mean confidence of the most confident decile |
| `mce_10` | proba | lower | maximum calibration error with 10 bins |
| `mce_15` | proba | lower | maximum calibration error with 15 bins |
| `mce_20` | proba | lower | maximum calibration error with 20 bins |
| `mce_25` | proba | lower | maximum calibration error with 25 bins |
| `mce_5` | proba | lower | maximum calibration error with 5 bins |
| `mean_confidence` | proba | higher | mean maximum class probability |
| `mutual_information_prediction` | proba | higher | predictive entropy minus conditional entropy |
| `nll_beta` | distribution_unit | lower | negative log likelihood, Beta |
| `nll_cauchy` | distribution_real | lower | negative log likelihood, Cauchy |
| `nll_chi_square_3` | distribution_positive | lower | negative log likelihood, Chi-square with df=3 |
| `nll_exponential` | distribution_positive | lower | negative log likelihood, Exponential |
| `nll_gamma_1` | distribution_positive | lower | negative log likelihood, Gamma with shape=1 |
| `nll_gamma_2` | distribution_positive | lower | negative log likelihood, Gamma with shape=2 |
| `nll_gamma_5` | distribution_positive | lower | negative log likelihood, Gamma with shape=5 |
| `nll_gumbel` | distribution_real | lower | negative log likelihood, Gumbel |
| `nll_inverse_gaussian` | distribution_positive | lower | negative log likelihood, Inverse Gaussian |
| `nll_laplace` | distribution_real | lower | negative log likelihood, Laplace |
| `nll_logistic` | distribution_real | lower | negative log likelihood, Logistic |
| `nll_lognormal` | distribution_positive | lower | negative log likelihood, Log-Normal |
| `nll_negative_binomial` | distribution_count | lower | negative log likelihood, Negative Binomial |
| `nll_normal` | distribution_real | lower | negative log likelihood, Normal |
| `nll_poisson` | distribution_count | lower | negative log likelihood, Poisson |
| `nll_student_t_10` | distribution_real | lower | negative log likelihood, Student-t with df=10 |
| `nll_student_t_3` | distribution_real | lower | negative log likelihood, Student-t with df=3 |
| `nll_student_t_5` | distribution_real | lower | negative log likelihood, Student-t with df=5 |
| `nll_uniform` | intervals | lower | negative log likelihood, Uniform |
| `nll_weibull` | distribution_positive | lower | negative log likelihood, Weibull |
| `predictive_entropy` | proba | higher | mean entropy of the predicted distribution |
| `ranked_probability_score` | proba | lower | ranked probability score |
| `resolution_skill_score` | proba | higher | resolution / uncertainty |
| `rms_calibration_error_10` | proba | lower | RMS calibration error with 10 bins |
| `rms_calibration_error_15` | proba | lower | RMS calibration error with 15 bins |
| `rms_calibration_error_20` | proba | lower | RMS calibration error with 20 bins |
| `rms_calibration_error_25` | proba | lower | RMS calibration error with 25 bins |
| `rms_calibration_error_5` | proba | lower | RMS calibration error with 5 bins |
| `sharpness` | proba | higher | mean confidence of the forecast |
| `sharpness_std` | proba | higher | standard deviation of confidence |
| `spherical_score` | proba | higher | spherical scoring rule |
| `spiegelhalter_z` | proba | lower | absolute Spiegelhalter calibration z |
| `temperature_nll_0_5` | proba | lower | log loss after temperature scaling T=0.5 |
| `temperature_nll_1_5` | proba | lower | log loss after temperature scaling T=1.5 |
| `temperature_nll_2` | proba | lower | log loss after temperature scaling T=2 |
| `uncertainty_skill_score` | proba | higher | 1 - reliability / uncertainty |
| `zero_one_score` | proba | higher | accuracy of the most likely class |

## Statistics (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `autocorrelation_lag_1` | vectors | higher | autocorrelation at lag 1 |
| `autocorrelation_lag_10` | vectors | higher | autocorrelation at lag 10 |
| `autocorrelation_lag_2` | vectors | higher | autocorrelation at lag 2 |
| `autocorrelation_lag_3` | vectors | higher | autocorrelation at lag 3 |
| `autocorrelation_lag_4` | vectors | higher | autocorrelation at lag 4 |
| `autocorrelation_lag_5` | vectors | higher | autocorrelation at lag 5 |
| `autocorrelation_lag_6` | vectors | higher | autocorrelation at lag 6 |
| `autocorrelation_lag_7` | vectors | higher | autocorrelation at lag 7 |
| `autocorrelation_lag_8` | vectors | higher | autocorrelation at lag 8 |
| `autocorrelation_lag_9` | vectors | higher | autocorrelation at lag 9 |
| `biserial_correlation` | vectors | higher | biserial correlation with a median split |
| `bowley_skewness` | vectors | higher | (Q3 + Q1 - 2Q2) / (Q3 - Q1) |
| `chatterjee_xi` | vectors | higher | Chatterjee's rank correlation xi |
| `cliffs_delta` | vectors | higher | probability-of-superiority effect size |
| `coefficient_of_variation` | vectors | higher | sample std / mean |
| `cohens_d` | vectors | higher | standardised mean difference with pooled SD |
| `contingency_coefficient` | vectors | higher | sqrt(chi2 / (chi2 + n)) |
| `cramers_v` | vectors | higher | Cramer's V on 5x5 quantile bins |
| `cross_correlation_lag_0` | vectors | higher | cross-correlation at lag 0 |
| `cross_correlation_lag_1` | vectors | higher | cross-correlation at lag 1 |
| `cross_correlation_lag_10` | vectors | higher | cross-correlation at lag 10 |
| `cross_correlation_lag_2` | vectors | higher | cross-correlation at lag 2 |
| `cross_correlation_lag_20` | vectors | higher | cross-correlation at lag 20 |
| `cross_correlation_lag_3` | vectors | higher | cross-correlation at lag 3 |
| `cross_correlation_lag_4` | vectors | higher | cross-correlation at lag 4 |
| `cross_correlation_lag_5` | vectors | higher | cross-correlation at lag 5 |
| `cross_correlation_lag_minus_1` | vectors | higher | cross-correlation at lag -1 |
| `cross_correlation_lag_minus_2` | vectors | higher | cross-correlation at lag -2 |
| `cross_correlation_lag_minus_3` | vectors | higher | cross-correlation at lag -3 |
| `cross_correlation_lag_minus_4` | vectors | higher | cross-correlation at lag -4 |
| `cross_correlation_lag_minus_5` | vectors | higher | cross-correlation at lag -5 |
| `distance_correlation` | vectors | higher | distance correlation (Szekely) |
| `epsilon_squared` | vectors | higher | epsilon-squared effect size |
| `eta_squared` | vectors | higher | SS_between / SS_total |
| `excess_kurtosis` | vectors | higher | kurtosis - 3 |
| `geometric_mean` | vectors | higher | exp(mean(log(x))) |
| `glass_delta` | vectors | higher | standardised mean difference using the first SD |
| `goodman_kruskal_gamma` | vectors | higher | (C - D) / (C + D) |
| `harmonic_mean` | vectors | higher | n / sum(1/x) |
| `hedges_g` | vectors | higher | bias-corrected Cohen's d |
| `hoeffding_d` | vectors | higher | Hoeffding's D dependence measure |
| `iqr` | vectors | higher | Q3 - Q1 |
| `iqr_over_median` | vectors | higher | IQR / median |
| `kendall_tau_a` | vectors | higher | (C - D) / n(n-1)/2 |
| `kendall_tau_b` | vectors | higher | (C - D) / sqrt(tied denominators) |
| `kendall_tau_c` | vectors | higher | Kendall tau-c for rectangular tables |
| `kurtosis` | vectors | higher | fourth standardised moment |
| `lins_concordance` | vectors | higher | Lin's concordance correlation coefficient |
| `mad_over_median` | vectors | higher | MAD / median |
| `margin_of_error_95` | vectors | higher | 1.96 x standard error |
| `mean` | vectors | higher | arithmetic mean |
| `mean_absolute_deviation_mean` | vectors | higher | mean |x - mean(x)| |
| `mean_absolute_deviation_median` | vectors | higher | mean |x - median(x)| |
| `median` | vectors | higher | 50th percentile |
| `median_absolute_deviation_mean` | vectors | higher | median |x - mean(x)| |
| `median_absolute_deviation_median` | vectors | higher | median |x - median(x)| |
| `midhinge` | vectors | higher | (Q1 + Q3) / 2 |
| `midrange` | vectors | higher | (min + max) / 2 |
| `mode` | vectors | higher | most frequent value |
| `multiple_correlation` | vectors | higher | R for a quadratic fit of y on x |
| `omega_squared` | vectors | higher | unbiased ANOVA effect size |
| `partial_correlation` | vectors | higher | correlation after removing a linear trend |
| `pearson_correlation` | vectors | higher | linear correlation coefficient |
| `percentile_10` | vectors | higher | 10th percentile |
| `percentile_25` | vectors | higher | 25th percentile |
| `percentile_75` | vectors | higher | 75th percentile |
| `percentile_90` | vectors | higher | 90th percentile |
| `percentile_95` | vectors | higher | 95th percentile |
| `phi_coefficient` | vectors | higher | Pearson correlation of two binary splits |
| `point_biserial` | vectors | higher | correlation with a median-split binary variable |
| `quartile_coefficient_of_dispersion` | vectors | higher | (Q3 - Q1) / (Q3 + Q1) |
| `rank_biserial` | vectors | higher | rank-biserial correlation |
| `relative_range` | vectors | higher | range / mean |
| `robust_coefficient_of_variation` | vectors | higher | MAD / median |
| `rolling_correlation_10` | vectors | higher | mean correlation in 10-point windows |
| `rolling_correlation_20` | vectors | higher | mean correlation in 20-point windows |
| `rolling_correlation_5` | vectors | higher | mean correlation in 5-point windows |
| `rolling_correlation_50` | vectors | higher | mean correlation in 50-point windows |
| `sample_gini` | vectors | higher | Gini mean absolute difference |
| `semi_partial_correlation` | vectors | higher | correlation of x with detrended y |
| `skewness` | vectors | higher | adjusted Fisher-Pearson skewness |
| `somers_d_xy` | vectors | higher | (C - D) / (C + D + ties_x) |
| `somers_d_yx` | vectors | higher | (C - D) / (C + D + ties_y) |
| `spearman_correlation` | vectors | higher | Pearson correlation of ranks |
| `spearman_footrule` | vectors | lower | normalised rank displacement |
| `standard_error_of_mean` | vectors | higher | sample std / sqrt(n) |
| `std_population` | vectors | higher | population standard deviation |
| `std_sample` | vectors | higher | sample standard deviation |
| `trimean` | vectors | higher | (Q1 + 2 Q2 + Q3) / 4 |
| `trimmed_mean_10` | vectors | higher | mean after trimming 10% from each tail |
| `trimmed_mean_20` | vectors | higher | mean after trimming 20% from each tail |
| `tschuprow_t` | vectors | higher | Tschuprow's T on 5x5 quantile bins |
| `value_range` | vectors | higher | max - min |
| `variance_population` | vectors | higher | population variance |
| `variance_sample` | vectors | higher | unbiased sample variance |
| `weighted_pearson` | vectors | higher | |x|-weighted linear correlation |
| `winsorized_mean_10` | vectors | higher | mean after winsorizing at 10% |
| `winsorized_mean_20` | vectors | higher | mean after winsorizing at 20% |
| `yule_q` | vectors | higher | (ad - bc) / (ad + bc) on the median split |
| `yule_y` | vectors | higher | (sqrt(ad) - sqrt(bc)) / (sqrt(ad) + sqrt(bc)) |

## Agreement (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `adm` | ratings | higher | average deviation measure |
| `average_inter_item_correlation` | ratings | higher | mean correlation between items |
| `awg` | ratings | higher | average within-group agreement |
| `balanced_agreement` | ratings | higher | mean of positive and negative agreement |
| `bias_index` | ratings | higher | difference in mean ratings |
| `bland_altman_bias` | ratings | higher | mean difference between two raters |
| `bland_altman_lower_loa` | ratings | higher | lower 95% limit of agreement |
| `bland_altman_proportional_bias` | ratings | higher | slope of difference on mean rating |
| `bland_altman_sd` | ratings | higher | standard deviation of rater differences |
| `bland_altman_upper_loa` | ratings | higher | upper 95% limit of agreement |
| `bland_altman_within_loa` | ratings | higher | fraction of differences inside the limits |
| `brennan_prediger` | ratings | higher | Brennan-Prediger free-marginal kappa |
| `coefficient_of_equivalence` | ratings | higher | correlation of parallel half scores |
| `coefficient_of_internal_consistency` | ratings | higher | Cronbach alpha as internal consistency |
| `coefficient_of_stability` | ratings | higher | correlation of repeated half scores |
| `cohen_kappa_raters` | ratings | higher | Cohen's kappa for two raters |
| `conger_kappa` | ratings | higher | Conger's kappa for multiple raters |
| `cronbach_alpha` | ratings | higher | Cronbach's alpha |
| `cronbach_alpha_drop_item_max` | ratings | higher | highest alpha after dropping one item |
| `cronbach_alpha_drop_item_mean` | ratings | higher | mean alpha after dropping one item |
| `cronbach_alpha_drop_item_min` | ratings | higher | lowest alpha after dropping one item |
| `cronbach_alpha_standardized` | ratings | higher | standardised Cronbach's alpha |
| `dice_agreement` | ratings | higher | Dice agreement on a median split |
| `error_variance` | ratings | higher | total variance times one minus alpha |
| `expected_agreement` | ratings | higher | chance agreement from Fleiss marginals |
| `fleiss_kappa` | ratings | higher | Fleiss' kappa for multiple raters |
| `goodman_kruskal_lambda` | ratings | higher | Goodman-Kruskal lambda for agreement |
| `goodman_kruskal_tau` | ratings | higher | Goodman-Kruskal tau for agreement |
| `guttman_split_half` | ratings | higher | Guttman lambda-4 split-half reliability |
| `gwet_ac1` | ratings | higher | Gwet's AC1 agreement coefficient |
| `gwet_ac2` | ratings | higher | Gwet's AC2 weighted agreement coefficient |
| `icc_1_1` | ratings | higher | ICC(1,1) single rater, one-way random |
| `icc_1_k` | ratings | higher | ICC(1,k) average rater, one-way random |
| `icc_2_1` | ratings | higher | ICC(2,1) single rater, two-way random |
| `icc_2_k` | ratings | higher | ICC(2,k) average rater, two-way random |
| `icc_2_k_absolute` | ratings | higher | ICC(2,k) average rater absolute agreement |
| `icc_3_1` | ratings | higher | ICC(3,1) single rater, two-way mixed |
| `icc_3_k` | ratings | higher | ICC(3,k) average rater, two-way mixed |
| `icc_3_k_consistency` | ratings | higher | ICC(3,k) average rater consistency |
| `icc_absolute_agreement` | ratings | higher | ICC absolute agreement, single rater |
| `icc_consistency` | ratings | higher | ICC consistency, single rater |
| `item_separation_index` | ratings | higher | item SD divided by error SD |
| `item_separation_reliability` | ratings | higher | item separation reliability |
| `jaccard_agreement` | ratings | higher | Jaccard agreement on a median split |
| `kappa_weight_p3` | ratings | higher | kappa with |i-j|^3 weights |
| `kappa_weight_p4` | ratings | higher | kappa with |i-j|^4 weights |
| `kappa_weight_p5` | ratings | higher | kappa with |i-j|^5 weights |
| `kappa_weight_p6` | ratings | higher | kappa with |i-j|^6 weights |
| `kendall_w` | ratings | higher | Kendall's coefficient of concordance |
| `kendall_w_corrected` | ratings | higher | tie-corrected Kendall's W |
| `kr20` | binary_ratings | higher | Kuder-Richardson 20 |
| `kr21` | binary_ratings | higher | Kuder-Richardson 21 |
| `krippendorff_alpha_binary` | ratings | higher | Krippendorff alpha, binary metric |
| `krippendorff_alpha_interval` | ratings | higher | Krippendorff alpha, interval metric |
| `krippendorff_alpha_interval_absolute` | ratings | higher | Krippendorff alpha, absolute interval differences |
| `krippendorff_alpha_nominal` | ratings | higher | Krippendorff alpha, nominal metric |
| `krippendorff_alpha_ordinal` | ratings | higher | Krippendorff alpha, ordinal metric |
| `krippendorff_alpha_ordinal_absolute` | ratings | higher | Krippendorff alpha, absolute ordinal differences |
| `krippendorff_alpha_ratio` | ratings | higher | Krippendorff alpha, ratio metric |
| `krippendorff_alpha_ratio_absolute` | ratings | higher | Krippendorff alpha, absolute ratio differences |
| `max_pairwise_kappa` | ratings | higher | largest Cohen's kappa over rater pairs |
| `mcdonald_omega` | ratings | higher | McDonald's omega total |
| `mean_item_rest_correlation` | ratings | higher | mean item-rest correlation |
| `mean_item_total_correlation` | ratings | higher | mean item-total correlation |
| `mean_item_variance` | ratings | higher | mean variance of item scores |
| `mean_pairwise_dice` | ratings | higher | mean Dice agreement over rater pairs |
| `mean_pairwise_icc` | ratings | higher | mean ICC(2,1) over rater pairs |
| `mean_pairwise_jaccard` | ratings | higher | mean Jaccard agreement over rater pairs |
| `mean_pairwise_kappa` | ratings | higher | mean Cohen's kappa over rater pairs |
| `mean_pairwise_percent_agreement` | ratings | higher | mean percent agreement over rater pairs |
| `min_pairwise_kappa` | ratings | higher | smallest Cohen's kappa over rater pairs |
| `minimal_detectable_change_95` | ratings | higher | 95% minimal detectable change |
| `negative_agreement` | ratings | higher | agreement on the negative median split |
| `observed_agreement` | ratings | higher | proportion of identical ratings |
| `pabak` | ratings | higher | prevalence-adjusted bias-adjusted kappa |
| `parallel_forms_correlation` | ratings | higher | correlation between odd and even item totals |
| `percent_agreement` | ratings | higher | observed percent agreement |
| `person_separation_index` | ratings | higher | true SD divided by error SD |
| `person_separation_reliability` | ratings | higher | person separation reliability |
| `person_variance` | ratings | higher | variance of person means |
| `positive_agreement` | ratings | higher | agreement on the positive median split |
| `prevalence_index` | ratings | higher | difference in positive rating rates |
| `randolph_kappa` | ratings | higher | Randolph's free-marginal kappa |
| `relative_standard_error_of_measurement` | ratings | higher | SEM divided by total SD |
| `reliability_index` | ratings | higher | square root of reliability |
| `rho_agreement` | ratings | higher | Spearman correlation between two raters |
| `rwg` | ratings | higher | within-group agreement for one item |
| `rwg_j` | ratings | higher | mean within-group agreement across items |
| `scotts_pi` | ratings | higher | Scott's pi |
| `signal_to_noise_ratio` | ratings | higher | true variance divided by error variance |
| `spearman_brown` | ratings | higher | Spearman-Brown split-half reliability |
| `split_half_first_last` | ratings | higher | Spearman-Brown reliability of first/last halves |
| `split_half_odd_even` | ratings | higher | Spearman-Brown reliability of odd/even halves |
| `standard_error_of_measurement` | ratings | higher | SEM from alpha and total SD |
| `std_pairwise_kappa` | ratings | higher | spread of Cohen's kappa over rater pairs |
| `test_retest_correlation` | ratings | higher | correlation between first and second half totals |
| `total_score_variance` | ratings | higher | variance of total scores |
| `weighted_kappa_linear` | ratings | higher | linearly weighted kappa |
| `weighted_kappa_quadratic` | ratings | higher | quadratically weighted kappa |
| `weighted_kappa_ratio` | ratings | higher | ratio-weighted kappa |

## Distance (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `additive_symmetric_distance` | vectors | lower | sum |a - b| / (|a| + |b|) |
| `anderson_darling` | vectors | lower | weighted cumulative squared difference |
| `angular_distance` | vectors | lower | arccos of cosine similarity / pi |
| `baroni_urbani_buser_set_distance` | labels | lower | Baroni-Urbani-Buser set distance |
| `bhattacharyya_distance` | vectors | lower | -log(sum sqrt(p q)) |
| `braun_blanquet_set_distance` | labels | lower | Braun-Blanquet set distance |
| `bray_curtis_distance` | vectors | lower | sum |a - b| / sum |a + b| |
| `canberra_distance` | vectors | lower | sum |a - b| / (|a| + |b|) |
| `chebyshev_distance` | vectors | lower | max |a - b| |
| `chi_square_distance` | vectors | lower | sum (p - q)^2 / (p + q) |
| `clark_distance` | vectors | lower | sqrt(sum ((a - b)/(|a| + |b|))^2) |
| `correlation_distance` | vectors | lower | 1 - Pearson correlation |
| `cosine_distance` | vectors | lower | 1 - cosine similarity |
| `cosine_set_distance` | labels | lower | 1 - |A & B| / sqrt(|A| |B|) |
| `cramer_von_mises` | vectors | lower | mean squared cumulative difference |
| `damerau_levenshtein_distance` | strings | lower | Levenshtein with adjacent transpositions |
| `dice_numeric_distance` | vectors | lower | 1 - 2 sum min / (sum p + sum q) |
| `dice_set_distance` | labels | lower | 1 - 2|A & B| / (|A| + |B|) |
| `driver_kroeber_set_distance` | labels | lower | Driver-Kroeber set distance |
| `energy_distance` | vectors | lower | energy distance between two samples |
| `euclidean_distance` | vectors | lower | sqrt(sum (a - b)^2) |
| `fidelity_distance` | vectors | lower | sqrt(1 - sum sqrt(p q)) |
| `geometric_euclidean` | vectors | lower | geometric mean absolute difference |
| `gower_distance` | vectors | lower | mean range-normalised absolute difference |
| `hamming_numeric_distance` | vectors | lower | fraction of unequal positions |
| `hamming_string_distance` | strings | lower | number of differing characters |
| `harmonic_euclidean` | vectors | lower | harmonic-weighted Euclidean distance |
| `hassanat_distance` | vectors | lower | 1 - sum min / sum max |
| `hellinger_distance` | vectors | lower | sqrt(sum (sqrt p - sqrt q)^2) / sqrt 2 |
| `intersection_distance` | vectors | lower | 1 - sum min(p, q) |
| `jaccard_numeric_distance` | vectors | lower | 1 - sum min / sum max |
| `jaccard_set_distance` | labels | lower | 1 - |A & B| / |A | B| |
| `jaro_distance` | strings | lower | 1 - Jaro similarity |
| `jaro_winkler_distance` | strings | lower | 1 - Jaro-Winkler similarity |
| `jensen_shannon_distance` | vectors | lower | sqrt of Jensen-Shannon divergence |
| `kendall_distance` | vectors | lower | discordant pair fraction |
| `kl_symmetric_distance` | vectors | lower | Jeffreys divergence |
| `kolmogorov_smirnov_distance` | vectors | lower | max cumulative difference |
| `kulczynski_numeric_distance` | vectors | lower | sum |a - b| / sum min |
| `kulczynski_set_distance` | labels | lower | Kulczynski set distance |
| `lancaster_distance` | vectors | lower | sum |a - b| / (a + b) |
| `lcs_distance` | strings | lower | insertions and deletions to a longest common subsequence |
| `levenshtein_distance` | strings | lower | minimum single-character edit cost |
| `longest_common_substring_distance` | strings | lower | 1 - longest common substring ratio |
| `lorentzian_distance` | vectors | lower | sum log(1 + |a - b|) |
| `manhattan_distance` | vectors | lower | sum |a - b| |
| `matusita_distance` | vectors | lower | sqrt(1 - sum sqrt(p q)) |
| `max_mean_discrepancy` | vectors | lower | standardised mean discrepancy |
| `mean_absolute_difference` | vectors | lower | mean |a - b| |
| `median_absolute_difference` | vectors | lower | median |a - b| |
| `minkowski_p3` | vectors | lower | Minkowski distance with p = 3 |
| `minkowski_p4` | vectors | lower | Minkowski distance with p = 4 |
| `minkowski_p5` | vectors | lower | Minkowski distance with p = 5 |
| `motyka_distance` | vectors | lower | 1 - sum min / sum (|a| + |b|) |
| `mountford_set_distance` | labels | lower | Mountford set distance |
| `mutual_information_distance` | discrete | lower | 1 - MI / max(entropy) |
| `needleman_wunsch_distance` | strings | lower | 1 - global alignment score ratio |
| `ngram_cosine_2` | strings | lower | cosine distance of character bigrams |
| `ngram_cosine_3` | strings | lower | cosine distance of character trigrams |
| `ngram_dice_2` | strings | lower | Dice distance of character bigrams |
| `ngram_dice_3` | strings | lower | Dice distance of character trigrams |
| `ngram_jaccard_2` | strings | lower | Jaccard distance of character bigrams |
| `ngram_jaccard_3` | strings | lower | Jaccard distance of character trigrams |
| `normalized_euclidean` | vectors | lower | range-normalised Euclidean distance |
| `ochiai_numeric_distance` | vectors | lower | 1 - cosine similarity of histograms |
| `ochiai_set_distance` | labels | lower | Ochiai set distance |
| `overlap_set_distance` | labels | lower | 1 - |A & B| / min(|A|, |B|) |
| `penrose_distance` | vectors | lower | mean absolute difference |
| `prefix_distance` | strings | lower | 1 - shared prefix ratio |
| `qgram_distance_2` | strings | lower | symmetric difference of character bigrams |
| `qgram_distance_3` | strings | lower | symmetric difference of character trigrams |
| `renyi2_distance` | vectors | lower | log2(1 + chi-square) |
| `root_mean_squared_difference` | vectors | lower | sqrt(mean (a - b)^2) |
| `russell_rao_set_distance` | labels | lower | Russell-Rao set distance |
| `ruzicka_distance` | vectors | lower | sum |a - b| / sum max(|a|, |b|) |
| `smith_waterman_distance` | strings | lower | 1 - local alignment score ratio |
| `soergel_distance` | vectors | lower | sum |a - b| / sum max |
| `sokal_sneath_set_distance` | labels | lower | Sokal-Sneath set distance |
| `sorensen_numeric_distance` | vectors | lower | normalised L1 distance on histograms |
| `sorensen_set_distance` | labels | lower | Sorensen set distance |
| `soundex_distance` | strings | lower | 0 when both names share a Soundex code |
| `spearman_distance` | vectors | lower | 1 - Spearman correlation |
| `squared_euclidean_distance` | vectors | lower | sum (a - b)^2 |
| `standardized_euclidean_distance` | vectors | lower | Euclidean distance on standardised vectors |
| `standardized_mahalanobis` | vectors | lower | RMS z-score difference |
| `suffix_distance` | strings | lower | 1 - shared suffix ratio |
| `tanimoto_numeric_distance` | vectors | lower | normalised L1 distance |
| `tanimoto_set_distance` | labels | lower | Tanimoto set distance |
| `token_cosine_distance` | strings | lower | cosine distance of word sets |
| `token_dice_distance` | strings | lower | Dice distance of word sets |
| `token_jaccard_distance` | strings | lower | Jaccard distance of word sets |
| `token_set_ratio_distance` | strings | lower | ratio of word sets |
| `token_sort_ratio_distance` | strings | lower | ratio of alphabetically sorted strings |
| `topsoe_distance` | vectors | lower | sum |p - q| log(1 + |p - q|) |
| `total_variation_distance` | vectors | lower | half the L1 distance of histograms |
| `tversky_set_distance` | labels | lower | Tversky set distance with alpha = beta = 1 |
| `variation_of_information` | discrete | lower | entropy of the two label vectors minus twice their MI |
| `wasserstein_1d` | vectors | lower | L1 distance of cumulative histograms |
| `wasserstein_p2` | vectors | lower | L2 distance of cumulative histograms |
| `wave_hedges_distance` | vectors | lower | sum |a - b| / max(|a|, |b|) |

## Information (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `adjusted_mutual_information` | discrete | higher | chance-adjusted mutual information |
| `adjusted_mutual_information_nmi` | discrete | higher | chance-adjusted NMI |
| `alpha_divergence` | discrete | lower | alpha divergence with alpha = 0.5 |
| `approximate_entropy` | discrete | lower | approximate entropy with m = 2 |
| `berger_parker_index` | discrete | higher | largest relative abundance |
| `beta_divergence` | discrete | lower | beta divergence with beta = 2 |
| `bhattacharyya_coefficient` | discrete | higher | sum sqrt(p q) |
| `chi_square_divergence` | discrete | lower | sum (p - q)^2 / p |
| `co_information` | discrete | higher | co-information of two variables |
| `collision_entropy` | discrete | lower | -log2 of the collision probability |
| `conditional_entropy_x_given_y` | discrete | lower | H(X | Y) |
| `conditional_entropy_y_given_x` | discrete | lower | H(Y | X) |
| `conditional_mutual_information` | discrete | higher | conditional mutual information |
| `conditional_mutual_information_lag1` | discrete | higher | CMI with a one-step lag |
| `copula_entropy` | discrete | higher | Gaussian copula entropy from Spearman rho |
| `cross_entropy` | discrete | lower | cross entropy in bits |
| `cross_entropy_nats` | discrete | lower | cross entropy in nats |
| `dual_total_correlation` | discrete | higher | joint entropy minus conditional entropies |
| `effective_number_of_states` | discrete | higher | Hill number of order 1 |
| `entropy_deficit` | discrete | lower | log2(k) - H |
| `entropy_rate` | discrete | lower | entropy of a sequence minus one-step self information |
| `f_divergence_chi` | discrete | lower | f-divergence generated by chi-square |
| `f_divergence_hellinger` | discrete | lower | squared Hellinger distance |
| `f_divergence_kl` | discrete | lower | f-divergence generated by KL |
| `fisher_information` | discrete | higher | Fisher information of the value histogram |
| `gaussian_mutual_information` | discrete | higher | MI implied by the Pearson correlation |
| `gini_impurity` | discrete | lower | 1 - sum p^2 |
| `gini_simpson_index` | discrete | higher | sum p^2 concentration index |
| `hartley_entropy` | discrete | higher | log2 of the number of observed states |
| `hellinger_information` | discrete | lower | Hellinger distance between distributions |
| `info_total_variation` | discrete | lower | half the L1 distance between distributions |
| `info_variation` | discrete | lower | entropy of X plus entropy of Y minus twice MI |
| `information_gain` | discrete | higher | H(Y) - H(Y | X) |
| `information_gain_ratio` | discrete | higher | information gain divided by H(Y) |
| `interaction_information` | discrete | higher | co-information of two variables |
| `jeffreys_divergence` | discrete | lower | Jeffreys divergence |
| `jensen_shannon_divergence` | discrete | lower | Jensen-Shannon divergence |
| `jensen_shannon_divergence_nats` | discrete | lower | Jensen-Shannon divergence in nats |
| `joint_entropy_bits` | discrete | lower | joint entropy in bits |
| `joint_entropy_nats` | discrete | lower | joint entropy in nats |
| `js_capacity` | discrete | higher | 1 - Jensen-Shannon divergence |
| `kl_divergence` | discrete | lower | Kullback-Leibler divergence in bits |
| `kl_divergence_nats` | discrete | lower | Kullback-Leibler divergence in nats |
| `lambda_symmetric_information` | discrete | higher | Goodman-Kruskal lambda |
| `lempel_ziv_complexity` | discrete | lower | normalised Lempel-Ziv complexity |
| `margalef_richness` | discrete | higher | (k - 1) / ln(n) |
| `max_divergence` | discrete | lower | largest pointwise probability gap |
| `max_entropy` | discrete | higher | log2 of the number of observed states |
| `menhinick_richness` | discrete | higher | k / sqrt(n) |
| `min_entropy` | discrete | lower | -log2 of the largest probability |
| `mutual_information` | discrete | higher | mutual information in bits |
| `mutual_information_lag1` | discrete | higher | MI between X(t-1) and Y(t) |
| `mutual_information_lag2` | discrete | higher | MI between X(t-2) and Y(t) |
| `mutual_information_lag3` | discrete | higher | MI between X(t-3) and Y(t) |
| `mutual_information_nats` | discrete | higher | mutual information in nats |
| `mutual_information_ratio` | discrete | higher | MI / H(Y) |
| `nmi_arithmetic` | discrete | higher | 2 MI / (H(X) + H(Y)) |
| `nmi_geometric` | discrete | higher | MI / sqrt(H(X) H(Y)) |
| `nmi_max` | discrete | higher | MI / max(H(X), H(Y)) |
| `nmi_min` | discrete | higher | MI / min(H(X), H(Y)) |
| `normalized_entropy` | discrete | higher | entropy divided by log2(k) |
| `normalized_mutual_information` | discrete | higher | MI / max(H(X), H(Y)) |
| `permutation_entropy` | discrete | lower | normalised permutation entropy of order 3 |
| `perplexity` | discrete | higher | 2 raised to the Shannon entropy |
| `pielou_evenness` | discrete | higher | Pielou evenness H / log2(k) |
| `pointwise_mutual_information_max` | discrete | higher | largest pointwise mutual information |
| `pointwise_mutual_information_mean` | discrete | higher | mean pointwise mutual information |
| `pointwise_mutual_information_std` | discrete | higher | spread of pointwise mutual information |
| `redundancy` | discrete | higher | 1 - H / log2(k) |
| `redundancy_measure` | discrete | higher | mean marginal entropy minus a conditional entropy |
| `renyi_divergence_0_5` | discrete | lower | Renyi divergence with alpha = 0.5 |
| `renyi_divergence_2` | discrete | lower | Renyi divergence with alpha = 2 |
| `renyi_divergence_3` | discrete | lower | Renyi divergence with alpha = 3 |
| `renyi_entropy_0_5` | discrete | higher | Renyi entropy with alpha = 0.5 |
| `renyi_entropy_2` | discrete | higher | Renyi entropy with alpha = 2 |
| `renyi_entropy_3` | discrete | higher | Renyi entropy with alpha = 3 |
| `renyi_entropy_4` | discrete | higher | Renyi entropy with alpha = 4 |
| `reverse_kl_divergence` | discrete | lower | KL(Q || P) |
| `sample_entropy` | discrete | lower | sample entropy with m = 2 |
| `shannon_entropy` | discrete | higher | Shannon entropy in bits |
| `shannon_entropy_nats` | discrete | higher | Shannon entropy in nats |
| `shannon_evenness` | discrete | higher | H / log2(k) |
| `shannon_index` | discrete | higher | Hill number exp(H) |
| `simpson_index` | discrete | higher | 1 - sum p^2 |
| `singular_value_entropy` | discrete | higher | entropy of the singular-value spectrum |
| `spectral_entropy` | discrete | higher | normalised spectral entropy |
| `symmetric_kl` | discrete | lower | KL(P || Q) + KL(Q || P) |
| `symmetric_uncertainty` | discrete | higher | symmetric uncertainty coefficient |
| `synergy` | discrete | higher | joint entropy minus the larger marginal entropy |
| `total_correlation` | discrete | higher | sum of marginal entropies minus joint entropy |
| `transfer_entropy_lag1` | discrete | higher | transfer entropy with one lag |
| `transfer_entropy_lag2` | discrete | higher | transfer entropy with two lags |
| `tsallis_divergence_0_5` | discrete | lower | Tsallis divergence with q = 0.5 |
| `tsallis_divergence_2` | discrete | lower | Tsallis divergence with q = 2 |
| `tsallis_entropy_0_5` | discrete | higher | Tsallis entropy with q = 0.5 |
| `tsallis_entropy_2` | discrete | higher | Tsallis entropy with q = 2 |
| `tsallis_entropy_3` | discrete | higher | Tsallis entropy with q = 3 |
| `uncertainty_coefficient` | discrete | higher | (H(Y) - H(Y|X)) / H(Y) |
| `uncertainty_coefficient_symmetric` | discrete | higher | symmetric uncertainty of X and Y |
| `wasserstein_information` | discrete | lower | L1 distance of cumulative distributions |

## Clustering (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `adjusted_mutual_information_clusters` | clusters | higher | chance-adjusted mutual information |
| `adjusted_rand_index` | clusters | higher | chance-adjusted Rand index |
| `aic_score` | features_labels | lower | Gaussian AIC of the k-means solution |
| `ball_hall_index` | features_labels | lower | within-cluster sum of squares per cluster |
| `between_cluster_ss` | features_labels | higher | between-cluster sum of squares |
| `between_distance_max` | features_labels | higher | largest pairwise distance between clusters |
| `between_distance_mean` | features_labels | higher | mean pairwise distance between clusters |
| `between_distance_min` | features_labels | higher | smallest pairwise distance between clusters |
| `bic_score` | features_labels | lower | Gaussian BIC of the k-means solution |
| `c_index` | features_labels | lower | C-index of clustering compactness |
| `calinski_harabasz_score` | features_labels | higher | between/within variance ratio |
| `centroid_distance_std` | features_labels | higher | standard deviation of centroid distances |
| `centroid_norm_mean` | features_labels | higher | mean Euclidean norm of the centroids |
| `centroid_norm_std` | features_labels | higher | spread of centroid norms |
| `centroid_spread` | features_labels | higher | mean distance of centroids to the global centroid |
| `cluster_accuracy_greedy` | clusters | higher | accuracy after greedy label matching |
| `cluster_balance` | features_labels | higher | smallest cluster size divided by the largest |
| `cluster_cohesion` | features_labels | higher | 1 - within-cluster sum of squares / total sum of squares |
| `cluster_compactness` | features_labels | higher | mean within-cluster distance over overall spread |
| `cluster_contingency_chi2` | clusters | lower | chi-square statistic of the contingency table |
| `cluster_cramers_v` | clusters | higher | Cramer's V of the contingency table |
| `cluster_density` | features_labels | higher | points per unit of squared cluster radius |
| `cluster_dice_pairs` | clusters | higher | pair Dice index |
| `cluster_entropy_conditional` | clusters | lower | H(labels | clusters) |
| `cluster_entropy_pred` | clusters | higher | entropy of the predicted labels |
| `cluster_entropy_ratio` | features_labels | higher | entropy of cluster sizes over log(k) |
| `cluster_entropy_true` | clusters | higher | entropy of the ground-truth labels |
| `cluster_f1_greedy` | clusters | higher | pair F1 of the matched labelling |
| `cluster_information_gain` | clusters | higher | H(labels) - H(labels | clusters) |
| `cluster_jaccard_pairs` | clusters | higher | pair Jaccard index |
| `cluster_lambda` | clusters | higher | Goodman-Kruskal lambda between labellings |
| `cluster_majority_baseline` | clusters | higher | accuracy of always predicting the majority class |
| `cluster_mutual_information` | clusters | higher | mutual information between clusters and labels |
| `cluster_nmi` | clusters | higher | normalised mutual information |
| `cluster_nmi_arithmetic` | clusters | higher | arithmetic-mean normalised MI |
| `cluster_nmi_geometric` | clusters | higher | geometric-mean normalised MI |
| `cluster_nmi_max` | clusters | higher | max-normalised MI |
| `cluster_nmi_min` | clusters | higher | min-normalised MI |
| `cluster_precision_greedy` | clusters | higher | pair precision of the matched labelling |
| `cluster_recall_greedy` | clusters | higher | pair recall of the matched labelling |
| `cluster_separation_ratio` | features_labels | higher | mean between-cluster distance over mean within-cluster distance |
| `cluster_size_entropy` | features_labels | higher | entropy of the cluster-size distribution |
| `cluster_size_max` | features_labels | lower | largest cluster size |
| `cluster_size_mean` | features_labels | higher | mean cluster size |
| `cluster_size_median` | features_labels | higher | median cluster size |
| `cluster_size_min` | features_labels | higher | smallest cluster size |
| `cluster_size_std` | features_labels | lower | standard deviation of cluster sizes |
| `cluster_uncertainty_coefficient` | clusters | higher | information gain divided by H(labels) |
| `cluster_vi` | clusters | lower | variation of information |
| `completeness_score` | clusters | higher | 1 - H(K | C) / H(K) |
| `davies_bouldin_cosine` | features_labels | lower | Davies-Bouldin index with cosine centroids |
| `davies_bouldin_manhattan` | features_labels | lower | Davies-Bouldin index with Manhattan centroids |
| `davies_bouldin_score` | features_labels | lower | Davies-Bouldin index with Euclidean centroids |
| `dunn_index` | features_labels | higher | minimum inter-cluster distance over maximum diameter |
| `explained_variance` | features_labels | higher | between-cluster share of total variance |
| `fowlkes_mallows_score` | clusters | higher | geometric mean of pair precision and recall |
| `gap_statistic` | features_labels | higher | between variance share weighted by log(k) |
| `hartigan_index` | features_labels | higher | log of the between/within ratio |
| `homogeneity_score` | clusters | higher | 1 - H(C | K) / H(C) |
| `inertia` | features_labels | lower | sum of squared distances to centroids |
| `intra_inter_ratio` | features_labels | lower | within-cluster distance divided by between-cluster distance |
| `largest_cluster_fraction` | features_labels | lower | share of points in the largest cluster |
| `max_centroid_distance` | features_labels | higher | largest centroid distance |
| `max_radius` | features_labels | lower | largest cluster radius |
| `mean_centroid_distance` | features_labels | higher | mean pairwise centroid distance |
| `mean_nearest_cluster_distance` | features_labels | higher | mean distance to the nearest other centroid |
| `mean_radius` | features_labels | lower | mean cluster radius |
| `min_centroid_distance` | features_labels | higher | smallest centroid distance |
| `min_nearest_cluster_distance` | features_labels | higher | smallest distance to another centroid |
| `n_clusters` | features_labels | higher | number of distinct clusters |
| `n_non_singleton_clusters` | features_labels | higher | number of clusters with at least two points |
| `noise_fraction` | features_labels | lower | share of points labelled -1 |
| `pair_fn` | clusters | lower | false-negative pairs |
| `pair_fp` | clusters | lower | false-positive pairs |
| `pair_tn` | clusters | higher | true-negative pairs |
| `pair_tp` | clusters | lower | true-positive pairs |
| `point_centroid_distance_max` | features_labels | lower | largest point-to-centroid distance |
| `point_centroid_distance_mean` | features_labels | lower | mean point-to-centroid distance |
| `purity_score` | clusters | higher | cluster purity |
| `radius_std` | features_labels | lower | standard deviation of cluster radii |
| `rand_index` | clusters | higher | fraction of pairs ordered consistently |
| `separation_index` | features_labels | higher | smallest centroid distance over largest radius |
| `silhouette_cosine` | features_labels | higher | mean silhouette with cosine distance |
| `silhouette_manhattan` | features_labels | higher | mean silhouette with Manhattan distance |
| `silhouette_max` | features_labels | higher | largest silhouette value |
| `silhouette_median` | features_labels | higher | median silhouette value |
| `silhouette_min` | features_labels | higher | smallest silhouette value |
| `silhouette_score` | features_labels | higher | mean silhouette with Euclidean distance |
| `silhouette_squared` | features_labels | higher | mean silhouette with squared Euclidean distance |
| `singleton_fraction` | features_labels | lower | share of clusters containing a single point |
| `smallest_cluster_fraction` | features_labels | higher | share of points in the smallest cluster |
| `total_ss` | features_labels | higher | total sum of squares |
| `trace_b` | features_labels | higher | trace of the between-cluster scatter matrix |
| `trace_w` | features_labels | lower | trace of the within-cluster scatter matrix |
| `v_measure_score` | clusters | higher | harmonic mean of homogeneity and completeness |
| `within_cluster_ss` | features_labels | lower | within-cluster sum of squares |
| `within_distance_max` | features_labels | lower | largest pairwise distance inside a cluster |
| `within_distance_mean` | features_labels | lower | mean pairwise distance inside clusters |
| `within_distance_median` | features_labels | lower | median pairwise distance inside clusters |
| `xie_beni_index` | features_labels | lower | Xie-Beni compactness index |

## Timeseries (100)

| Metric | Kind | Better | Formula |
|---|---|---|---|
| `ts_acf_first_negative` | series | higher | first lag with a negative residual autocorrelation |
| `ts_actual_volatility_ratio` | series | higher | actual volatility over forecast volatility |
| `ts_autocorrelation_lag1` | series | lower | residual autocorrelation at lag 1 |
| `ts_autocorrelation_lag2` | series | lower | residual autocorrelation at lag 2 |
| `ts_autocorrelation_lag5` | series | lower | residual autocorrelation at lag 5 |
| `ts_autocorrelation_peak` | series | higher | largest residual autocorrelation up to lag 10 |
| `ts_bias` | series | lower | mean forecast error |
| `ts_brier_forecast` | series | lower | Brier score of the direction forecast |
| `ts_calibration_error` | series | lower | |coverage - 0.9| |
| `ts_complexity_ratio` | series | higher | Lempel-Ziv complexity of the forecast over the actual |
| `ts_correlation_forecast` | series | higher | Pearson correlation of actual and forecast |
| `ts_cosine_similarity` | series | higher | cosine similarity of actual and forecast |
| `ts_coverage_90` | series | higher | empirical coverage of the 90% interval |
| `ts_crps_normal_approx` | series | lower | CRPS of a normal forecast |
| `ts_cumulative_error` | series | lower | sum of forecast errors |
| `ts_detrended_fluctuation` | series | lower | RMS of the detrended series |
| `ts_directional_accuracy` | series | higher | matching sign of first differences |
| `ts_directional_accuracy_weighted` | series | higher | magnitude-weighted directional accuracy |
| `ts_dominant_frequency` | series | higher | frequency with the largest residual power |
| `ts_dtw_distance` | series | lower | dynamic time warping distance |
| `ts_durbin_watson` | series | higher | Durbin-Watson statistic |
| `ts_error_autocorrelation` | series | lower | autocorrelation of forecast errors |
| `ts_error_entropy` | series | higher | entropy of the error sign sequence |
| `ts_error_kurtosis` | series | lower | excess kurtosis of forecast errors |
| `ts_error_skewness` | series | lower | skewness of forecast errors |
| `ts_error_variance` | series | lower | variance of forecast errors |
| `ts_explained_variance_forecast` | series | higher | explained variance of the forecast |
| `ts_forecast_bias_probability` | series | lower | share of positive forecast errors |
| `ts_forecast_bias_ratio` | series | lower | sum of forecasts divided by sum of actuals |
| `ts_forecast_smoothness` | series | lower | second-difference roughness of the forecast |
| `ts_forecast_volatility_ratio` | series | higher | forecast volatility over actual volatility |
| `ts_hit_rate` | series | higher | share of errors within the median absolute level |
| `ts_hurst_exponent` | series | higher | Hurst exponent of the actual series |
| `ts_intercept` | series | higher | linear trend intercept of the actual series |
| `ts_interval_score_90` | series | lower | interval score for a 90% interval |
| `ts_kendall_forecast` | series | higher | Kendall tau of actual and forecast |
| `ts_ljung_box_lag10` | series | lower | Ljung-Box statistic with 10 lags |
| `ts_ljung_box_lag5` | series | lower | Ljung-Box statistic with 5 lags |
| `ts_log_score_forecast` | series | lower | log score of the direction forecast |
| `ts_mae` | series | lower | mean absolute forecast error |
| `ts_mae_relative` | series | lower | MAE relative to the mean level |
| `ts_mape` | series | lower | mean absolute percentage error |
| `ts_mape_symmetric` | series | lower | symmetric MAPE |
| `ts_mase` | series | lower | mean absolute scaled error |
| `ts_mase_period2` | series | lower | mean absolute scaled error with a lag-2 benchmark |
| `ts_max_error` | series | lower | largest absolute forecast error |
| `ts_mean_error` | series | lower | mean forecast error |
| `ts_median_bias` | series | lower | median forecast error |
| `ts_mse` | series | lower | mean squared forecast error |
| `ts_msle` | series | lower | mean squared log error |
| `ts_naive_forecast_mae` | series | lower | MAE of the naive forecast |
| `ts_naive_forecast_rmse` | series | lower | RMSE of the naive forecast |
| `ts_nmae` | series | lower | MAE divided by mean |y| |
| `ts_no_change_accuracy` | series | higher | accuracy at predicting no change |
| `ts_nrmse_iqr` | series | lower | RMSE divided by the IQR |
| `ts_nrmse_range` | series | lower | RMSE divided by the range |
| `ts_nrmse_std` | series | lower | RMSE divided by the standard deviation |
| `ts_partial_autocorrelation_lag1` | series | lower | partial residual autocorrelation at lag 1 |
| `ts_partial_autocorrelation_lag2` | series | lower | partial residual autocorrelation at lag 2 |
| `ts_peak_distance` | series | lower | index distance between the two peaks |
| `ts_peak_magnitude_error` | series | lower | difference between actual and forecast peak values |
| `ts_peak_timing_error` | series | lower | distance between actual and forecast peaks |
| `ts_pinball_loss_q10` | series | lower | pinball loss at the 10th percentile |
| `ts_pinball_loss_q50` | series | lower | pinball loss at the median |
| `ts_pinball_loss_q90` | series | lower | pinball loss at the 90th percentile |
| `ts_pocid` | series | higher | prediction of change in direction |
| `ts_prediction_interval_width` | series | lower | width of the 95% normal prediction interval |
| `ts_quantile_loss_05` | series | lower | quantile loss at the 5th percentile |
| `ts_quantile_loss_95` | series | lower | quantile loss at the 95th percentile |
| `ts_r2_forecast` | series | higher | R-squared of the forecast |
| `ts_rae` | series | lower | relative absolute error |
| `ts_relative_bias` | series | lower | total error divided by total actual |
| `ts_rmse` | series | lower | root mean squared forecast error |
| `ts_rmsle` | series | lower | root mean squared log error |
| `ts_rmsse` | series | lower | root mean squared scaled error |
| `ts_rse` | series | lower | relative squared error |
| `ts_runs_test` | series | higher | standardised runs test of residual signs |
| `ts_seasonal_amplitude` | series | higher | range of the seasonal means |
| `ts_seasonal_phase` | series | higher | index of the strongest seasonal mean |
| `ts_seasonality_strength` | series | higher | share of variance explained by the seasonal means |
| `ts_sharpness` | series | lower | mean width of the 90% interval |
| `ts_skill_score_mae` | series | higher | 1 - MAE / naive MAE |
| `ts_skill_score_mse` | series | higher | 1 - MSE / naive MSE |
| `ts_slope` | series | higher | linear trend slope of the actual series |
| `ts_smape` | series | lower | symmetric mean absolute percentage error |
| `ts_spearman_forecast` | series | higher | Spearman correlation of actual and forecast |
| `ts_spectral_entropy_ts` | series | higher | normalised spectral entropy of residuals |
| `ts_spectral_flatness` | series | higher | geometric over arithmetic mean of the residual spectrum |
| `ts_theil_u1` | series | lower | Theil U1 inequality coefficient |
| `ts_theil_u2` | series | lower | Theil U2 compared with the random-walk forecast |
| `ts_theil_u2_naive` | series | lower | Theil U2 against the naive level forecast |
| `ts_tracking_signal` | series | lower | cumulative error divided by MAD |
| `ts_tracking_signal_smoothed` | series | lower | tracking signal of the 3-point moving average |
| `ts_trend_strength` | series | higher | share of variance explained by the linear trend |
| `ts_trough_distance` | series | lower | index distance between the two troughs |
| `ts_turning_point_accuracy` | series | higher | accuracy at detecting turning points |
| `ts_wape` | series | lower | weighted absolute percentage error |
| `ts_white_noise_ratio` | series | higher | variance of residuals over variance of their differences |
| `ts_winkler_score` | series | lower | Winkler interval score for a 90% interval |
| `ts_zero_crossing_rate` | series | higher | rate at which residuals change sign |
