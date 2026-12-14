# Credit Card Fraud Detection
Data from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data

Due to the nature of my PhD I am unable to share the data and projects that I have worked, please take this project as an example of my work with datasets that are unbalanced.

## Context

It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase. 
This project aims to show how to deal with imlanced datasets to discover meaningful differences.

## The data 

The dataset contains transactions made by credit cards in September 2013 by European cardholders. This dataset presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.

Due to the imbalance of the data, any model can simply predict "not fraud" every time to scores about 99.8% accuracy. This highlights the need for other approaches. 

## Assumptions made about the data

Before the analysis could be carried out, we had to make several assumptions about information the dataset does not specify:

- Definition of fraud: the database provider does not specify the type of fraud, so we define fraud generally as the use of a card without the cardholder's permission.
- Zero-amount transactions: a transaction of £0 is treated as valid. It may occur when a card is registered for a free trial that requires card details for future purchases. A zero-value authorisation can also be used by a merchant, or a fraudulent third party, to check that a card is active without taking any money.
- Zero values in the features: because the features are the output of a PCA transformation, a value of zero is a legitimate value and is not treated as a missing value (NaN).

## Data cleaning 
The dataset is about 99.83% non-fraud and 0.17% fraud, with no missing values and data in time order. As Time is recorded in seconds over two days, we converted it into a 24-hour cycle, and scaled Time and Amount so that large values do not dominate scale-sensitive models.

![Correlation of the features](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Features_corr.png)

The correlation matrix shows that V1 to V28 are uncorrelated with one another, as expected for PCA components. The time variables are correlated with each other, since they derive from the same variable, so we removed the redundant Time_day_hour. No feature is strongly linearly correlated with Class, although the importance analysis later shows that several are informative.

## Model evaluation

To find the best model, we created and compared four models:

- LogisticRegression: a linear model that predicts fraud probability from a weighted sum of the features.
- DecisionTree: a flowchart of yes/no splits on features, ending in a predicted class.
- RandomForest: the average of many decision trees, each trained on random subsets of rows and features.
- KNeighbors: classifies a transaction by majority vote of the k most similar training transactions.

Because the data is heavily imbalanced, the logistic regression and decision tree used class_weight="balanced" and the random forest used class_weight="balanced_subsample". These settings tell the classifier to give more weight to the rare class (fraud) and less to the common class during training. KNN has no equivalent option, so it was run without one.

![Correlation of the features](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Features_corr.png)

The random forest performed best, with an AP of 0.838 (SD 0.019) and the smallest variation between folds, followed by K-nearest neighbours at 0.808 (SD 0.036), logistic regression at 0.750 (SD 0.027) and the decision tree at 0.516 (SD 0.031).

The forest's advantage over the decision tree and logistic regression is far larger than the variation between folds, whereas its lead over KNN (0.030) lies within it, so we treat those two as comparable. The forest's advantage over the single tree likely reflects variance reduction from averaging many trees, and its advantage over logistic regression suggests that fraud occupies irregular regions of the feature space that a single linear boundary cannot separate cleanly. These explanations are hypotheses, since we did not test them directly, and with only about 79 fraud cases per fold the reported spreads are themselves approximate. We therefore take the random forest forward for further development.

## Exploration of the random forest

RandomizedSearchCV with 25 candidate configurations of six hyperparameters and stratified 5-fold cross-validation on the training data, giving 125 fits. The best configuration was:

RandomForestClassifier(
    n_estimators=100, class_weight="balanced_subsample",
    min_samples_leaf=2, random_state=SEED,  max_features='sqrt', max_samples=None, min_samples_split=2,  max_depth=None)

![The results from the random forest](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/RandomForest_result.png)

At a decision threshold of 0.5, the random forest scored an accuracy of 0.9996, a precision of 0.952, a recall of 0.806, an F1 score of 0.873 and a PR-AUC of 0.886. It detects about 81% of fraud, and about 95% of the transactions it flags are genuinely fraudulent, so false alarms are rare. To check that this wasn't down to luck we performed repeat Stratified cross-validation (10 repeats of 10 folds), which gave a mean average precision of 0.851 (SD 0.045). While this result suggest that our test set is higher than normal but its still within the SD.

Because precision is higher than recall, most of the model's remaining errors are missed frauds. When lowering the threshold we find that even if we set the threshold to 0.1 it would catch 8 of the 19 missed frauds however the reamining 11 have a predictive probability of 0.0, meaning the random forest where unable to seperate these cases from none fraud cases. 

To look at the importance of each features we looked at Impurity importance which is the total reduction in impurity from the splits that use it, weighted by the number of samples affected, and averaged across all the trees in the forest. However we mainly focused on Permutation importance is a model-agnostic technique that measures how much a model relies on each feature. 

![Feature importance](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Feature_importances.png)

With 30 features, the average impurity importance is 0.033. V10 and V14 each score 0.14, about four times the average, and V10, V14, V12, V17 and V4 together account for 58% of the total impurity reduction. By permutation importance on the test set, V4 is the most important feature, as shuffling it reduces AP by 0.06 (from 0.886), and V3, V12 and V11 each reduce it by about 0.03. V4 and V12 rank highly under both methods, whereas V10 and V14, which lead on impurity importance, score only 0.026 and 0.015 on permutation importance, suggesting that impurity importance overstates them. The permutation values are noisy, as the test set holds only about 100 frauds.

![The features seperated by class](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Fraud_sep.png)

 Plotting the distributions of the six most important features shows that Legitimate transactions are distributed around zero, as expected for PCA components, whereas fraudulent transactions tend to take more extreme values, giving them heavier tails and little overlap with the legitimate distribution. However most missed frauds fall within the range of the caught frauds, but towards its edges. The 11 with a predicted probability near zero lie within the legitimate distribution on these features, so the model has no signal to separate them from ordinary transactions.

## Conclusion 

A random forest achieved an average precision of 0.886 on held-out data, catching about 81% of fraud with 95% of its alerts genuine, with V4, V3, V12, V11, V10 and V14 among the most influential features.

In practice, the model could score each transaction as it occurs and pause any whose fraud probability exceeds a threshold, while a separate system asks the cardholder to verify it. A legitimate transaction would proceed once confirmed, and a fraudulent one could be rejected and the card replaced. This would prevent the fraud the model detects and reduce the cost of resolving it, although the roughly one in five frauds it misses and the occasional false alarm would remain.

The model has clear limitations. About one in five frauds was missed, and 11 of the 19 missed cases received a probability near zero, as they look legitimate on the available features. The results also rest on about 100 test-set frauds from a two-day window, so they need validating on new data. Future work could be employed to help refine the works. 

## Future work 

Burst analysis 
Fraud may occur in bursts, with several purchases made in quick succession after a card is compromised. Features describing a card's recent history (such as the number of transactions in the last hour) could help detect these, and when one transaction in a burst is flagged, the rest could be reviewed too, at the risk of extra false alarms. While clusstering transaction may be useful to retrospectively class other transactions as fraud, this would not catch one-off frauds or the first transaction in a burst.

Individual Clustering 
Whether a transaction is fraudulent is ultimately defined by the individual cardholder, so it may be more effective to compare each transaction with that person's own history. For example, if a customer usually buys at midday and a purchase occurs at midnight, a z-score against their past behaviour would measure how abnormal it is, and could be added as a feature when training the model. This requires an existing history for each customer, which new customers would lack, and a customer identifier, which this dataset does not include.

Classification verification 
Eleven fraudulent transactions received a predicted probability of zero, and on the most important features they appear to lie within the range of legitimate transactions. This may reflect mislabelled cases, or genuine fraud that mimics normal behaviour, and checking the original records would help distinguish the two.
