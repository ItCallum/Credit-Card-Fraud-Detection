# Credit Card Fraud Detection
Data from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data

Due to the nature of my PhD I am unable to share the data and the code that I have worked, please take this project as an example of my work with datasets that are unbalanced.

## Context

Accurate detection of fraudulent credit card transactions protects customers from being charged for purchases they did not make and reduces costs for card issuers. Fraud is rare relative to legitimate activity, which makes it difficult to identify. This project demonstrates how to handle highly imbalanced datasets so that meaningful differences between fraudulent and legitimate transactions can still be detected.

## The data 

The dataset contains credit card transactions made by European cardholders over two days in September 2013. Of the 284,807 transactions, only 492 (0.172%) are fraudulent, making the data highly imbalanced.

Because of this imbalance, a model that predicts "not fraud" for every transaction would still achieve about 99.8% accuracy while detecting no fraud at all. Accuracy is therefore a misleading metric here, and approaches designed for imbalanced data are needed.

## Assumptions made about the data

Before the analysis could be carried out, we had to make several assumptions about information the dataset does not specify:

- Definition of fraud: the database provider does not specify the type of fraud, so we assume  fraud generally as the use of a card without the cardholder's permission.
- Zero-amount transactions: a transaction of £0 is treated as valid. It may occur when a card is registered for a free trial that requires card details for future purchases. A zero-value authorisation can also be used by a merchant, or a fraudulent third party, to check that a card is active without taking any money.
- Zero values in the features: because the features are the output of a PCA transformation, a value of zero is a legitimate value and is not treated as a missing value (NaN).
- Data preparation: The dataset is assumed to have undergone preprocessing prior to release to address any major data quality issues. Nonetheless, we will perform a series of validation checks, including assessing missing values, duplicate records, and data types, to confirm its integrity before modeling.

## Data cleaning 
The data is 99.83% non-fraud and 0.17% fraud. Checks found no missing values and confirmed the records are in time order. We converted Time from seconds over two days into a 24-hour cycle and scaled Time and Amount to prevent large values from dominating scale-sensitive models.

![Correlation of the features](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Features_corr.png)

The correlation matrix shows that V1 to V28 are essentially uncorrelated with one another, as expected for PCA components. The time features are correlated because they derive from the same variable, so we removed the redundant Time_day_hour. Because no feature is strongly linearly correlated with Class, none were removed on that basis, and all remaining features were retained for modeling. 

## Model evaluation

To find the best model, we created and compared four models:

- LogisticRegression: a linear model that predicts fraud probability from a weighted sum of the features.
- DecisionTree: a flowchart of yes/no splits on features, ending in a predicted class.
- RandomForest: the average of many decision trees, each trained on random subsets of rows and features.
- KNeighbors: classifies a transaction by majority vote of the k most similar training transactions.

Additionally, we plotted the results of a random model that classifies each transaction as fraud or not fraud with equal probability (50/50), to serve as a baseline for comparison.

Because the data is heavily imbalanced, logistic regression and the decision tree used class_weight="balanced", and the random forest used class_weight="balanced_subsample", which recalculates the weights within each tree's bootstrap sample. Both settings increase the weight of the rare class (fraud) and decrease the weight of the common class during training, so that errors on fraud cases are penalized more heavily. KNN has no equivalent option, so it was run without one.

We used StratifiedKFold, a variant of K-fold cross-validation that preserves the original class distribution in every fold. This prevents any validation fold from containing too few fraud cases, or none at all, which would make its score unreliable. We used 5 folds on the training data only, with the same folds for every model, and scored each model on average precision.

![Correlation of the features](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/model_comp.png)

The random forest performed best, with a mean average precision (AP) of 0.838 (SD 0.019) and the smallest variation between folds. It was followed by K-nearest neighbours (KNN) at 0.808 (SD 0.036), logistic regression at 0.750 (SD 0.027), and the decision tree at 0.516 (SD 0.031).

The forest's advantage over the decision tree (0.322) and logistic regression (0.088) is several times larger than the fold-to-fold variation, whereas its lead over KNN (0.030) is smaller than KNN's SD, so we treat those two models as comparable. The forest's advantage over the single tree likely reflects variance reduction from averaging many trees. Its advantage over logistic regression suggests that fraud occupies irregular regions of the feature space that a single linear boundary cannot separate cleanly. These explanations are hypotheses, as we did not test them directly. With only about 79 fraud cases per fold, the reported spreads are themselves approximate. We therefore take the random forest forward for further development as it has lowest variance and is cheaper to score than KNN on new data.

## Exploration of the random forest

When looking at balnicng methods we deicded to double check if there was a better option for random forest. To do this we tested four approaches, each applied only within the training portion of every cross-validation fold so that no resampled data reached a validation fold.

These where 

- No handling (baseline). The model is trained on the data as it is. This shows how much the imbalance affects performance and gives a reference point for the other methods.

- Class weighting. Each training example is weighted inversely to the frequency of its class, so errors on fraud cases are penalized more heavily during training. It requires no change to the data and adds no training time. We tested class_weight="balanced" and "balanced_subsample", where the latter recalculates weights within each tree's bootstrap sample in the random forest.

- Random undersampling. Legitimate transactions are randomly discarded until the classes are closer to balanced. This speeds up training, but it throws away most of the legitimate data and can lose useful information about normal behavior.

To reduce the effect of external processes on the device, which could unfairly influence a model's measured run time, each model was run three times with 5-fold cross-validation (15 fits per model). The runs were carried out in a random order, so that no model was consistently advantaged or disadvantaged by when it was run. The device was not used for other tasks while the experiments were running. These repeated measurements give a more reliable estimate of each model's run time.

![Correlation of the features](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Balance_methods.png)

Average precision (AP) was similar for no handling (0.830, SD 0.028), balanced (0.840, SD 0.023), balanced_subsample (0.838, SD 0.021) and SMOTE (0.847, SD 0.026), with differences within fold-to-fold variation. Random undersampling performed clearly worse (0.740, SD 0.034), likely because discarding most legitimate transactions removed useful information about normal behaviour.

As the leading methods performed similarly, we also considered fit time. Random undersampling was fastest but was ruled out because of its lower AP. Of the remaining methods, balanced was the quickest, at 15.4 seconds per fold, compared with 21 for balanced_subsample, 36 for SMOTE and 37.6 for no handling.

This matters for scalability because our dataset covers only two days of transactions. Rebuilding the model on a year of data would substantially increase fit time. We therefore selected class weighting with the balanced setting, which offered comparable AP at a lower computational cost.




We tuned the random forest using RandomizedSearchCV with 25 candidate configurations across six hyperparameters and stratified 5-fold cross-validation on the training data, giving 125 fits. The best configuration was: 

RandomForestClassifier(
    n_estimators=100, class_weight="balanced_subsample",
    min_samples_leaf=2, random_state=SEED,  max_features='sqrt', max_samples=None, min_samples_split=2,  max_depth=None)

![The results from the random forest](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/RandomForest_result.png)

At a decision threshold of 0.5, the tuned model achieved an accuracy of 0.9996, precision of 0.952, recall of 0.806, F1 score of 0.873, and PR-AUC of 0.886 on the test set. It detects about 81% of fraud, and about 95% of the transactions it flags are genuinely fraudulent, so false alarms are rare. To check that this result was not due to luck, we ran repeated stratified cross-validation (10 repeats of 10 folds), which gave a mean average precision of 0.851 (SD 0.045). The test-set PR-AUC is higher than this mean but lies within one standard deviation, so it is consistent with normal variation.

Because precision is higher than recall, most of the model's remaining errors are missed frauds. Lowering the threshold to 0.1 would catch 8 of the 19 missed frauds, but the remaining 11 receive a predicted probability near 0.0, meaning the random forest could not separate them from legitimate transactions at all.

To assess feature importance, we examined impurity importance, which is the total reduction in impurity from the splits that use a feature, weighted by the number of samples affected and averaged across all trees in the forest. Our main focus, however, was permutation importance, a model-agnostic technique that measures how much the model relies on each feature by shuffling it and recording the drop in performance.

![Feature importance](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Feature_importances.png)

Impurity importance is concentrated in a few features: V10 and V14 score 0.14 each (the average across 30 features is 0.033), and V10, V14, V12, V17, and V4 account for 58% of the total. Permutation importance on the test set tells a different story. V4 is the most important feature (shuffling it reduces AP by 0.06 from 0.886), followed by V3, V12, and V11 (about 0.03 each), while V10 and V14 score only 0.026 and 0.015, suggesting impurity importance overstates them. Only V4 and V12 rank highly under both methods, and with about 100 frauds in the test set, the permutation values are noisy.

![The features seperated by class](https://github.com/ItCallum/Credit-Card-Fraud-Detection/blob/main/Fig/Fraud_sep.png)

Among the six most important features, legitimate transactions are centered around zero, as expected for PCA components, while fraudulent transactions take more extreme values with heavier tails and little overlap. Most missed frauds sit within the range of caught frauds but toward its edges, and the 11 with a predicted probability near zero lie entirely within the legitimate distribution, so the model has no signal to separate them from ordinary transactions.   

## Conclusion 

A random forest achieved an average precision of 0.886 on held-out data, catching about 81% of fraud with 95% of its alerts genuine, with V4, V3, V12, V11, V10 and V14 among the most influential features.

In practice, the model could score each transaction as it occurs and pause any whose fraud probability exceeds a chosen threshold, while a separate system asks the cardholder to verify it. A legitimate transaction would proceed once confirmed, and a fraudulent one could be rejected and the card replaced. This would prevent the fraud the model detects and would likely reduce the cost of resolving it, although the roughly one in five frauds it misses, and the occasional false alarm, would remain.

The model has clear limitations. About one in five frauds was missed, and 11 of the 19 missed cases received a probability near zero, as they look legitimate on the available features. The results also rest on about 100 test-set frauds from a two-day window, so they need validating on new data. Future work could be employed to help refine the works. 

## Future work 

Burst analysis 
Fraud may occur in bursts, with several purchases made in quick succession after a card is compromised. Features describing a card's recent history (such as the number of transactions in the last hour) could help detect these, and when one transaction in a burst is flagged, the rest could be reviewed too, at the risk of extra false alarms. While clusstering transaction may be useful to retrospectively class other transactions as fraud, this would not catch one-off frauds or the first transaction in a burst.

Individual Clustering 
Whether a transaction is fraudulent is ultimately defined by the individual cardholder, so it may be more effective to compare each transaction with that person's own history. For example, if a customer usually buys at midday and a purchase occurs at midnight, a z-score against their past behaviour would measure how abnormal it is, and could be added as a feature when training the model. This requires an existing history for each customer, which new customers would lack, and a customer identifier, which this dataset does not include.

Classification verification 
Eleven fraudulent transactions received a predicted probability of zero, and on the most important features they appear to lie within the range of legitimate transactions. This may reflect mislabelled cases, or genuine fraud that mimics normal behaviour, and checking the original records would help distinguish the two.
