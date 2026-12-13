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

The correlation matrix shows that V1 to V28 are uncorrelated with one another, as expected for PCA components. The time variables are correlated with each other, since they derive from the same variable, so we removed the redundant Time_day_hour. No feature is strongly linearly correlated with Class, although the importance analysis later shows that several are informative.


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
