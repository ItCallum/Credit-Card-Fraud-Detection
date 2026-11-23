# Credit Card Fraud Detection
Data from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/data

Due to the nature of my PhD I am unable to share the data and projects that I have worked, please take this project as an example of my work with datasets that are unbalanced.

## Context

It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase. 
This project aims to show how to deal with imlanced datasets to discover meaningful differences.

## The data 

The dataset contains transactions made by credit cards in September 2013 by European cardholders.
This dataset presents transactions that occurred in two days, where we have 492 frauds out of 284,807 transactions. The dataset is highly unbalanced, the positive class (frauds) account for 0.172% of all transactions.

Due to the imbalance of the data, any model can simply predict "not fraud" every time to scores about 99.8% accuracy. This highlights the need for other approaches. 
