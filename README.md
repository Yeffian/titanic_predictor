# Titanic Predictor

A PyTorch binary classification model that predicts who survived and died on the Titanic ship crash based on the following factors:
- Ticket Class (Pclass)
- Sex
- Age
- Number of siblings/spouses (SibSp)
- Number of parents/children (Parch)
- Fare
- Point of Embarkation

Uses Streamlit as a frontend to display the results

Dataset: 

## How to use
- Download the [dataset](https://www.kaggle.com/datasets/yasserh/titanic-dataset/) from Kaggle using the CLI or the kaggle python library.
- Download necessary dependencies with
`pip3 install streamlit pytorch pandas numpy`
- Ensure the csv is in the working directory of prediction.py
- Run the main file using 
`streamlit run main.py`
The Streamlit app will not render before the model finishes training.

To change the hyperparameters of the model, the `EPOCHS` and `LR` constants can be modified.
