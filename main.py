#determinging how much chance a person has to survive titanic 
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV  
from sklearn.preprocessing import MinMaxScaler  
from sklearn.neighbors import KNeighborsClassifier 
from sklearn.metrics import accuracy_score, confusion_matrix 

import matplotlib.pyplot as plt
import seaborn as sns

# Fill missing Age values based on passenger class median
def fill_missing_ages(df):
    age_fill_map={}
    for pclass in df["Pclass"].unique():
        if pclass not in age_fill_map:
            age_fill_map[pclass]=df[df["Pclass"]==pclass]["Age"].median()
    
    df["Age"]=df.apply(lambda row: age_fill_map[row["Pclass"]] if pd.isnull(row["Age"]) else row["Age"],axis=1)

# Data preprocessing
def preprocess_data(df):

    fill_missing_ages(df)

    # drop unnecessary columns
    df.drop(
    columns=["PassengerId", "Name", "Ticket", "Cabin"],
    inplace=True
    )
    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    #convert gender
    df["Sex"]=df["Sex"].map({'male':1,'female':0})
    df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

    #feature engineering
    df["FamilySize"]=df["SibSp"]+df["Parch"]

    df["Isalone"]=np.where(df["FamilySize"]==0,1,0)

    df["Agebins"]=pd.cut(df["Age"], bins=[0,12,25,40,60, np.inf], labels=False)
    df["Agebins"] = df["Agebins"].fillna(df["Agebins"].median())

    df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)
    

    return df

# Hyperparameter tuning
def tune_model(X_train, y_train):
    param_grid = {
        "n_neighbors": range(1, 21),
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan", "minkowski"]
    }

    model = KNeighborsClassifier()

    grid_search = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    return grid_search.best_estimator_

#main program

data=pd.read_csv("tested.csv")
data=preprocess_data(data)

X=data.drop(columns="Survived")
y=data["Survived"]

X_train, X_test, y_train, y_test = train_test_split( X, y, test_size=0.2, random_state=42)
scaler=MinMaxScaler()  
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

best_model = tune_model(X_train, y_train)

def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)
    return accuracy, matrix

accuracy, matrix = evaluate_model(best_model, X_test, y_test)

print(f"Accuracy: {accuracy * 100:.2f}%")
print("Confusion Matrix:")
print(matrix)


