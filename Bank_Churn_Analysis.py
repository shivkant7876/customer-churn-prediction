"""
Bank Customer Churn Analysis
Author: Data Analyst Portfolio Project

This script performs:
- Data loading
- Data cleaning
- Exploratory Data Analysis (EDA)
- Churn analysis
- Customer segmentation
- Visualization
- Basic ML model for churn prediction

Dataset:
Bank_Churn_Classification_Dataset.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier


# -----------------------------
# 1. Load Dataset
# -----------------------------

df = pd.read_csv("Bank_Churn_Classification_Dataset.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Records:")
print(df.head())


# -----------------------------
# 2. Basic Information
# -----------------------------

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())


# -----------------------------
# 3. Data Cleaning
# -----------------------------

df.drop_duplicates(inplace=True)

df.columns = df.columns.str.strip()

print("\nAfter Cleaning:")
print(df.shape)


# -----------------------------
# 4. Churn Analysis
# -----------------------------

target = "Exited"

print("\nChurn Distribution:")
print(df[target].value_counts())


churn_rate = df[target].mean()*100

print(f"\nChurn Rate: {churn_rate:.2f}%")


# -----------------------------
# 5. Visual Analysis
# -----------------------------

plt.figure(figsize=(6,4))
sns.countplot(x=target, data=df)
plt.title("Customer Churn Distribution")
plt.show()



# Geography Analysis

if "Geography" in df.columns:

    geo = df.groupby("Geography")[target].mean()*100

    print("\nChurn Rate by Geography:")
    print(geo)


    geo.plot(
        kind="bar",
        figsize=(7,4),
        title="Churn Rate by Country"
    )

    plt.ylabel("Churn %")
    plt.show()



# Age Analysis

if "Age" in df.columns:

    df["Age_Group"] = pd.cut(
        df["Age"],
        bins=[0,30,45,60,100],
        labels=[
            "Young",
            "Adult",
            "Senior",
            "Old"
        ]
    )


    age_churn = df.groupby("Age_Group",
                           observed=False)[target].mean()*100


    print("\nAge Group Churn:")
    print(age_churn)


    age_churn.plot(
        kind="bar",
        figsize=(7,4),
        title="Churn by Age Group"
    )

    plt.ylabel("Churn %")
    plt.show()



# Product Usage Analysis

if "NumOfProducts" in df.columns:

    product_churn = df.groupby(
        "NumOfProducts"
    )[target].mean()*100


    print("\nProduct Based Churn:")
    print(product_churn)



# Active Member Analysis

if "IsActiveMember" in df.columns:

    active = df.groupby(
        "IsActiveMember"
    )[target].mean()*100


    print("\nActive Member Churn:")
    print(active)



# -----------------------------
# 6. Feature Preparation
# -----------------------------

data = df.copy()


encoder = LabelEncoder()


for col in data.select_dtypes(include="object"):

    data[col] = encoder.fit_transform(
        data[col]
    )



X = data.drop(
    columns=[target],
    errors="ignore"
)

y = data[target]


# Remove unnecessary columns

X = X.select_dtypes(
    include=np.number
)


# -----------------------------
# 7. Train Test Split
# -----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)



# -----------------------------
# 8. Logistic Regression Model
# -----------------------------

lr = LogisticRegression()

lr.fit(
    X_train,
    y_train
)


lr_pred = lr.predict(X_test)


print("\nLogistic Regression Accuracy:")
print(
    accuracy_score(
        y_test,
        lr_pred
    )
)


print(
    classification_report(
        y_test,
        lr_pred
    )
)



# -----------------------------
# 9. Random Forest Model
# -----------------------------

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


rf.fit(
    X_train,
    y_train
)


rf_pred = rf.predict(X_test)


print("\nRandom Forest Accuracy:")
print(
    accuracy_score(
        y_test,
        rf_pred
    )
)


print(
    classification_report(
        y_test,
        rf_pred
    )
)



# Confusion Matrix

cm = confusion_matrix(
    y_test,
    rf_pred
)


sns.heatmap(
    cm,
    annot=True,
    fmt="d"
)


plt.title(
    "Random Forest Confusion Matrix"
)

plt.xlabel(
    "Predicted"
)

plt.ylabel(
    "Actual"
)

plt.show()



# -----------------------------
# 10. Feature Importance
# -----------------------------

importance = pd.DataFrame({

    "Feature":X.columns,

    "Importance":
    rf.feature_importances_

})


importance = importance.sort_values(
    by="Importance",
    ascending=False
)


print("\nTop Factors Affecting Churn:")
print(importance.head(10))


plt.figure(figsize=(8,5))

sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)


plt.title(
    "Top Churn Influencing Features"
)

plt.show()


print("\nAnalysis Completed Successfully")
