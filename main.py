import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import(
accuracy_score,
precision_score,
recall_score,
f1_score,
confusion_matrix,
classification_report,
roc_auc_score,
roc_curve,
log_loss
)
df=pd.read_csv("online_shoppers_intention.csv")
print("first five rows")
print(df.head())
print("\nDATASET SHAPE")
print(df.shape)
print("\nDATASET INFORMATION")
df.info()
print("\nSTATISTICAL SUMMARY")
print(df.describe(include="all"))
print("\nMISSING VALUES")
print(df.isnull().sum())
df = df.drop_duplicates()
for col in df.columns:
    if df[col].dtype == "object":
        df[col] =df[col].fillna(df[col].mode()[0])
    else:
        df[col]=df[col].fillna(df[col].median())
print("\nDATA AFTER CLEANING")
print(df.shape)

print("\nPURCHASE DISTRIBUTION")
print(df["Revenue"].value_counts())

plt.figure(figsize=(7,5))
sns.countplot(data=df,x="Revenue")
plt.title("Customer Purchase Distribution")
plt.xlabel("Purchase (False=No,True=Yes)")
plt.ylabel("Number Of Customers")
plt.grid(axis="y",alpha=0.3)
plt.show()

X=df.drop("Revenue",axis=1)
y=df["Revenue"]
print("\nFeatures")
print(X.head())
print("\nTarget")
print(y.head())

label_encoder={}
categorical_columns=X.select_dtypes(
    include=["object"]).columns
for col in categorical_columns:
    encoder=LabelEncoder()
    X[col]=encoder.fit_transform(X[col].astype(str))
    label_encoder[col]=encoder
target_encoder=LabelEncoder()
y=target_encoder.fit_transform(y)
print("\nENCODED FEATURES")
print(X.head())
print("\nENCODED TARGET")
print(y[:10])
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.20,
    random_state=42,
    stratify=y)
print("\nTRAINING DATA SHAPE:", X_train.shape)
print("TESTING DATA SHAPE:", X_test.shape)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("\nFEATURE SCALING COMPLETED")
model=LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42)
model.fit(X_train_scaled,y_train)
print("\nMODEL TRAINING COMPLETED")
y_pred=model.predict(X_test_scaled)
y_prob=model.predict_proba(X_test_scaled)[:,1]
print("\nACTUAL VALUES")
print(y_test[:10])
print("\nPREDICTED VALUES")
print(y_pred[:10])
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)
loss = log_loss(y_test, y_prob)
print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1 Score :", round(f1, 4))
print("ROC-AUC  :", round(roc_auc, 4))
print("Log Loss :", round(loss, 4))

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Purchase", "Purchase"]
))
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Purchase", "Purchase"],
    yticklabels=["No Purchase", "Purchase"]
)
plt.title("Confusion Matrix")
plt.xlabel("Predicted Values")
plt.ylabel("Actual Values")
plt.show()

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
plt.figure(figsize=(7, 5))
plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {roc_auc:.2f})"
)
plt.plot([0, 1], [0, 1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid()
plt.show()
coefficients = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": model.coef_[0]
})

coefficients = coefficients.sort_values(
    by="Coefficient",
    ascending=False
)

print("\nMODEL COEFFICIENTS")
print(coefficients)

plt.figure(figsize=(10, 7))
sns.barplot(
    data=coefficients,
    x="Coefficient",
    y="Feature"
)

plt.title("Logistic Regression Coefficients")
plt.xlabel("Coefficient Value")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

print("\n========== NEW CUSTOMER PREDICTION ==========")

new_customer = X.iloc[[0]].copy()

new_customer_scaled = scaler.transform(new_customer)

prediction = model.predict(new_customer_scaled)

probability = model.predict_proba(
    new_customer_scaled
)[0][1]

print("Purchase Probability:", round(probability * 100, 2), "%")

if prediction[0] == 1:
    print("Prediction: Customer will purchase")
else:
    print("Prediction: Customer will not purchase")
