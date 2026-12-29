import pandas as pd

cols = ["loan_amnt", "term", "int_rate", "grade", "annual_inc",
        "purpose", "dti", "loan_status"]

df = pd.read_csv("accepted_2007_to_2018Q4.csv.gz",
                 usecols=cols, nrows=200000)

# keep only finished loans
df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()

# 1 = defaulted, 0 = paid
df["default"] = (df["loan_status"] == "Charged Off").astype(int)

print("Overall default rate:", round(df["default"].mean() * 100, 1), "%")

# default rate by grade (A = safest, G = riskiest)
by_grade = df.groupby("grade")["default"].mean() * 100
print(by_grade.round(1))
import matplotlib.pyplot as plt

by_grade.plot(kind="bar", color="steelblue")
plt.title("Default Rate by Loan Grade")
plt.xlabel("Grade (A = safest, G = riskiest)")
plt.ylabel("Default rate (%)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("default_by_grade.png")
plt.show()
# default rate by loan purpose
by_purpose = (df.groupby("purpose")["default"].mean() * 100).sort_values()
print(by_purpose.round(1))

plt.figure(figsize=(9, 6))
by_purpose.plot(kind="barh", color="steelblue")
plt.title("Default Rate by Loan Purpose")
plt.xlabel("Default rate (%)")
plt.ylabel("")
plt.tight_layout()
plt.savefig("default_by_purpose.png")
plt.show()
print(df["purpose"].value_counts())

counts = df["purpose"].value_counts()
keep = counts[counts >= 500].index
df_clean = df[df["purpose"].isin(keep)]

final = (df_clean.groupby("purpose")["default"].mean() * 100).sort_values()
print(final.round(1))

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, roc_auc_score

# prepare data for the model
m = df_clean.dropna().copy()
m["term"] = m["term"].str.extract(r"(\d+)").astype(int)
m["grade"] = m["grade"].map({"A":1,"B":2,"C":3,"D":4,"E":5,"F":6,"G":7})
m = pd.get_dummies(m, columns=["purpose"], drop_first=True)

X = m.drop(columns=["loan_status", "default"])
y = m["default"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# class_weight="balanced" handles the 80/20 imbalance
model = make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=2000, class_weight="balanced"))
model.fit(X_train, y_train)

pred = model.predict(X_test)
prob = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, pred))
print("AUC:", round(roc_auc_score(y_test, prob), 3))
coefs = pd.Series(model[-1].coef_[0], index=X.columns).sort_values()
print(coefs.round(2))
coefs = pd.Series(model[-1].coef_[0], index=X.columns).sort_values()
print(coefs.round(2))
df_clean.to_csv("loans_clean.csv", index=False)
