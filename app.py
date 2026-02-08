import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="HR Attrition Dashboard", layout="wide")

st.title("📊 HR Employee Attrition Dashboard")

# Load data
df = pd.read_csv("HR Employee Attrition.csv")
df['Attrition'] = df['Attrition'].map({'Yes': 1, 'No': 0})

df.drop(columns=['EmployeeNumber', 'Over18', 'StandardHours'],
        inplace=True, errors='ignore')

df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop('Attrition', axis=1)
y = df_encoded['Attrition']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight='balanced',
    random_state=42
)
model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]

risk_df = X_test.copy()
risk_df['Attrition_Probability'] = y_prob
risk_df['Risk_Level'] = pd.cut(
    risk_df['Attrition_Probability'],
    bins=[0, 0.3, 0.6, 1.0],
    labels=['Low', 'Medium', 'High']
)

# KPIs
col1, col2, col3 = st.columns(3)
col1.metric("Total Employees", df.shape[0])
col2.metric("Attrition Rate (%)", round(y.mean()*100, 2))
col3.metric("High Risk Employees", (risk_df['Risk_Level']=="High").sum())

st.divider()

# Attrition by Department
st.subheader("Attrition by Department")
fig, ax = plt.subplots()
sns.countplot(data=df, x="Department", hue="Attrition", ax=ax)
plt.xticks(rotation=45)
st.pyplot(fig)

# Top Drivers
st.subheader("Top Attrition Drivers")
imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False).head(10)

fig, ax = plt.subplots()
sns.barplot(data=imp, x="Importance", y="Feature", ax=ax)
st.pyplot(fig)
