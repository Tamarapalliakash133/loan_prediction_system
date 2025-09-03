import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import GridSearchCV
import streamlit as st

warnings.filterwarnings("ignore")


a = pd.read_csv("loan_dataset.csv")
a.columns = a.columns.str.strip()


for col in a.select_dtypes(include="object"):
    a[col] = a[col].str.strip()


label = LabelEncoder()
label1 = LabelEncoder()
label2 = LabelEncoder()

a["loan_status"] = label.fit_transform(a["loan_status"])
a["education"] = label1.fit_transform(a["education"])
a["self_employed"] = label2.fit_transform(a["self_employed"])


x = a.iloc[:, 1:-1]
y = a["loan_status"]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=10)


stand = StandardScaler()
x_train = stand.fit_transform(x_train)
x_test = stand.transform(x_test)


neig = KNeighborsClassifier()
neig.fit(x_train, y_train)


params = {
    "weights": ["uniform", "distance"],
    'n_neighbors': [3, 5, 7, 9, 11],
    "algorithm": ["auto", "ball_tree", "kd_tree"]
}
grid = GridSearchCV(estimator=neig, param_grid=params, cv=5, scoring="accuracy")
grid.fit(x_train, y_train)


st.title("Loan Approval Prediction")

st.sidebar.header("Enter Applicant Details")


dependents = st.sidebar.number_input("Dependents", min_value=0, max_value=10, value=3)
education = st.sidebar.selectbox("Education", ["Graduate", "Not Graduate"])
self_employed = st.sidebar.selectbox("Self Employed", ["Yes", "No"])
app_income = st.sidebar.number_input("Applicant Income")
coapp_income = st.sidebar.number_input("Coapplicant Income")
loan_amount = st.sidebar.number_input("Loan Amount")
loan_term = st.sidebar.number_input("Loan Term (in days)")
credit_history = st.sidebar.number_input("Credit History")
property_area = st.sidebar.number_input("Property Area")


if st.button("Predict Loan Status"):
    user_input = [[dependents, label1.transform([education])[0], label2.transform([self_employed])[0],
                   app_income, coapp_income, loan_amount, loan_term, credit_history, property_area]]
    
    user_input_scaled = stand.transform(user_input)
    prediction = grid.predict(user_input_scaled)
    final_prediction = label.inverse_transform(prediction)
    
    st.success(f"Loan Status Prediction: {final_prediction[0]}")
