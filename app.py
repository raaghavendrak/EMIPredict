import streamlit as st
import pandas as pd
import xgboost as xgb
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

st.title("Loan Approval System")

#fetch data
df_emi = pd.read_csv(r"Data/emi_prediction_final.csv.gz")

#scale the data
scalar = StandardScaler()

scaling_cols = ['age', 'monthly_salary',
       'years_of_employment', 'credit_score', 
       'debt_to_income', 'expense_to_income', 'liquid_amt', 'liquidity_ratio',
       'emi_buffer_ratio', 'proposed_monthly_emi']

df_emi[scaling_cols] = scalar.fit_transform( df_emi[scaling_cols])
# df_emi['max_monthly_emi'] = np.log1p(df_emi['max_monthly_emi'])

X = df_emi.drop(['emi_eligibility', 'max_monthly_emi'], axis=1)

st.header('Loan Approval AI System')
st.subheader('Applicant Details')
col1, col2, col3, col4 = st.columns(4)
#Feature selection on sidebar
def get_user_input():
    user_data = pd.DataFrame(columns=X.columns)
    with col1:
        age = st.number_input('Age', min_value=18, max_value=70, step=1, value=25)

        options = ['Male','Female']
        gender = options.index(st.selectbox('Gender', options))
        options = ['Married','Single']
        marital_status = options.index(st.selectbox('Marital Status',options))
        options = ['High School','Graduate','Professional','Post Graduate']
        education = float(options.index(st.selectbox('Education',options)))
        options = ['Rented','Family','Own']
        house_type = options.index(st.selectbox('House Type',options))
    with col2:
        options = ['Self-employed','Private','Government']
        employment_type = float(options.index(st.selectbox('Employment Type', options)))

        options = ['Startup','Small','Mid-size','Large Indian','MNC']
        company_type = float(options.index(st.selectbox('Company Type',options)))

        monthly_salary = st.number_input('Monthly Salary', min_value=0, max_value=500000, step=1, value=20000)
        years_of_employment = st.number_input('Years of experience', min_value=0, max_value=50, step=1, value=2)
        monthly_expense = st.number_input('Monthly Expense', min_value=0, max_value=200000, step=1000, value=10000)
    with col3:
        options = ['No','Yes']
        existing_loans = options.index(st.radio("Loan exists",options, horizontal=True))
        
        existing_EMI = st.number_input('Existing EMI', min_value=0, max_value=50000, step=1, value=0)
        liquid_amt = st.number_input('Liquidity/Assets', min_value=0, max_value=2000000, step=1000, value=0)
    with col4:
        credit_score = st.number_input('Credit Score', min_value=300, max_value=850, step=1, value=650)
        options = ['Home Appliances','Personal Loan','E-commerce Shopping','Education','Vehicle']
        emi_scenario =  st.selectbox('Emi Scenario',options)

        requested_amt = st.number_input('Requested amount', min_value=0, max_value=2000000, step=1000, value=50000)
        tenure = st.number_input('Tenure', min_value=0, max_value=60, step=1, value=12)
    proposed_monthly_emi = requested_amt/tenure
    expense_to_income = round((monthly_expense/monthly_salary)*100,2)
    debt_to_income = 0 
    if existing_EMI > 0:
        debt_to_income =round((existing_EMI/monthly_salary)*100,2)
    
    liquidity_ratio = 0
    if liquid_amt > 0:
        liquidity_ratio = round((liquid_amt/monthly_expense)*100,2)

    emi_buffer_ratio = round((monthly_salary - monthly_expense)*100/monthly_salary, 2)

    Education_EMI = HomeAppliances_EMI = Personal_EMI = Vehicle_EMI = 0
    if emi_scenario == 'Home Appliances':
        HomeAppliances_EMI = 1
    elif emi_scenario == 'Personal Loan':
        Personal_EMI = 1
    elif emi_scenario == 'Education':
        Education_EMI = 1
    elif emi_scenario == 'Vehicle':
        Vehicle_EMI = 1

    #scale the data
    data = {"age": age,"gender": gender,"marital_status":marital_status,"education":education,"monthly_salary":monthly_salary,"employment_type":employment_type,"years_of_employment":years_of_employment,"company_type":company_type,"house_type":house_type,"existing_loans":existing_loans,"credit_score":credit_score,"debt_to_income":debt_to_income,"expense_to_income":expense_to_income,"liquid_amt":liquid_amt,"liquidity_ratio":liquidity_ratio,"emi_buffer_ratio":emi_buffer_ratio,"proposed_monthly_emi":proposed_monthly_emi,"Education EMI": Education_EMI,"Home Appliances EMI": HomeAppliances_EMI,"Personal Loan EMI": Personal_EMI,"Vehicle EMI":Vehicle_EMI}
    data_reg = {"const": 1,"age": age,"gender": gender,"marital_status":marital_status,"education":education,"monthly_salary":monthly_salary,"employment_type":employment_type,"years_of_employment":years_of_employment,"company_type":company_type,"house_type":house_type,"existing_loans":existing_loans,"credit_score":credit_score,"debt_to_income":debt_to_income,"expense_to_income":expense_to_income,"liquid_amt":liquid_amt,"liquidity_ratio":liquidity_ratio,"emi_buffer_ratio":emi_buffer_ratio,"proposed_monthly_emi":proposed_monthly_emi,"Education EMI": Education_EMI,"Home Appliances EMI": HomeAppliances_EMI,"Personal Loan EMI": Personal_EMI,"Vehicle EMI":Vehicle_EMI}
    user_data = pd.DataFrame(data, index=[0])
    user_data_reg = pd.DataFrame(data_reg, index=[0])

    user_data[scaling_cols] = scalar.transform(user_data[scaling_cols])
    user_data_reg[scaling_cols] = scalar.transform(user_data_reg[scaling_cols])
    return user_data, user_data_reg

@st.cache_resource
def get_model(reg = 0):
    if reg==0:
        model = joblib.load(r"Model/reg_model.pkl")
    else:
        model = joblib.load(r"Model/cls_model.pkl")
    return model

user_data, user_data_reg = get_user_input()

target_names = ['Eligible','High_Risk','Not_Eligible']

if st.button("Predict"):
    cls_model = get_model(1)
    if cls_model == None:
        print('Could not load classification model')

    eligibility = cls_model.predict(user_data.iloc[[0]])
    st.write(f"Loan eligibility: {target_names[eligibility[0]]}")

    if target_names[eligibility[0]] == 'Eligible':
        reg_model = get_model(0)
        if reg_model == None:
            print('Could not load regression model')
        prediction = reg_model.predict(user_data_reg.iloc[[0]])
        amt = round(np.expm1(prediction[0]), 2)
        st.write(f"Max EMI approval amount Rs.: {amt }")




