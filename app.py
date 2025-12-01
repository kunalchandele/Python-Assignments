import streamlit as st
import pandas as pd
import pickle

model = pickle.load(open("logistic_model.pkl","rb"))

st.title("Titanic Survival Prediction")

pclass = st.selectbox("Passenger Class",[1,2,3])
sex = st.selectbox("Sex",["male","female"])
age = st.number_input("Age",0,100,25)
sibsp = st.number_input("Siblings/Spouses",0,10,0)
parch = st.number_input("Parents/Children",0,10,0)
fare = st.number_input("Fare",0.0,1000.0,32.0)
embarked = st.selectbox("Embarked",["C","Q","S"])

sex = 1 if sex=="female" else 0
embarked_dict = {"C":0,"Q":1,"S":2}
embarked = embarked_dict[embarked]

input_df = pd.DataFrame({"Pclass":[pclass],"Sex":[sex],"Age":[age],
                         "SibSp":[sibsp],"Parch":[parch],"Fare":[fare],
                         "Embarked":[embarked]})

if st.button("Predict"):
    pred = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]
    st.success(f"Survive ({prob:.2f})") if pred==1 else st.error(f"Not Survive ({1-prob:.2f})")
