import prediction
import streamlit as st
import pandas as pd

# print(prediction.predict(1, 0, 2, 0, 0, 10, 1))
st.title("Passenger Information Form")

with st.form("passenger_form"):
    st.subheader("Enter passenger details (all numeric)")

    pclass = st.number_input("Pclass (e.g., 1, 2, 3)", min_value=1, max_value=3, step=1)
    sex = st.number_input("Sex (0 = female, 1 = male)", min_value=0, max_value=1, step=1)
    age = st.number_input("Age", min_value=0.0, max_value=120.0)
    sibsp = st.number_input("SibSp (Number of siblings/spouses aboard)", min_value=0, step=1)
    parch = st.number_input("Parch (Number of parents/children aboard)", min_value=0, step=1)
    fare = st.number_input("Fare", min_value=0.0)
    embarked = st.number_input("Embarked (0 = S, 1 = C, 2 = Q)", min_value=0, max_value=2, step=1)

    submitted = st.form_submit_button("Submit")

    if submitted:
        st.success("Form submitted!")
        st.write("### Entered Values")
        st.write({
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked
        })

    prob_survived = prediction.predict(pclass, sex, age, sibsp, parch, fare, embarked)
    prob_died = 1 - prob_survived
    df = pd.DataFrame({
        "Outcome": ["Died", "Survived"],
        "Probability": [prob_died, prob_survived]
    })
    st.write('## Model Prediction')
    st.bar_chart(df.set_index("Outcome"))
