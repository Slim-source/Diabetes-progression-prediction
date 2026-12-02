import streamlit as st
import joblib

model=joblib.load("diabetes_model.pkl")
scaler=joblib.load("scaler.pkl")

st.set_page_config(page_title="Diabetes progression prediction",page_icon="Hospital")
st.write("Move the sliders to test a new patient. The model predicts how bad diabetes willget in 1 year .")

st.header("Patient Data")

col1,col2=st.columns(2)

with col1:
    age=st.slider("Age",-0.11,0.11,0.02,0.01)
    sex=st.selectbox("Sex",[1,2])
    bmi=st.slider("bmi",-0.10,0.17,0.05,0.01)
    bp=st.slider("Blood pressure(bp)",-0.11,0.13,0.01,0.01)
    s1=st.slider("s1-cholestrol",-0.11,0.18,-0.02,0.01)
   

    with col2:
        s2=st.slider("s2 -LDL",-0.11,0.17,0.03,0.01)
        s3=st.slider("s3 -HDL",-0.11,0.18,-0.01,0.01)
        s4=st.slider("s4 -TCH)",-0.10,0.16,0.02,0.01)
        s5=st.slider("s5 -LTG(Most Important)",-0.12,0.22,0.04,0.01)
        s6=st.slider("s6 -GLUCOSE",-0.11,0.22,-0.01,0.01)

        if st.button("Predict Progression", type="primary"):
            new_patient=[[age,sex,bmi,bp,s1,s2,s3,s4,s5,s6]]
            new_patient_scaled=scaler.transform(new_patient)
            prediction=model.predict(new_patient_scaled)
            st.success(f"Disease progression prediction:{prediction[0]:.1f}")


            st.divider()
            st.metric("Predicted Disease Progression", f"{prediction[0]:.1f}")

            if prediction< 100:
                st.success("The patient is predicted to have a low risk of diabetes progression. Keep up your healthy habits!")
                st.progress(25)
            elif prediction< 180:
                st.warning("The patient is predicted to have a moderate risk of diabetes progression. Consider consulting the Doctor")
                st.progress(55)
            else:
                st.error("The patient is predicted to have a high risk of diabetes progression. Please consult the Doctor immediately!")
                st.progress(90)

            st.caption("Range in dataset: 25 (Healthiest) to 356 (sickest). Average is -152.")
        st.divider()
        st.write("Try it:Set all sliders Low for Healthy (should get -75), set all High for High Risk (should get -273).")
            
