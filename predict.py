import pandas as pd
import sklearn
import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

data=load_diabetes()
X=data.data
y=data.target




# print("Target variables:",y.shape)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.33,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

# model=Ridge(alpha=10.0)
model=RandomForestRegressor(n_estimators=200,)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
MSE=mean_squared_error(y_test,y_pred)
R2=r2_score(y_test,y_pred)
print(f"mean_squared_error: {MSE:.3f}")
print(f"r2_score:{R2* 100:.3f}%")



import joblib
joblib.dump(model,"diabetes_model.pkl",compress=3)
joblib.dump(scaler,"scaler.pkl",compress=3)
print("scaler saved!")
model=joblib.load("diabetes_model.pkl")




import joblib
model=joblib.load("diabetes_model.pkl")

scaler=joblib.load("scaler.pkl")

print("Enter patient data(already scaled values from diabetes dataset):")
age=float(input("Age: "))
sex=float(input("Sex(1-male,2=female): "))
bmi=float(input("bmi: "))
bp=float(input("bp: "))
s1=float(input("s1: "))
s2=float(input("s2: "))
s3=float(input("s3: "))
s4=float(input("s4: "))
s5=float(input("s5: "))
s6=float(input("s6: "))

new_patient=[[age,sex,bmi,bp,s1,s2,s3,s4,s5,s6]]
# new_patient=[[0.02,1,0.05,0.01,-0.02,0.03,-0.01,0.02,0.04,-0.01]]

new_patient_scaled=scaler.transform(new_patient)
prediction=model.predict(new_patient_scaled)
print(f"Disease progression prediction:{prediction[0]:.1f}")
