import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

st.title("CodeAlpha - Heart Disease Prediction")
st.write("Enter patient data to predict heart disease risk")

# Load and clean data
df = pd.read_csv("heart.csv")
df.replace('?', pd.NA, inplace=True)
df.dropna(inplace=True)
df['sex'] = df['sex'].map({'Male': 1, 'Female': 0})
df = pd.get_dummies(df, columns=['cp', 'slope', 'ca', 'thal', 'restecg'], drop_first=True)

X = df.drop(["num", "id", "dataset"], axis=1) 
y = df["num"]
y = (y > 0).astype(int)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
model = SVC(kernel='rbf', C=1, gamma='scale', random_state=42)
model.fit(X_train_scaled, y_train)

# Create inputs with better labels
st.subheader("Patient Information")
input_data = {}

col1, col2 = st.columns(2)
with col1:
    input_data['age'] = st.number_input("Age", 1, 120, 50)
    input_data['sex'] = st.selectbox("Sex", [0, 1], format_func=lambda x: "Female" if x==0 else "Male")
    input_data['trestbps'] = st.number_input("Resting Blood Pressure", 50, 200, 120)
    input_data['chol'] = st.number_input("Cholesterol", 100, 600, 200)
    
with col2:
    input_data['fbs'] = st.selectbox("Fasting Blood Sugar > 120", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    input_data['thalch'] = st.number_input("Max Heart Rate", 50, 250, 150)
    input_data['exang'] = st.selectbox("Exercise Induced Angina", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
    input_data['oldpeak'] = st.number_input("ST Depression", 0.0, 10.0, 1.0)

st.subheader("Test Results")
# Auto-create inputs for all dummy columns
dummy_cols = [col for col in X.columns if col not in ['age','sex','trestbps','chol','fbs','thalch','exang','oldpeak']]
cols = st.columns(4)
for i, col in enumerate(dummy_cols):
    with cols[i % 4]:
        input_data[col] = st.selectbox(col.replace('_',' ').title(), [0, 1])

if st.button("Predict", type="primary"):
    data = [[input_data[col] for col in X.columns]]
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)
    
    if prediction[0] == 1:
        st.error("⚠️ Heart Disease Detected")
        st.write("Please consult a healthcare professional for further evaluation.")
    else:
        st.success("✅ No Heart Disease Detected")
        st.write("Continue maintaining a healthy lifestyle.")
