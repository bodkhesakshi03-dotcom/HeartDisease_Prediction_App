# Q1: Load and preprocess dataset
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("heart.csv")

# Separate features and target
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"]

# Encode categorical columns (if any)
X = pd.get_dummies(X, drop_first=True)

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Dataset loaded and preprocessed successfully!")





# Q2: Train-test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=42
)

print("Shapes:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)





# Q3: Train Logistic Regression
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

print("Model trained successfully!")






# Q4: Predictions
y_pred = model.predict(X_test)

print("First 10 Actual values:", y_test[:10].values)
print("First 10 Predicted values:", y_pred[:10])





# Q5: Confusion Matrix
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)





# Q6: Evaluation Metrics
from sklearn.metrics import classification_report

print("Classification Report:\n", classification_report(y_test, y_pred))




# Q7: Save model and preprocessing objects

import joblib

joblib.dump(model, "heart_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns, "columns.pkl")

print("Model and objects saved successfully!")





import pandas as pd
import joblib

# Load saved objects
loaded_model = joblib.load("heart_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")
loaded_columns = joblib.load("columns.pkl")

# Check columns
print(list(loaded_columns))






import pandas as pd
import joblib

# Load saved objects
loaded_model = joblib.load("heart_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")
loaded_columns = joblib.load("columns.pkl")

sample_values = [52, 125, 212, 0, 168, 1.0, 1, 0, 1, 0, 1, 0, 1, 0, 1]

# Convert to DataFrame with same columns
sample = pd.DataFrame([sample_values], columns=loaded_columns)

# Preprocess sample
sample_scaled = loaded_scaler.transform(sample)

# Predict
prediction = loaded_model.predict(sample_scaled)
print("Prediction:", "Heart Disease" if prediction[0]==1 else "No Heart Disease")



