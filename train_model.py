import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# Load dataset and handle 'null' values
df = pd.read_csv('recyclability_dataset.csv', na_values=['null', ''])

# Fill missing numeric values
numeric_cols = ['Weight']
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

# Fill missing categorical values
categorical_cols = ['Material_Type', 'Packaging_Type', 'Plastic_Type']
for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# Encode categorical variables
from sklearn.preprocessing import LabelEncoder
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Features & Target
X = df[['Material_Type', 'Weight', 'Packaging_Type', 'Plastic_Type']]
y = df['Recyclable']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Save trained model
joblib.dump(model, 'recyclability_model.pkl')
print("✅ Model saved as 'recyclability_model.pkl'")
