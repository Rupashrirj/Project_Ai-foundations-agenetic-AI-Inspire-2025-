# Smart Iris Flower Classifier using Logistic Regression & Gradio Deployment
# Cleaned and corrected version of the notebook

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import gradio as gr
import requests
import os

# Function to download the dataset if not present
def download_iris_dataset():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    response = requests.get(url)
    with open("IRIS.csv", "w") as f:
        f.write(response.text)
    # Add column names since the raw data doesn't have headers
    df = pd.read_csv("IRIS.csv", header=None)
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    df.to_csv("IRIS.csv", index=False)

# Check if IRIS.csv exists, if not, download it
if not os.path.exists("IRIS.csv"):
    print("Downloading IRIS dataset...")
    download_iris_dataset()

# Load Dataset
df = pd.read_csv("IRIS.csv")
print("Dataset Loaded Successfully!")
print(df.head())

# Data Visualization (EDA)
print("\nDataset Info:")
print(df.info())
print("\nSpecies Distribution:")
print(df['species'].value_counts())

# Visualize distributions
plt.figure(figsize=(12, 8))
for i, column in enumerate(df.columns[:-1]):
    plt.subplot(2, 2, i+1)
    sns.histplot(df[column], kde=True)
    plt.title(f'Distribution of {column}')
plt.tight_layout()
plt.savefig('iris_distributions.png')
# plt.show()  # Commented out to avoid GUI issues in headless environment

# Pairplot to see relationships
sns.pairplot(df, hue='species')
plt.savefig('iris_pairplot.png')
# plt.show()  # Commented out to avoid GUI issues in headless environment

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Correlation Matrix')
plt.savefig('iris_correlation.png')
# plt.show()  # Commented out to avoid GUI issues in headless environment

# Prepare Features and Labels
X = df.drop("species", axis=1)  # Features
y = df["species"].astype("category").cat.codes  # Encode labels to 0,1,2
species_names = df["species"].astype("category").cat.categories

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Logistic Regression Model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
print("\nModel Training Completed!")

# Model Evaluation
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModel Accuracy: {round(accuracy * 100, 2)}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=species_names))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=species_names, yticklabels=species_names)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('iris_confusion_matrix.png')
# plt.show()  # Commented out to avoid GUI issues in headless environment

# Prediction Function for Gradio
def predict_iris(sepal_length, sepal_width, petal_length, petal_width):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    prediction = model.predict(input_data)[0]
    return f"🌸 Predicted Iris Species: {species_names[prediction]}"

# Gradio Interface
iface = gr.Interface(
    fn=predict_iris,
    inputs=[
        gr.Slider(4.0, 8.0, step=0.1, label="Sepal Length (cm)"),
        gr.Slider(2.0, 4.5, step=0.1, label="Sepal Width (cm)"),
        gr.Slider(1.0, 7.0, step=0.1, label="Petal Length (cm)"),
        gr.Slider(0.1, 2.5, step=0.1, label="Petal Width (cm)")
    ],
    outputs=gr.Textbox(label="Prediction"),
    title="🌸 Smart Iris Flower Classifier",
    description="Move the sliders and predict the Iris flower species using Logistic Regression"
)

# Launch the App
if __name__ == "__main__":
    iface.launch()


