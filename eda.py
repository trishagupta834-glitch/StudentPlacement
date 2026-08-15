import os
import pandas as pd
import matplotlib.pyplot as plt
from config import UPLOAD_FOLDER

TEST_FILENAME = "student_placement_prediction_dataset_2026.csv"
file_path = os.path.join(UPLOAD_FOLDER, TEST_FILENAME)

if not os.path.exists(file_path):
    print(f"Error: Test file not found at '{file_path}'")
    print("Please make sure the file exists in the 'uploads' directory.")
else:
    print(f"Loading data from '{file_path}'...")
    df = pd.read_csv(file_path)
    print("Data loaded successfully. Generating plots...")

    # --- Age Distribution Histogram ---
    plt.figure(figsize=(8, 5))
    plt.hist(df["age"], bins=10, edgecolor="black")
    plt.title("Age Distribution")  # Corrected typo from "Distirbution"
    plt.xlabel("Age")
    plt.ylabel("Frequency")
    plt.show()

    # --- Box Plot of Age ---
    plt.figure(figsize=(8, 5))
    plt.boxplot(df["age"].dropna())
    plt.title("Box Plot of Age")
    plt.ylabel("Age")
    plt.show()

    # --- Branch Distribution Count Plot ---
    plt.figure(figsize=(8, 5))
    df["branch"].value_counts().plot(kind="bar")
    plt.title("Branch Distribution")
    plt.xlabel("Branch")
    plt.ylabel("Number of Students")
    plt.show()

    plt.figure(figsize=(8, 5))
    df["branch"].value_counts().plot(kind="pie", autopct='%1.1f%%')
    plt.title("Branch Distribution")
    plt.ylabel("")  # Hide y-label for pie chart
    plt.show()
