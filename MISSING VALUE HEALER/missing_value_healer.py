import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def reconstruct_dataset(file_path):

    # Load dataset
    data = pd.read_csv(file_path)
    print("Dataset Loaded Successfully")

    # Find numeric columns
    numeric_columns = data.select_dtypes(include=np.number).columns

    # Find columns with missing values
    columns_with_missing = []

    for col in numeric_columns:
        if data[col].isna().sum() > 0:
            columns_with_missing.append(col)

    # Check if missing values exist
    if len(columns_with_missing) == 0:
        print("No missing values found in numeric columns")
        return data

    reconstructed_data = data.copy()

    # Process each column with missing values
    for column in columns_with_missing:

        print("\nProcessing column:", column)

        sensor_data = reconstructed_data[column]

        missing_count = sensor_data.isna().sum()

        print("Missing values found:", missing_count)

        sigma_global = sensor_data.std()

        # Apply reconstruction
        for i in range(len(sensor_data)):

            if pd.isna(sensor_data.iloc[i]):

                start = max(0, i-5)

                local_mean = sensor_data.iloc[start:i].mean()

                predicted_value = local_mean + (0.2 * sigma_global)

                reconstructed_data.loc[i, column] = predicted_value

        reconstructed_data[column] = sensor_data

        print("Reconstruction completed for column:", column)

        # Visualization
        plt.figure(figsize=(10,5))

        plt.plot(data[column], label="Original Data")

        plt.plot(sensor_data, label="Reconstructed Data")

        plt.legend()

        plt.title(f"Original vs Reconstructed ({column})")

        plt.xlabel("Index")

        plt.ylabel(column)

        plt.show()

    # Save reconstructed dataset
    reconstructed_data.to_csv("reconstructed_output.csv", index=False)

    print("\nReconstructed dataset saved as reconstructed_output.csv")

    return reconstructed_data
