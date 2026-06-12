import pandas as pd
from sklearn.linear_model import LinearRegression
import numpy as np

# Load dataset
data = pd.read_csv("historical_data.csv")

# Clean column names
data.columns = data.columns.str.strip()

print("Columns:", data.columns)

predictions = []
accuracies = []

for index, row in data.iterrows():
    try:
        # Convert values safely
        feb = float(row['level_feb_2026'])
        mar = float(row['level_mar_2026'])
        apr = float(row['level_apr_2026'])
        population = float(row['population'])
        quality = float(row['quality_index'])

        # Skip bad rows
        if any(pd.isna([feb, mar, apr, population, quality])):
            predictions.append(np.nan)
            accuracies.append(np.nan)
            continue

        # FEATURES (time + population + quality)
        X = [
            [1, population, quality],
            [2, population, quality],
            [3, population, quality]
        ]

        # TARGET
        y = [feb, mar, apr]

        # Train model
        model = LinearRegression()
        model.fit(X, y)

        # Accuracy
        acc = model.score(X, y)

        # Predict next month (May)
        pred = model.predict([[4, population, quality]])

        predictions.append(pred[0])
        accuracies.append(acc)

    except Exception as e:
        print(f"Error in row {index}: {e}")
        predictions.append(np.nan)
        accuracies.append(np.nan)

# Add new columns
data['Predicted_May_2026'] = predictions
data['Accuracy'] = accuracies

# Save file
data.to_csv("predictions.csv", index=False)

print("✅ Done! predictions.csv generated successfully")