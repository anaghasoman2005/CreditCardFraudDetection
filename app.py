
from flask import Flask, render_template, request
import joblib
import csv
import numpy as np

app = Flask(__name__)

# Load trained XGBoost model and scaler
model = joblib.load('model/xgboost_model.pkl')
scaler = joblib.load('model/scaler.pkl')


# Home page
@app.route('/')
def home():
    return render_template('index.html')


# Fraud prediction
@app.route('/predict', methods=['POST'])
def predict():

    file = request.files.get('file')

    if not file or file.filename == '':
        return "Please select a CSV file."

    if not file.filename.lower().endswith('.csv'):
        return "Please upload a CSV file."

    try:
        # Read uploaded CSV file
        content = file.stream.read().decode('utf-8-sig').splitlines()
        reader = csv.DictReader(content)

        predictions = []

        # Required transaction columns
        required_columns = (
            ['Time'] +
            [f'V{i}' for i in range(1, 29)] +
            ['Amount']
        )

        # Check CSV columns
        if not reader.fieldnames or not all(
            col in reader.fieldnames for col in required_columns
        ):
            return "Invalid CSV file. Please upload the correct transaction dataset."

        # Process transactions
        for row in reader:

            values = [
                float(row[col]) for col in required_columns
            ]

            # Scale Time and Amount
            scaled_values = scaler.transform(
                [[values[0], values[29]]]
            )

            values[0] = scaled_values[0][0]
            values[29] = scaled_values[0][1]

            predictions.append(values)

        if not predictions:
            return "The uploaded CSV file contains no transactions."

        # Predict using XGBoost
        results = model.predict(np.array(predictions))

        # Calculate results
        fraud_count = int(np.sum(results == 1))
        genuine_count = int(np.sum(results == 0))
        total = len(results)

        # Calculate fraud percentage
        fraud_percentage = round(
            (fraud_count / total) * 100, 2
        )

        # Display results page
        return render_template(
            'results.html',
            total=total,
            fraud=fraud_count,
            genuine=genuine_count,
            fraud_percentage=fraud_percentage,
            predictions=results.tolist()
        )

    except Exception as e:
        return f"Error processing file: {e}"


# Model status
@app.route('/model-status')
def model_status():
    return "XGBoost Model Loaded Successfully!"


if __name__ == '__main__':
    app.run(debug=True)
