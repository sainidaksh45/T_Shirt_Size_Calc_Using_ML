from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load saved scaler and model
scaler = joblib.load('scaler.joblib')
model = joblib.load('ensemble_model.joblib')

# Map label indices back to size names
label_map_reverse = {0: "Small", 1: "Medium", 2: "Large"}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form (not JSON)
        features = [
            float(request.form['Height_cm']),
            float(request.form['Weight_kg']),
            float(request.form['Age']),
            float(request.form['Daily_Calorie_Intake']),
            float(request.form['Steps_per_Day'])
        ]

        # Scale and predict
        X = scaler.transform([features])
        pred_index = model.predict(X)[0]
        size = label_map_reverse.get(pred_index, "Unknown")

        return render_template("result.html", size=size, pred_index=int(pred_index))

    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    app.run(debug=True)
