from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and scaler
with open('model.pkl', 'rb') as model_file:
    model = pickle.load(model_file)

with open('scaler.pkl', 'rb') as scaler_file:
    scaler = pickle.load(scaler_file)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        features = []
        for i in range(1, 40):
            value = request.form.get(f'feature{i}', None)
            print(f"feature{i} = {value}")  # ✅ Debugging
            if value is None or value.strip() == "":
                raise ValueError(f"Missing value for feature{i}")
            try:
                features.append(float(value))
            except ValueError:
                raise ValueError(f"Invalid input for feature{i}: {value}")
        
        # Scaling and prediction
        scaled_features = scaler.transform([features])
        prediction = model.predict(scaled_features)[0]

        return render_template('index.html', prediction_text=f"Predicted Active Power (MW): {prediction:.2f}")
    
    except Exception as e:
        print("Prediction error:", str(e))  # ✅ Show error in terminal
        return render_template('index.html', error_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True, port=5001)
