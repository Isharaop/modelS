from flask import Flask, request, jsonify
import joblib
import pandas as pd

model = joblib.load('./housing_model.pkl')
app = Flask(__name__)

@app.route('/')
def home():
    return jsonify({"message": "API is running! Use POST on /predict endpoint."})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        df = pd.DataFrame([data])

        df["room_density"] = (df["bedrooms"] + df["bathrooms"]) / (df["area"] / 1000)
        df["parking_area_ratio"] = df["parking"] / df["area"]
        df["ac_binary"] = df["airconditioning"].map({"yes": 1, "no": 0}).fillna(0)
        df["prefarea_binary"] = df["prefarea"].map({"yes": 1, "no": 0}).fillna(0)
        df["comfort_score"] = (
            df["bedrooms"] * 0.4 +
            df["bathrooms"] * 0.3 +
            df["ac_binary"] * 0.2 +
            df["prefarea_binary"] * 0.1
        )
        furnish_map = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}
        df["furnishing_num"] = df["furnishingstatus"].map(furnish_map)
        df.drop(columns=["ac_binary", "prefarea_binary"], inplace=True, errors="ignore")

        prediction = model.predict(df)[0]
        return jsonify({"predicted_price": round(prediction, 2)})

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
