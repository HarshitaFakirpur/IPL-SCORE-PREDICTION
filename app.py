from flask import Flask, render_template, request
import pickle
import numpy as np

# Load model and encoders
model = pickle.load(open("winner_prediction_model.pkl", "rb"))
label_encoders = pickle.load(open("label_encoders.pkl", "rb"))
target_encoder = pickle.load(open("target_encoder.pkl", "rb"))

app = Flask(__name__, static_folder='static')


# ROUTE: Home Page
@app.route('/')
def home():
    return render_template('home.html')

# ROUTE: About Page
@app.route('/about')
def about():
    return render_template('about.html')

# ROUTE: History Page
@app.route('/history')
def history():
    return render_template('history.html')

# ROUTE: Players Page
@app.route('/players')
def players():
    return render_template('players.html')

# ROUTE: Services (Prediction Input Page)
@app.route('/service')
def services():
    return render_template('service.html')

# ROUTE: Prediction Handler
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract form inputs
        team1 = request.form['Team1']
        team2 = request.form['Team2']
        venue = request.form['Venue']
        toss_winner = request.form['TossWinner']
        toss_decision = request.form['TossDecision']

        # Validate form fields
        if not all([team1, team2, venue, toss_winner, toss_decision]):
            error_msg = "Please fill in all fields."
            return render_template('service.html', error=error_msg, form_data=request.form)

        if toss_winner not in [team1, team2]:
            error_msg = "Toss winner must be either Team 1 or Team 2."
            return render_template('service.html', error=error_msg, form_data=request.form)

        # Encode inputs
        input_data = []
        for field, val in zip(['Team1', 'Team2', 'Venue', 'TossWinner', 'TossDecision'],
                              [team1, team2, venue, toss_winner, toss_decision]):
            le = label_encoders[field]
            try:
                encoded = le.transform([val])[0]
            except Exception as e:
                return render_template('service.html', error=f"Invalid value for {field}: {val}", form_data=request.form)
            input_data.append(encoded)

        # Make prediction
        input_array = np.array(input_data).reshape(1, -1)
        prediction = model.predict(input_array)[0]
        winner = target_encoder.inverse_transform([prediction])[0]

        # Send all required data to result.html
        return render_template('result.html',
                               winner=winner,
                               team1=team1,
                               team2=team2,
                               venue=venue,
                               toss_winner=toss_winner,
                               toss_decision=toss_decision)

    except Exception as e:
        return render_template('service.html', error="An unexpected error occurred. Please try again.", form_data=request.form)

if __name__ == "__main__":
    app.run(debug=True)
