import sys, os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from flask import Flask, render_template, request, jsonify, send_from_directory

from ai_models.raga_recommender import recommend_raga
from ai_models.emotion_predictor import predict_mood, predict_mood_candidates

app = Flask(__name__)

AUDIO_DIR = os.path.join(app.root_path, 'templates', 'audio')

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/therapy')
def therapy():
    return render_template('therapy.html')

@app.route('/emotions')
def emotions():
    return render_template('emotions.html')

@app.route('/ragas')
def ragas():
    return render_template('ragas.html')

# ---------- AI Raga Recommendation ----------
@app.route('/get_ragas', methods=['GET'])
def get_ragas():
    mood = request.args.get('emotion', '').lower()

    ai_raga = recommend_raga(mood)
    ragas_data = []

    for file in os.listdir(AUDIO_DIR):
        if file.lower().startswith(ai_raga) and file.endswith('.wav'):
            ragas_data.append({
                "name": ai_raga.capitalize(),
                "file": file
            })

    return jsonify(ragas_data)

# ---------- Serve wav audio ----------
@app.route('/audio/<filename>')
def serve_audio(filename):
    return send_from_directory(AUDIO_DIR, filename)

# ---------- AI Mood Detection ----------
@app.route('/detect_mood', methods=['POST'])
def detect_mood():
    data = request.get_json()
    user_text = data.get("text", "")

    if not user_text:
        return jsonify({"error": "No input text"}), 400

    # Return top-3 candidates with scores
    candidates = predict_mood_candidates(user_text, top_n=3, log_low=True)
    return jsonify({"candidates": candidates})

if __name__ == '__main__':
    app.run(debug=True)
