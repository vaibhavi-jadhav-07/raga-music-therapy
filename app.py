from flask import Flask, render_template

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/therapy")
def therapy():
    return render_template("therapy.html")

@app.route("/emotions")
def emotions():
    return render_template("emotions.html")

@app.route("/ragas")
def ragas():
    return render_template("ragas.html")

if __name__ == "__main__":
    app.run(debug=True)
