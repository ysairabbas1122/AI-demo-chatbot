from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import google.generativeai as genai
import os
import base64
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="public")
CORS(app)

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-3.6-flash")

@app.route("/")
def index():
    return send_from_directory("public", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        message = request.form.get("message", "")
        file = request.files.get("file")

        contents = []

        if file:
            file_bytes = file.read()
            mime_type = file.mimetype
            contents.append({"mime_type": mime_type, "data": base64.b64encode(file_bytes).decode()})

        if message:
            contents.append(message)

        if not contents:
            return jsonify({"error": "Message or file is required"}), 400

        response = model.generate_content(contents)
        return jsonify({"reply": response.text})

    except Exception as e:
        print(f"Gemini Error: {e}")
        return jsonify({"reply": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=3000)
