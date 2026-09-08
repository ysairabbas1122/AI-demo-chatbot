from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import google.generativeai as genai
import os, base64, io, math, requests
from datetime import datetime
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="public")
CORS(app)

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
model = genai.GenerativeModel("gemini-3.6-flash")

# ─── TOOLS ────────────────────────────────────────────────

def get_weather(city):
    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key or api_key == "your_openweathermap_key_here":
        return f"Weather API key not set. Please add WEATHER_API_KEY in .env"
    try:
        url = f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric"
        r = requests.get(url).json()
        if r.get("cod") != 200:
            return f"City '{city}' not found."
        desc = r["weather"][0]["description"]
        temp = r["main"]["temp"]
        feels = r["main"]["feels_like"]
        humidity = r["main"]["humidity"]
        return f"Weather in {city}: {desc}, Temp: {temp}°C, Feels like: {feels}°C, Humidity: {humidity}%"
    except Exception as e:
        return f"Weather error: {str(e)}"

def calculate(expression):
    try:
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"Result: {expression} = {result}"
    except Exception as e:
        return f"Calculation error: {str(e)}"

def get_datetime():
    now = datetime.now()
    return f"Current date: {now.strftime('%A, %B %d, %Y')} | Time: {now.strftime('%I:%M %p')}"

def web_search(query):
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        output = ""
        for r in results:
            output += f"• {r['title']}\n  {r['body']}\n  {r['href']}\n\n"
        return output.strip()
    except Exception as e:
        return f"Search error: {str(e)}"

def run_tool(name, args):
    if name == "get_weather":
        return get_weather(args.get("city", ""))
    elif name == "calculate":
        return calculate(args.get("expression", ""))
    elif name == "get_datetime":
        return get_datetime()
    elif name == "web_search":
        return web_search(args.get("query", ""))
    return "Unknown tool"

# ─── TOOL DETECTION ───────────────────────────────────────

def detect_tool(message):
    msg = message.lower()

    # Weather
    weather_keywords = ["weather", "temperature", "mausam", "garmi", "sardi", "barish", "rain", "sunny", "forecast"]
    if any(w in msg for w in weather_keywords):
        words = message.split()
        city = "Lahore"
        for i, w in enumerate(words):
            if w.lower() in ["in", "of", "for", "at"] and i + 1 < len(words):
                city = words[i + 1].strip("?.,!")
                break
        return "get_weather", {"city": city}

    # Date/Time — check BEFORE calculator
    time_keywords = ["time", "date", "today", "day", "waqt", "tarikh", "kitna baja", "kya time", "what time", "current time", "abhi"]
    if any(w in msg for w in time_keywords):
        return "get_datetime", {}

    # Calculator — only if explicit math keywords or clear expression
    import re
    calc_keywords = ["calculate", "compute", "solve", "plus", "minus", "multiply", "divide"]
    has_calc_keyword = any(w in msg for w in calc_keywords)
    has_math_expr = bool(re.search(r'\d+\s*[+\-*/^]\s*\d+', msg))
    if has_calc_keyword or has_math_expr:
        expr = re.sub(r"[^0-9+\-*/().^ ]", "", message).strip()
        expr = expr.replace("^", "**")
        if expr:
            return "calculate", {"expression": expr}

    # Web Search
    search_keywords = ["search", "find", "look up", "who is", "what is", "latest", "news", "dhundo"]
    if any(w in msg for w in search_keywords):
        return "web_search", {"query": message}

    return None, None

# ─── IMAGE PROCESSING ─────────────────────────────────────

def process_image(image_bytes, instruction):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    data = np.array(img)
    instruction = instruction.lower()
    result = None

    if any(w in instruction for w in ["white", "safed"]):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        result = bg.convert("RGB")
    elif any(w in instruction for w in ["black", "kala"]):
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        bg.paste(img, mask=img.split()[3])
        result = bg.convert("RGB")
    elif any(w in instruction for w in ["grayscale", "grey", "gray", "black and white", "b&w"]):
        result = img.convert("L").convert("RGB")
    elif any(w in instruction for w in ["red", "lal"]):
        data[:, :, 1] = 0; data[:, :, 2] = 0
        result = Image.fromarray(data, "RGBA").convert("RGB")
    elif any(w in instruction for w in ["green", "hara"]):
        data[:, :, 0] = 0; data[:, :, 2] = 0
        result = Image.fromarray(data, "RGBA").convert("RGB")
    elif any(w in instruction for w in ["blue", "neela"]):
        data[:, :, 0] = 0; data[:, :, 1] = 0
        result = Image.fromarray(data, "RGBA").convert("RGB")
    elif any(w in instruction for w in ["blur"]):
        result = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=5))
    elif any(w in instruction for w in ["sharpen"]):
        result = img.convert("RGB").filter(ImageFilter.SHARPEN)
    elif any(w in instruction for w in ["bright", "brightness"]):
        result = ImageEnhance.Brightness(img.convert("RGB")).enhance(1.8)
    elif any(w in instruction for w in ["contrast"]):
        result = ImageEnhance.Contrast(img.convert("RGB")).enhance(2.0)
    elif any(w in instruction for w in ["flip", "mirror"]):
        result = img.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
    elif any(w in instruction for w in ["rotate", "ghuma"]):
        result = img.convert("RGB").rotate(90, expand=True)

    if result:
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        buf.seek(0)
        return base64.b64encode(buf.read()).decode()
    return None

# ─── ROUTES ───────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory("public", "index.html")

@app.route("/chat", methods=["POST"])
def chat():
    try:
        message = request.form.get("message", "")
        file = request.files.get("file")

        file_bytes = None
        mime_type = None
        is_image = False

        if file:
            mime_type = file.mimetype
            file_bytes = file.read()
            is_image = mime_type.startswith("image/")

        # Image processing
        if is_image and file_bytes and message:
            result_image_b64 = process_image(file_bytes, message)
            if result_image_b64:
                return jsonify({"reply": "✅ Image processed successfully!", "result_image": result_image_b64})

        # Tool detection
        if message and not file:
            tool_name, tool_args = detect_tool(message)
            if tool_name:
                tool_result = run_tool(tool_name, tool_args)
                # Send tool result to Gemini for nice response
                prompt = f"User asked: '{message}'\nTool result: {tool_result}\nGive a helpful, friendly response based on this data."
                response = model.generate_content(prompt)
                return jsonify({"reply": response.text, "result_image": None})

        # Normal Gemini chat
        contents = []
        if file_bytes and mime_type:
            contents.append({"mime_type": mime_type, "data": base64.b64encode(file_bytes).decode()})
        if message:
            contents.append(message)
        elif is_image:
            contents.append("Describe this image briefly.")

        if not contents:
            return jsonify({"error": "Message or file is required"}), 400

        response = model.generate_content(contents)
        return jsonify({"reply": response.text, "result_image": None})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"reply": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=3000)
