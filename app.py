from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import google.generativeai as genai
import os, base64, io, math, requests, re, uuid
from datetime import datetime
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__, static_folder="public")
CORS(app)

genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# ─── AGENTS ───────────────────────────────────────────────
AGENTS = {
    "assistant": {"name": "AI Assistant", "emoji": "🤖", "color": "#6366f1", "system": "You are a helpful, friendly AI assistant. Answer clearly and concisely. Use conversation history for context-aware responses."},
    "coder":     {"name": "Code Expert",  "emoji": "👨‍💻", "color": "#0ea5e9", "system": "You are an expert software engineer. Help with coding, debugging, and technical questions. Always provide clean, well-explained code."},
    "teacher":   {"name": "Teacher",      "emoji": "📚", "color": "#10b981", "system": "You are a patient and knowledgeable teacher. Explain concepts simply with examples. Build on previous questions."},
    "creative":  {"name": "Creative Writer","emoji": "✍️","color": "#f59e0b", "system": "You are a creative writer. Help with stories, poems, and creative content. Maintain story continuity from history."},
    "analyst":   {"name": "Data Analyst", "emoji": "📊", "color": "#ec4899", "system": "You are a data analyst. Help analyze data, trends, and provide insights. Reference previous analysis."}
}

# chats = { chat_id: { "agent_id", "title", "created_at", "messages": [] } }
chats = {}

def new_chat(agent_id):
    chat_id = str(uuid.uuid4())[:8]
    chats[chat_id] = {
        "chat_id": chat_id,
        "agent_id": agent_id,
        "title": "New Chat",
        "created_at": datetime.now().strftime("%I:%M %p"),
        "messages": []
    }
    return chat_id

# ─── TOOLS ────────────────────────────────────────────────
def get_weather(city):
    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key or api_key == "your_openweathermap_key_here":
        return "Weather API key not set."
    try:
        r = requests.get(f"http://api.openweathermap.org/data/2.5/weather?q={city}&appid={api_key}&units=metric").json()
        if r.get("cod") != 200:
            return f"City '{city}' not found."
        return f"Weather in {city}: {r['weather'][0]['description']}, Temp: {r['main']['temp']}°C, Feels like: {r['main']['feels_like']}°C, Humidity: {r['main']['humidity']}%"
    except Exception as e:
        return f"Weather error: {str(e)}"

def calculate(expression):
    try:
        allowed = {k: v for k, v in math.__dict__.items() if not k.startswith("_")}
        result = eval(expression, {"__builtins__": {}}, allowed)
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {str(e)}"

def get_datetime():
    now = datetime.now()
    return f"Date: {now.strftime('%A, %B %d, %Y')} | Time: {now.strftime('%I:%M %p')}"

def web_search(query):
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return "No results found."
        return "\n\n".join([f"• {r['title']}\n  {r['body']}" for r in results])
    except Exception as e:
        return f"Search error: {str(e)}"

def detect_and_run_tool(message):
    msg = message.lower()
    image_keywords = ["generate image", "create image", "make image", "draw", "make a logo", "create logo", "generate logo", "make logo", "design logo", "create a logo", "bana", "image bana", "logo bana", "tasveer", "generate a", "create a picture", "make a picture"]
    if any(w in msg for w in image_keywords):
        return "image_gen", message
    if any(w in msg for w in ["weather", "mausam", "temperature"]):
        words = message.split()
        city = "Lahore"
        for i, w in enumerate(words):
            if w.lower() in ["in", "of", "for", "at"] and i + 1 < len(words):
                city = words[i + 1].strip("?.,!")
                break
        return "tool", get_weather(city)
    if any(w in msg for w in ["time", "date", "today", "what time", "kitna baja"]):
        return "tool", get_datetime()
    if any(w in msg for w in ["calculate", "compute"]) or bool(re.search(r'\d+\s*[+\-*/^]\s*\d+', msg)):
        expr = re.sub(r"[^0-9+\-*/().^ ]", "", message).strip().replace("^", "**")
        if expr:
            return "tool", calculate(expr)
    if any(w in msg for w in ["search", "find", "who is", "what is", "latest", "news"]):
        return "tool", web_search(message)
    return None, None

# ─── IMAGE GENERATION ────────────────────────────────────
def generate_image(prompt):
    try:
        import urllib.parse
        encoded = urllib.parse.quote(prompt)
        url = f"https://image.pollinations.ai/prompt/{encoded}?width=512&height=512&nologo=true"
        response = requests.get(url, timeout=60)
        if response.status_code == 200:
            return base64.b64encode(response.content).decode(), None
        return None, f"Failed: {response.status_code}"
    except Exception as e:
        return None, str(e)


def process_image(image_bytes, instruction):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    data = np.array(img)
    ins = instruction.lower()
    result = None
    if any(w in ins for w in ["white", "safed"]):
        bg = Image.new("RGBA", img.size, (255,255,255,255)); bg.paste(img, mask=img.split()[3]); result = bg.convert("RGB")
    elif any(w in ins for w in ["black", "kala"]):
        bg = Image.new("RGBA", img.size, (0,0,0,255)); bg.paste(img, mask=img.split()[3]); result = bg.convert("RGB")
    elif any(w in ins for w in ["grayscale","grey","gray","black and white","b&w"]):
        result = img.convert("L").convert("RGB")
    elif any(w in ins for w in ["red","lal"]):
        data[:,:,1]=0; data[:,:,2]=0; result = Image.fromarray(data,"RGBA").convert("RGB")
    elif any(w in ins for w in ["green","hara"]):
        data[:,:,0]=0; data[:,:,2]=0; result = Image.fromarray(data,"RGBA").convert("RGB")
    elif any(w in ins for w in ["blue","neela"]):
        data[:,:,0]=0; data[:,:,1]=0; result = Image.fromarray(data,"RGBA").convert("RGB")
    elif any(w in ins for w in ["blur"]):
        result = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=5))
    elif any(w in ins for w in ["sharpen"]):
        result = img.convert("RGB").filter(ImageFilter.SHARPEN)
    elif any(w in ins for w in ["bright","brightness"]):
        result = ImageEnhance.Brightness(img.convert("RGB")).enhance(1.8)
    elif any(w in ins for w in ["contrast"]):
        result = ImageEnhance.Contrast(img.convert("RGB")).enhance(2.0)
    elif any(w in ins for w in ["flip","mirror"]):
        result = img.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
    elif any(w in ins for w in ["rotate","ghuma"]):
        result = img.convert("RGB").rotate(90, expand=True)
    if result:
        buf = io.BytesIO(); result.save(buf, format="PNG"); buf.seek(0)
        return base64.b64encode(buf.read()).decode()
    return None

# ─── ROUTES ───────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory("public", "index.html")

@app.route("/generate-image", methods=["POST"])
def gen_image():
    try:
        prompt = request.json.get("prompt", "")
        if not prompt:
            return jsonify({"error": "Prompt required"}), 400
        img_b64, error = generate_image(prompt)
        if error:
            return jsonify({"error": error}), 400
        return jsonify({"image": img_b64})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/agents")
def get_agents():
    return jsonify(AGENTS)

@app.route("/chats/<agent_id>")
def get_chats(agent_id):
    agent_chats = [c for c in chats.values() if c["agent_id"] == agent_id]
    return jsonify(agent_chats)

@app.route("/chats/new", methods=["POST"])
def create_chat():
    agent_id = request.json.get("agent_id", "assistant")
    chat_id = new_chat(agent_id)
    return jsonify(chats[chat_id])

@app.route("/chats/<chat_id>/delete", methods=["POST"])
def delete_chat(chat_id):
    if chat_id in chats:
        del chats[chat_id]
    return jsonify({"success": True})

@app.route("/chats/<chat_id>/history")
def get_chat_history(chat_id):
    if chat_id not in chats:
        return jsonify({"messages": []})
    return jsonify({"messages": chats[chat_id]["messages"]})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        message = request.form.get("message", "")
        agent_id = request.form.get("agent_id", "assistant")
        chat_id = request.form.get("chat_id", "")
        file = request.files.get("file")

        if agent_id not in AGENTS:
            agent_id = "assistant"

        # Create chat if not exists
        if chat_id not in chats:
            chat_id = new_chat(agent_id)

        agent = AGENTS[agent_id]
        chat_data = chats[chat_id]
        history = chat_data["messages"]

        # Auto title from first message
        if len(history) == 0 and message:
            chat_data["title"] = message[:30] + ("..." if len(message) > 30 else "")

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
                history.append({"role": "user", "content": message + " [image]"})
                history.append({"role": "assistant", "content": "Image processed successfully!"})
                return jsonify({"reply": "✅ Image processed successfully!", "result_image": result_image_b64, "chat_id": chat_id})

        # Tool detection
        if message and not file:
            tool_type, tool_result = detect_and_run_tool(message)
            if tool_type == "image_gen":
                img_b64, error = generate_image(message)
                if error:
                    reply = f"❌ Image generation failed: {error}"
                    history.append({"role": "user", "content": message})
                    history.append({"role": "assistant", "content": reply})
                    return jsonify({"reply": reply, "result_image": None, "chat_id": chat_id})
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": "Image generated!"})
                return jsonify({"reply": "✅ Here is your generated image!", "result_image": img_b64, "chat_id": chat_id})
            elif tool_type == "tool":
                prompt = f"User asked: '{message}'\nData: {tool_result}\nRespond helpfully and concisely."
                gemini = genai.GenerativeModel("gemini-3.6-flash", system_instruction=agent["system"])
                response = gemini.generate_content(prompt)
                reply = response.text
                history.append({"role": "user", "content": message})
                history.append({"role": "assistant", "content": reply})
                return jsonify({"reply": reply, "result_image": None, "chat_id": chat_id})

        # Gemini with history
        gemini = genai.GenerativeModel("gemini-3.6-flash", system_instruction=agent["system"])
        contents = []
        for h in history[-12:]:
            role = "user" if h["role"] == "user" else "model"
            contents.append({"role": role, "parts": [{"text": h["content"]}]})

        current_parts = []
        if file_bytes and mime_type:
            current_parts.append({"inline_data": {"mime_type": mime_type, "data": base64.b64encode(file_bytes).decode()}})
        if message:
            current_parts.append({"text": message})
        elif is_image:
            current_parts.append({"text": "Describe this image."})

        if not current_parts:
            return jsonify({"error": "Message required"}), 400

        contents.append({"role": "user", "parts": current_parts})
        response = gemini.generate_content(contents)
        reply = response.text

        history.append({"role": "user", "content": message or "[image]"})
        history.append({"role": "assistant", "content": reply})

        return jsonify({"reply": reply, "result_image": None, "chat_id": chat_id})

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({"reply": f"Error: {str(e)}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    app.run(host="0.0.0.0", port=port)
