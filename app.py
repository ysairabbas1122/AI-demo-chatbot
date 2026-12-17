from flask import Flask, request, jsonify, send_from_directory, Response, stream_with_context, session
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from google import genai
from google.genai import types
import os, base64, io, json, ast, operator, math, re, secrets, time, requests, uuid, threading, urllib.parse
from datetime import datetime, timedelta
from PIL import Image, ImageFilter, ImageEnhance
import numpy as np
from ddgs import DDGS
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
IMG_DIR = os.path.join(DATA_DIR, "images")
CHATS_FILE = os.path.join(DATA_DIR, "chats.json")
RECEIPT_DIR = os.path.join(DATA_DIR, "receipts")   # private: only served to admins
USERS_FILE = os.path.join(DATA_DIR, "users.json")
PAYMENTS_FILE = os.path.join(DATA_DIR, "payments.json")
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(RECEIPT_DIR, exist_ok=True)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")
MAX_HISTORY = 20            # messages sent to the model
MAX_TOOL_ROUNDS = 4         # function-calling loops per reply
MAX_TEXT_FILE_CHARS = 60000

# CSRF protection: the session cookie is SameSite=Lax and block_cross_site_writes() below rejects
# state-changing requests whose Origin header belongs to another site.
app = Flask(__name__, static_folder="public")  # NOSONAR
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB uploads


def _secret_key():
    key = os.getenv("SECRET_KEY")
    if key:
        return key
    path = os.path.join(DATA_DIR, "secret.key")
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(secrets.token_hex(32))
    with open(path) as f:
        return f.read().strip()


app.secret_key = _secret_key()
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
                  PERMANENT_SESSION_LIFETIME=timedelta(days=30))

@app.before_request
def block_cross_site_writes():
    """CSRF defence: browsers always send Origin on cross-site POSTs; reject if it is not this site."""
    if request.method in ("POST", "PUT", "PATCH", "DELETE"):
        origin = request.headers.get("Origin")
        if origin and urllib.parse.urlparse(origin).netloc != request.host:
            return jsonify({"error": "Cross-site request blocked."}), 403
    return None


class ApiError(Exception):
    """Raise anywhere in a view to return a JSON error with a status code."""
    def __init__(self, message, status=400, **extra):
        super().__init__(message)
        self.message, self.status, self.extra = message, status, extra


@app.errorhandler(ApiError)
def handle_api_error(e):
    return jsonify({"error": e.message, **e.extra}), e.status


client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

# ─── AGENTS (personas) ────────────────────────────────────
BASE_RULES = (
    " Reply in the same language the user writes in (English, Urdu, Roman Urdu, etc.)."
    " Use Markdown for formatting and fenced code blocks (with language) for code."
    " Never use LaTeX or $$ math syntax; write math in plain text or Unicode (e.g. x², √2, 30 + 25 / 2)."
    " Use the available tools when they help (current time, weather, web search, math, image generation)."
)
AGENTS = {
    "assistant": {"name": "AI Assistant", "emoji": "🤖", "color": "#6366f1", "system": "You are a helpful, friendly AI assistant. Answer clearly and concisely." + BASE_RULES},
    "coder":     {"name": "Code Expert", "emoji": "👨‍💻", "color": "#0ea5e9", "system": "You are an expert software engineer. Help with coding, debugging and technical questions. Always provide clean, well-explained code." + BASE_RULES},
    "teacher":   {"name": "Teacher", "emoji": "📚", "color": "#10b981", "system": "You are a patient and knowledgeable teacher. Explain concepts simply with examples and build on previous questions." + BASE_RULES},
    "creative":  {"name": "Creative Writer", "emoji": "✍️", "color": "#f59e0b", "system": "You are a creative writer. Help with stories, poems and creative content. Maintain continuity from the conversation." + BASE_RULES},
    "analyst":   {"name": "Data Analyst", "emoji": "📊", "color": "#ec4899", "system": "You are a data analyst. Help analyze data, find trends and give insights. Reference previous analysis." + BASE_RULES},
}

# ─── STORAGE (JSON file, thread-safe) ─────────────────────
_lock = threading.RLock()
chats = {}


def load_chats():
    global chats
    try:
        with open(CHATS_FILE, "r", encoding="utf-8") as f:
            chats = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        chats = {}


def save_chats():
    with _lock:
        tmp = CHATS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(chats, f, ensure_ascii=False)
        os.replace(tmp, CHATS_FILE)


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def new_chat(agent_id, user_id):
    chat_id = uuid.uuid4().hex[:10]
    with _lock:
        chats[chat_id] = {
            "chat_id": chat_id,
            "user_id": user_id,
            "agent_id": agent_id if agent_id in AGENTS else "assistant",
            "title": "New Chat",
            "created_at": now_iso(),
            "updated_at": now_iso(),
            "messages": [],
        }
        save_chats()
    return chat_id


def chat_summary(c):
    return {k: c[k] for k in ("chat_id", "agent_id", "title", "created_at", "updated_at")}


load_chats()

# ─── ACCOUNTS, PLANS & PAYMENTS ───────────────────────────
# Manual payment flow: the user pays outside the app (bank / JazzCash / Easypaisa ...), submits
# the transaction ID + receipt, and an admin approves it in /admin. Approval grants Pro for PRO_DAYS.
FREE_DAILY_LIMIT = int(os.getenv("FREE_DAILY_LIMIT", "15"))
PRO_DAYS = int(os.getenv("PRO_DAYS", "30"))
PAY_METHODS = {  # shown to the user only if configured in .env
    "jazzcash": ("JazzCash", os.getenv("PAY_JAZZCASH")),
    "easypaisa": ("Easypaisa", os.getenv("PAY_EASYPAISA")),
    "bank": ("Bank transfer", os.getenv("PAY_BANK")),
    "other": ("Other", os.getenv("PAY_OTHER")),
}


def _load(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _save(path, obj):
    with _lock:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
        os.replace(tmp, path)


users = _load(USERS_FILE, {})        # id -> user
payments = _load(PAYMENTS_FILE, {})  # id -> payment request


def save_users():
    _save(USERS_FILE, users)


def save_payments():
    _save(PAYMENTS_FILE, payments)


def ensure_admin():
    email = (os.getenv("ADMIN_EMAIL") or "").strip().lower()
    password = os.getenv("ADMIN_PASSWORD")
    if not email or not password:
        return
    u = next((x for x in users.values() if x["email"] == email), None)
    if not u:
        uid = uuid.uuid4().hex[:10]
        u = users[uid] = {"id": uid, "name": "Admin", "email": email, "created_at": now_iso(), "usage": {}}
    u["role"] = "admin"
    u["pw_hash"] = generate_password_hash(password)  # .env is the source of truth for the admin password
    save_users()


ensure_admin()


def current_user():
    return users.get(session.get("uid"))


def login_required(f):
    @wraps(f)
    def wrapper(*a, **k):
        if not current_user():
            return jsonify({"error": "Please log in.", "auth": True}), 401
        return f(*a, **k)
    return wrapper


def admin_required(f):
    @wraps(f)
    def wrapper(*a, **k):
        u = current_user()
        if not u:
            return jsonify({"error": "Please log in.", "auth": True}), 401
        if u.get("role") != "admin":
            return jsonify({"error": "Admins only."}), 403
        return f(*a, **k)
    return wrapper


def is_pro(u):
    if u.get("role") == "admin":
        return True
    return bool(u.get("pro_until") and u["pro_until"] > now_iso())


def plan_info(u):
    today = datetime.now().strftime("%Y-%m-%d")
    if (u.get("usage") or {}).get("date") != today:
        u["usage"] = {"date": today, "count": 0}
    pro = is_pro(u)
    return {"plan": "pro" if pro else "free", "limit": None if pro else FREE_DAILY_LIMIT,
            "used": u["usage"]["count"], "pro_until": u.get("pro_until") if u.get("role") != "admin" else None}


def count_message(u):
    plan_info(u)
    u["usage"]["count"] += 1
    save_users()


def public_user(u):
    return {"id": u["id"], "name": u["name"], "email": u["email"], "role": u.get("role", "user"), **plan_info(u)}


# ─── TOOLS ────────────────────────────────────────────────
def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    api_key = os.getenv("WEATHER_API_KEY")
    if not api_key or api_key == "your_openweathermap_key_here":
        return "Weather API key not set."
    try:
        r = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"q": city, "appid": api_key, "units": "metric"}, timeout=10,
        ).json()
        if str(r.get("cod")) != "200":
            return f"City '{city}' not found."
        return (f"Weather in {city}: {r['weather'][0]['description']}, Temp: {r['main']['temp']}°C, "
                f"Feels like: {r['main']['feels_like']}°C, Humidity: {r['main']['humidity']}%")
    except Exception as e:
        return f"Weather error: {e}"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {k: v for k, v in math.__dict__.items() if not k.startswith("_") and callable(v)}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("unsupported expression")


def calculate(expression: str) -> str:
    """Evaluate a math expression, e.g. '2*(3+4)', 'sqrt(144)', '2**10'. Supports math functions."""
    try:
        result = _eval(ast.parse(expression.replace("^", "**").strip(), mode="eval"))
        return f"{expression} = {result}"
    except Exception as e:
        return f"Calculation error: {e}"


def get_datetime() -> str:
    """Get the current date and time."""
    now = datetime.now()
    return f"Date: {now.strftime('%A, %B %d, %Y')} | Time: {now.strftime('%I:%M %p')}"


def web_search(query: str) -> str:
    """Search the web for current information, news or facts."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
        if not results:
            return "No results found."
        return "\n\n".join(f"• {r['title']}\n  {r['body']}\n  {r.get('href', '')}" for r in results)
    except Exception as e:
        return f"Search error: {e}"


IMAGE_MODEL = os.getenv("IMAGE_MODEL", "gemini-3.1-flash-image")  # e.g. gemini-3-pro-image for best quality


def _gemini_image(prompt):
    """Returns (bytes, extension) from Gemini's image model. Raises if the quota/billing is missing."""
    resp = client.models.generate_content(
        model=IMAGE_MODEL, contents=prompt,
        config=types.GenerateContentConfig(response_modalities=["IMAGE"]))
    for part in resp.candidates[0].content.parts or []:
        if part.inline_data and part.inline_data.data:
            return part.inline_data.data, ".jpg" if "jpeg" in (part.inline_data.mime_type or "") else ".png"
    raise RuntimeError("Gemini returned no image")


def _pollinations_image(prompt):
    """Free fallback (FLUX model). Free tier allows 1 image / 45 s per IP, so wait and retry once if limited."""
    url = f"https://image.pollinations.ai/prompt/{urllib.parse.quote(prompt)}?model=flux&width=1024&height=1024&nologo=true"
    for attempt in range(2):
        r = requests.get(url, timeout=90)
        if r.status_code == 200:
            return r.content, ".jpg"
        wait = re.search(r"Retry after (\d+)s", r.text)
        if r.status_code == 402 and wait and attempt == 0 and int(wait.group(1)) <= 50:
            time.sleep(int(wait.group(1)) + 1)
            continue
        if r.status_code == 402:
            raise RuntimeError("Free image limit reached (1 image per 45 seconds). Please try again in a minute.")
        r.raise_for_status()
    raise RuntimeError("Image service is busy, please try again.")


def generate_image(prompt: str) -> str:
    """Generate an image from a text description. Use when the user asks to draw/create/generate an image or logo."""
    try:
        try:
            data, ext = _gemini_image(prompt)
        except Exception as e:  # no quota / billing / blocked prompt -> free fallback
            print(f"Gemini image unavailable ({str(e)[:120]}); using Pollinations")
            data, ext = _pollinations_image(prompt)
        name = uuid.uuid4().hex + ext
        with open(os.path.join(IMG_DIR, name), "wb") as f:
            f.write(data)
        _ctx.images.append(f"/images/{name}")
        return "Image generated and shown to the user."
    except Exception as e:
        return f"Image generation failed: {e}"


TOOL_FUNCS = {f.__name__: f for f in (get_weather, calculate, get_datetime, web_search, generate_image)}
_ctx = threading.local()  # per-request scratch (generated images)


# ─── IMAGE EDITING (uploaded image + instruction) ─────────
def process_image(image_bytes, instruction):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    data = np.array(img)
    ins = instruction.lower()
    result = None
    if any(w in ins for w in ["grayscale", "greyscale", "grey", "gray", "black and white", "b&w"]):
        result = img.convert("L").convert("RGB")
    elif any(w in ins for w in ["white background", "safed"]):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255)); bg.paste(img, mask=img.split()[3]); result = bg.convert("RGB")
    elif any(w in ins for w in ["black background", "kala"]):
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255)); bg.paste(img, mask=img.split()[3]); result = bg.convert("RGB")
    elif any(w in ins for w in ["red tint", "lal"]):
        data[:, :, 1] = 0; data[:, :, 2] = 0; result = Image.fromarray(data, "RGBA").convert("RGB")
    elif any(w in ins for w in ["green tint", "hara"]):
        data[:, :, 0] = 0; data[:, :, 2] = 0; result = Image.fromarray(data, "RGBA").convert("RGB")
    elif any(w in ins for w in ["blue tint", "neela"]):
        data[:, :, 0] = 0; data[:, :, 1] = 0; result = Image.fromarray(data, "RGBA").convert("RGB")
    elif "blur" in ins:
        result = img.convert("RGB").filter(ImageFilter.GaussianBlur(radius=5))
    elif "sharpen" in ins:
        result = img.convert("RGB").filter(ImageFilter.SHARPEN)
    elif "bright" in ins:
        result = ImageEnhance.Brightness(img.convert("RGB")).enhance(1.8)
    elif "contrast" in ins:
        result = ImageEnhance.Contrast(img.convert("RGB")).enhance(2.0)
    elif any(w in ins for w in ["flip", "mirror"]):
        result = img.convert("RGB").transpose(Image.FLIP_LEFT_RIGHT)
    elif any(w in ins for w in ["rotate", "ghuma"]):
        result = img.convert("RGB").rotate(90, expand=True)
    if result is None:
        return None
    name = uuid.uuid4().hex + ".png"
    result.save(os.path.join(IMG_DIR, name), format="PNG")
    return f"/images/{name}"


# ─── FILE ATTACHMENTS ─────────────────────────────────────
TEXT_EXT = (".txt", ".md", ".csv", ".json", ".py", ".js", ".ts", ".html", ".css", ".xml", ".yaml", ".yml",
            ".log", ".java", ".c", ".cpp", ".cs", ".go", ".rs", ".php", ".sql", ".sh")


def file_to_part(name, mime, data):
    """Convert an uploaded file into a Gemini part, or return (None, error)."""
    if mime.startswith("image/") or mime in ("application/pdf", "audio/mpeg", "audio/wav", "audio/mp3"):
        return types.Part.from_bytes(data=data, mime_type=mime), None
    if mime.startswith("text/") or name.lower().endswith(TEXT_EXT) or mime in ("application/json", "application/xml"):
        text = data.decode("utf-8", errors="replace")[:MAX_TEXT_FILE_CHARS]
        return types.Part(text=f"[Attached file: {name}]\n```\n{text}\n```"), None
    return None, f"Unsupported file type: {mime or name}"


# ─── ROUTES ───────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    return send_from_directory("public", "index.html")


@app.route("/images/<path:name>", methods=["GET"])
def serve_image(name):
    return send_from_directory(IMG_DIR, name)


@app.route("/agents", methods=["GET"])
def get_agents():
    return jsonify({k: {kk: vv for kk, vv in v.items() if kk != "system"} for k, v in AGENTS.items()})


def own_chat(chat_id):
    """Return the chat only if it belongs to the logged-in user."""
    c = chats.get(chat_id)
    u = current_user()
    return c if c and u and c.get("user_id") == u["id"] else None


@app.route("/chats", methods=["GET"])
@login_required
def list_chats():
    uid = current_user()["id"]
    items = sorted((chat_summary(c) for c in chats.values() if c.get("user_id") == uid),
                   key=lambda c: c["updated_at"], reverse=True)
    return jsonify(items)


@app.route("/chats/new", methods=["POST"])
@login_required
def create_chat():
    agent_id = (request.get_json(silent=True) or {}).get("agent_id", "assistant")
    return jsonify(chat_summary(chats[new_chat(agent_id, current_user()["id"])]))


@app.route("/chats/<chat_id>/delete", methods=["POST"])
@login_required
def delete_chat(chat_id):
    if own_chat(chat_id):
        with _lock:
            chats.pop(chat_id, None)
            save_chats()
    return jsonify({"success": True})


@app.route("/chats/<chat_id>/rename", methods=["POST"])
@login_required
def rename_chat(chat_id):
    title = ((request.get_json(silent=True) or {}).get("title") or "").strip()[:80]
    c = own_chat(chat_id)
    if not c or not title:
        return jsonify({"error": "Invalid"}), 400
    c["title"] = title
    save_chats()
    return jsonify({"success": True})


@app.route("/chats/<chat_id>/agent", methods=["POST"])
@login_required
def set_agent(chat_id):
    agent_id = (request.get_json(silent=True) or {}).get("agent_id")
    c = own_chat(chat_id)
    if not c or agent_id not in AGENTS:
        return jsonify({"error": "Invalid"}), 400
    c["agent_id"] = agent_id
    save_chats()
    return jsonify({"success": True})


@app.route("/chats/<chat_id>/history", methods=["GET"])
@login_required
def get_chat_history(chat_id):
    c = own_chat(chat_id)
    if not c:
        return jsonify({"messages": [], "agent_id": "assistant"})
    return jsonify({"messages": c["messages"], "agent_id": c["agent_id"], "title": c["title"]})


# Pro price per region (base: $25 USD). Local prices are adjusted for purchasing power - edit freely.
PRICING = {
    "US": {"name": "United States", "flag": "🇺🇸", "currency": "USD", "symbol": "$", "amount": 25},
    "PK": {"name": "Pakistan", "flag": "🇵🇰", "currency": "PKR", "symbol": "Rs ", "amount": 3999},
    "IN": {"name": "India", "flag": "🇮🇳", "currency": "INR", "symbol": "₹", "amount": 999},
    "GB": {"name": "United Kingdom", "flag": "🇬🇧", "currency": "GBP", "symbol": "£", "amount": 20},
    "EU": {"name": "Europe", "flag": "🇪🇺", "currency": "EUR", "symbol": "€", "amount": 23},
    "AE": {"name": "UAE", "flag": "🇦🇪", "currency": "AED", "symbol": "AED ", "amount": 92},
    "SA": {"name": "Saudi Arabia", "flag": "🇸🇦", "currency": "SAR", "symbol": "SAR ", "amount": 94},
    "BD": {"name": "Bangladesh", "flag": "🇧🇩", "currency": "BDT", "symbol": "৳", "amount": 1799},
}


@app.route("/pricing", methods=["GET"])
def get_pricing():
    return jsonify(PRICING)


@app.route("/chats/clear", methods=["POST"])
@login_required
def clear_all():
    uid = current_user()["id"]
    with _lock:
        for cid in [k for k, c in chats.items() if c.get("user_id") == uid]:
            del chats[cid]
        save_chats()
    return jsonify({"success": True})


# ─── AUTH ─────────────────────────────────────────────────
EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+$")
_fails = {}  # (ip, email) -> [count, locked_until]


def _auth_payload():
    d = request.get_json(silent=True) or {}
    return (d.get("name") or "").strip()[:60], (d.get("email") or "").strip().lower()[:120], d.get("password") or ""


@app.route("/auth/signup", methods=["POST"])
def signup():
    name, email, password = _auth_payload()
    if not name or not EMAIL_RE.match(email):
        return jsonify({"error": "Enter your name and a valid email."}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters."}), 400
    with _lock:
        if any(u["email"] == email for u in users.values()):
            return jsonify({"error": "This email is already registered. Please log in."}), 409
        uid = uuid.uuid4().hex[:10]
        users[uid] = {"id": uid, "name": name, "email": email, "pw_hash": generate_password_hash(password),
                      "role": "user", "created_at": now_iso(), "usage": {}}
        save_users()
    session.clear()
    session.permanent = True
    session["uid"] = uid
    return jsonify(public_user(users[uid]))


@app.route("/auth/login", methods=["POST"])
def login():
    _, email, password = _auth_payload()
    key = (request.remote_addr, email)
    count, until = _fails.get(key, [0, 0])
    if until > time.time():
        return jsonify({"error": "Too many attempts. Try again in a few minutes."}), 429
    u = next((x for x in users.values() if x["email"] == email), None)
    if not u or not check_password_hash(u["pw_hash"], password):
        count += 1
        _fails[key] = [count, time.time() + 300 if count >= 5 else 0]
        return jsonify({"error": "Wrong email or password."}), 401
    _fails.pop(key, None)
    session.clear()
    session.permanent = True
    session["uid"] = u["id"]
    return jsonify(public_user(u))


@app.route("/auth/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})


@app.route("/me", methods=["GET"])
@login_required
def me():
    return jsonify(public_user(current_user()))


@app.route("/plan", methods=["GET"])
@login_required
def get_plan():
    return jsonify(plan_info(current_user()))


# ─── PAYMENTS (user side) ─────────────────────────────────
@app.route("/payment-methods", methods=["GET"])
@login_required
def payment_methods():
    return jsonify([{"id": k, "name": v[0], "details": v[1]} for k, v in PAY_METHODS.items() if v[1]])


RECEIPT_TYPES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp", "application/pdf": ".pdf"}
TXN_RE = re.compile(r"^[\w\-./]{4,64}$")


def _validate_payment_fields(method, region, txn):
    if method not in PAY_METHODS or not PAY_METHODS[method][1]:
        raise ApiError("Choose a payment method.")
    if region not in PRICING:
        raise ApiError("Choose your region.")
    if not TXN_RE.match(txn):
        raise ApiError("Enter a valid transaction ID / reference number.")


def _read_receipt(f):
    """Validate an optional receipt upload. Returns (stored_filename, bytes) or (None, None)."""
    if not f:
        return None, None
    ext = RECEIPT_TYPES.get(f.mimetype)
    data = f.read()
    if not ext or len(data) > 5 * 1024 * 1024:
        raise ApiError("Receipt must be a PNG/JPG/WEBP/PDF under 5 MB.")
    return uuid.uuid4().hex + ext, data


def _check_payment_conflicts(user, txn):
    for p in payments.values():
        if p["user_id"] == user["id"] and p["status"] == "pending":
            raise ApiError("You already have a payment waiting for approval.", 409)
        if p["txn_id"].lower() == txn.lower() and p["status"] != "rejected":
            raise ApiError("This transaction ID was already submitted.", 409)


@app.route("/payments", methods=["POST"])
@login_required
def submit_payment():
    u = current_user()
    method = request.form.get("method", "")
    txn = re.sub(r"\s+", "", request.form.get("txn_id", ""))[:64]
    region = request.form.get("region", "")
    sender = (request.form.get("sender") or "").strip()[:80]
    note = (request.form.get("note") or "").strip()[:300]
    _validate_payment_fields(method, region, txn)
    receipt_name, data = _read_receipt(request.files.get("receipt"))
    with _lock:
        _check_payment_conflicts(u, txn)
        if receipt_name:
            with open(os.path.join(RECEIPT_DIR, receipt_name), "wb") as out:
                out.write(data)
        pr = PRICING[region]
        pid = uuid.uuid4().hex[:10]
        payments[pid] = {"id": pid, "user_id": u["id"], "user_name": u["name"], "email": u["email"], "method": method,
                         "txn_id": txn, "sender": sender, "note": note, "region": region, "currency": pr["currency"],
                         "amount": pr["amount"], "amount_text": f"{pr['symbol']}{pr['amount']:,}", "receipt": receipt_name,
                         "status": "pending", "created_at": now_iso()}
        save_payments()
    return jsonify(payments[pid])


@app.route("/payments/mine", methods=["GET"])
@login_required
def my_payments():
    uid = current_user()["id"]
    items = sorted((p for p in payments.values() if p["user_id"] == uid), key=lambda p: p["created_at"], reverse=True)
    return jsonify([{k: v for k, v in p.items() if k != "receipt"} for p in items])


# ─── ADMIN ────────────────────────────────────────────────
@app.route("/uno", methods=["GET"])
def uno_page():
    return send_from_directory("public", "uno.html")


@app.route("/admin", methods=["GET"])
def admin_page():
    return send_from_directory("public", "admin.html")


@app.route("/admin/api/payments", methods=["GET"])
@admin_required
def admin_payments():
    status = request.args.get("status")
    items = [p for p in payments.values() if not status or p["status"] == status]
    return jsonify(sorted(items, key=lambda p: p["created_at"], reverse=True))


@app.route("/admin/receipt/<path:name>", methods=["GET"])
@admin_required
def admin_receipt(name):
    return send_from_directory(RECEIPT_DIR, name)


def _grant_pro(u, days):
    base = max(now_iso(), u.get("pro_until") or "")  # extend an existing subscription
    start = datetime.fromisoformat(base)
    u["pro_until"] = (start + timedelta(days=days)).isoformat(timespec="seconds")


@app.route("/admin/api/payments/<pid>/<action>", methods=["POST"])
@admin_required
def admin_review_payment(pid, action):
    p = payments.get(pid)
    if not p or action not in ("approve", "reject"):
        return jsonify({"error": "Not found"}), 404
    if p["status"] != "pending":
        return jsonify({"error": f"Already {p['status']}."}), 409
    admin = current_user()
    if action == "approve":
        u = users.get(p["user_id"])
        if not u:
            return jsonify({"error": "User no longer exists."}), 404
        _grant_pro(u, PRO_DAYS)
        save_users()
        p["status"] = "approved"
    else:
        p["status"] = "rejected"
        p["reason"] = ((request.get_json(silent=True) or {}).get("reason") or "").strip()[:200]
    p["reviewed_at"], p["reviewed_by"] = now_iso(), admin["email"]
    save_payments()
    return jsonify(p)


@app.route("/admin/api/users", methods=["GET"])
@admin_required
def admin_users():
    out = []
    for u in users.values():
        info = plan_info(u)
        out.append({"id": u["id"], "name": u["name"], "email": u["email"], "role": u.get("role", "user"),
                    "plan": info["plan"], "pro_until": u.get("pro_until"), "used_today": info["used"], "created_at": u["created_at"]})
    return jsonify(sorted(out, key=lambda x: x["created_at"], reverse=True))


@app.route("/admin/api/users/<uid>/plan", methods=["POST"])
@admin_required
def admin_set_plan(uid):
    u = users.get(uid)
    d = request.get_json(silent=True) or {}
    if not u or u.get("role") == "admin":
        return jsonify({"error": "Not found"}), 404
    if d.get("action") == "grant":
        _grant_pro(u, max(1, min(int(d.get("days") or PRO_DAYS), 3650)))
    elif d.get("action") == "revoke":
        u["pro_until"] = None
    else:
        return jsonify({"error": "Invalid"}), 400
    save_users()
    return jsonify({"success": True, "pro_until": u.get("pro_until")})


@app.route("/admin/api/stats", methods=["GET"])
@admin_required
def admin_stats():
    approved = [p for p in payments.values() if p["status"] == "approved"]
    revenue = {}
    for p in approved:
        revenue[p["currency"]] = revenue.get(p["currency"], 0) + p["amount"]
    return jsonify({"users": sum(1 for u in users.values() if u.get("role") != "admin"),
                    "pro_users": sum(1 for u in users.values() if u.get("role") != "admin" and is_pro(u)),
                    "pending": sum(1 for p in payments.values() if p["status"] == "pending"),
                    "approved": len(approved), "revenue": revenue})


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def history_to_contents(messages):
    contents = []
    for m in messages[-MAX_HISTORY:]:
        text = m.get("content") or ""
        if m.get("attachments"):
            text += "\n[attached: " + ", ".join(a["name"] for a in m["attachments"]) + "]"
        if m.get("images"):
            text += "\n[generated/edited an image]"
        if not text.strip():
            continue
        contents.append(types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=text)]))
    return contents


def _model_config(agent, pro):
    tools = [f for n, f in TOOL_FUNCS.items() if pro or n != "generate_image"]
    system = agent["system"]
    if not pro:
        system += " Image generation is a Pro-only feature: if asked to draw/generate an image, politely say it needs the Pro plan."
    return types.GenerateContentConfig(
        system_instruction=system,
        tools=tools,
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )


def _model_round(contents, config, state):
    """Stream one model call: yields ("text", delta); collects raw parts + tool calls in `state`."""
    for chunk in client.models.generate_content_stream(model=MODEL_NAME, contents=contents, config=config):
        content = chunk.candidates[0].content if chunk.candidates else None
        for part in (content.parts if content else None) or []:
            state["parts"].append(part)  # keep original part: preserves thought signatures
            if part.function_call:
                state["calls"].append(part.function_call)
            elif part.text and not part.thought:
                yield ("text", part.text)


def _run_tool(fc):
    fn = TOOL_FUNCS.get(fc.name)
    if not fn:
        return f"Unknown tool {fc.name}"
    try:
        return fn(**dict(fc.args or {}))
    except Exception as e:
        return f"Tool error: {e}"


def run_model(agent, contents, pro=True):
    """Generator: streams text deltas, executes tool calls, loops until final answer."""
    config = _model_config(agent, pro)
    for _ in range(MAX_TOOL_ROUNDS + 1):
        state = {"parts": [], "calls": []}
        yield from _model_round(contents, config, state)
        if not state["calls"]:
            return
        contents.append(types.Content(role="model", parts=state["parts"]))
        responses = []
        for fc in state["calls"]:
            yield ("tool", {"name": fc.name, "args": dict(fc.args or {})})
            responses.append(types.Part.from_function_response(name=fc.name, response={"result": _run_tool(fc)}))
        contents.append(types.Content(role="user", parts=responses))
    yield ("text", "\n\n_(Stopped: too many tool steps.)_")


# ─── CHAT STREAM HELPERS ──────────────────────────────────
def _plan_gate(user, file):
    """Enforce Free-plan limits (before touching any chat state). Returns True if the user is Pro."""
    info = plan_info(user)
    pro = info["plan"] == "pro"
    if not pro and info["used"] >= info["limit"]:
        raise ApiError(f"Daily limit reached ({info['limit']} messages on the Free plan). Upgrade to Pro for unlimited chat.",
                       402, upgrade=True)
    if not pro and file:
        raise ApiError("File & image uploads are a Pro feature.", 402, upgrade=True)
    return pro


def _rewind_history(history, regenerate, edit_index, message):
    """Regenerate: drop the last assistant reply and reuse the last user message.
    Edit: drop everything from edit_index. Returns (message, attachments_meta)."""
    if regenerate:
        while history and history[-1]["role"] == "assistant":
            history.pop()
        if not history:
            raise ApiError("Nothing to regenerate")
        last_user = history.pop()
        return last_user["content"], last_user.get("attachments")  # file bytes are not stored; the [attached] note keeps context
    if edit_index is not None and edit_index.isdigit():
        del history[int(edit_index):]
    return message, None


def _save_preview(data):
    """Store an uploaded image so the chat can show it again. Returns its URL or None."""
    name = uuid.uuid4().hex + ".png"
    try:
        Image.open(io.BytesIO(data)).convert("RGB").save(os.path.join(IMG_DIR, name))
    except Exception:
        return None
    return f"/images/{name}"


def _ingest_file(file, message, user_msg):
    """Turn an upload into a model part. Returns (part, edited_image_url_or_None)."""
    mime = file.mimetype or ""
    data = file.read()
    attachment = {"name": file.filename, "type": mime}
    user_msg["attachments"] = [attachment]
    image_edit = None
    if mime.startswith("image/"):
        url = _save_preview(data)
        if url:
            attachment["url"] = url
        if message:
            image_edit = process_image(data, message)
    part, err = file_to_part(file.filename or "file", mime, data)
    if err:
        raise ApiError(err)
    return part, image_edit


def _auto_title(chat, message, file):
    if message:
        chat["title"] = message[:40] + ("…" if len(message) > 40 else "")
    elif file:
        chat["title"] = (file.filename or "File")[:40]


def _finish_chat(chat, assistant_msg=None):
    if assistant_msg:
        chat["messages"].append(assistant_msg)
    chat["updated_at"] = now_iso()
    save_chats()


def _reply_events(agent, contents, pro, image_edit):
    """Yield ("text"|"tool", payload). Generated/edited images are collected in _ctx.images."""
    if image_edit:
        _ctx.images.append(image_edit)
        yield ("text", "✅ Here is your edited image.")
        return
    yield from run_model(agent, contents, pro)


def _stream_reply(chat, user_msg, agent, contents, pro, image_edit):
    """SSE generator for one assistant reply; saves the chat when finished or stopped."""
    history = chat["messages"]
    _ctx.images = []
    yield sse("meta", {"chat_id": chat["chat_id"], "title": chat["title"]})
    reply = ""
    try:
        for kind, payload in _reply_events(agent, contents, pro, image_edit):
            if kind == "text":
                reply += payload
            yield sse(kind, {"delta": payload} if kind == "text" else payload)
        images = list(_ctx.images)
        for url in images:
            yield sse("image", {"url": url})
        if not reply and not images:
            reply = "(No response)"
            yield sse("text", {"delta": reply})
        _finish_chat(chat, {"role": "assistant", "content": reply, "images": images, "time": now_iso()})
        yield sse("done", {"index": len(history) - 1})
    except GeneratorExit:  # client pressed Stop: keep what we have
        stopped = {"role": "assistant", "content": reply, "images": list(_ctx.images), "time": now_iso(), "stopped": True}
        _finish_chat(chat, stopped if reply else None)
        raise
    except Exception as e:
        print(f"Error: {e}")
        if history and history[-1] is user_msg:
            history.pop()
        save_chats()
        yield sse("error", {"message": str(e)})


@app.route("/chat/stream", methods=["POST"])
@login_required
def chat_stream():
    user = current_user()
    message = (request.form.get("message") or "").strip()
    file = request.files.get("file")
    regenerate = request.form.get("regenerate") == "1"
    pro = _plan_gate(user, file)

    chat_id = request.form.get("chat_id", "")
    if not own_chat(chat_id):
        chat_id = new_chat(request.form.get("agent_id", "assistant"), user["id"])
    chat = chats[chat_id]
    history = chat["messages"]
    agent = AGENTS.get(chat["agent_id"], AGENTS["assistant"])

    message, attachments_meta = _rewind_history(history, regenerate, request.form.get("edit_index"), message)
    if not regenerate and not message and not file:
        raise ApiError("Message required")
    count_message(user)

    user_msg = {"role": "user", "content": message, "time": now_iso()}
    parts, image_edit = [], None
    if file and not regenerate:
        part, image_edit = _ingest_file(file, message, user_msg)
        parts.append(part)
    elif attachments_meta:
        user_msg["attachments"] = attachments_meta
    if not history:
        _auto_title(chat, message, file)

    contents = history_to_contents(history)
    history.append(user_msg)
    parts.append(types.Part(text=message or ("Describe this file." if parts else "")))
    contents.append(types.Content(role="user", parts=parts))

    return Response(stream_with_context(_stream_reply(chat, user_msg, agent, contents, pro, image_edit)),
                    mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 3000))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, threaded=True)
