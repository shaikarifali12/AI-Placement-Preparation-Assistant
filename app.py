# ---------------- CONFIGURATION ----------------

API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("API_KEY2")

FIREBASE_PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID")
FIREBASE_PROJECT_KEY = os.environ.get("FIREBASE_PROJECT_KEY")

MODEL_NAME = "gemini-2.5-flash"

if not API_KEY:
    raise RuntimeError("GEMINI_API_KEY or API_KEY2 is missing.")

if not FIREBASE_PROJECT_ID or not FIREBASE_PROJECT_KEY:
    raise RuntimeError("Firebase environment variables are missing.")

client = genai.Client(api_key=API_KEY)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=API_KEY
)
