import os
import uuid
import tempfile
import shutil
import requests
import gradio as gr

from datetime import datetime, timezone
from google import genai
from pypdf import PdfReader
from docx import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma


# =========================================================
# CONFIGURATION
# =========================================================

API_KEY = (
    os.environ.get("GEMINI_API_KEY")
    or os.environ.get("API_KEY2")
)

FIREBASE_PROJECT_ID = os.environ.get(
    "FIREBASE_PROJECT_ID", ""
).strip()

FIREBASE_PROJECT_KEY = os.environ.get(
    "FIREBASE_PROJECT_KEY", ""
).strip()

MODEL_NAME = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

if not API_KEY:
    raise RuntimeError(
        "Gemini API key missing. Add API_KEY2 in Render Environment."
    )

client = genai.Client(api_key=API_KEY)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=API_KEY
)

FIREBASE_AUTH_URL = (
    "https://identitytoolkit.googleapis.com/v1/accounts"
)


# =========================================================
# FIREBASE AUTHENTICATION
# =========================================================

def firebase_auth(email, password, action):

    email = (email or "").strip()

    if not FIREBASE_PROJECT_ID or not FIREBASE_PROJECT_KEY:
        return None, (
            "Firebase configuration is missing. "
            "Check FIREBASE_PROJECT_ID and FIREBASE_PROJECT_KEY in Render."
        )

    if not email or not password:
        return None, "Enter your email and password."

    if len(password) < 6:
        return None, "Password must contain at least 6 characters."

    endpoint = (
        "signUp" if action == "signup"
        else "signInWithPassword"
    )

    url = (
        f"{FIREBASE_AUTH_URL}:{endpoint}"
        f"?key={FIREBASE_PROJECT_KEY}"
    )

    try:

        response = requests.post(
            url,
            json={
                "email": email,
                "password": password,
                "returnSecureToken": True
            },
            timeout=20
        )

        data = response.json()

        if response.status_code != 200:

            error = data.get("error", {}).get(
                "message", "Authentication failed."
            )

            errors = {
                "EMAIL_EXISTS":
                    "This email already has an account. Please log in.",

                "EMAIL_NOT_FOUND":
                    "No account found. Please sign up.",

                "INVALID_PASSWORD":
                    "Incorrect email or password.",

                "INVALID_LOGIN_CREDENTIALS":
                    "Incorrect email or password.",

                "WEAK_PASSWORD":
                    "Password must contain at least 6 characters.",

                "INVALID_EMAIL":
                    "Enter a valid email address.",

                "TOO_MANY_ATTEMPTS_TRY_LATER":
                    "Too many attempts. Try again later.",

                "OPERATION_NOT_ALLOWED":
                    "Enable Email/Password in Firebase Authentication.",

                "API_KEY_INVALID":
                    "Check your Firebase Web API key.",

                "INVALID_API_KEY":
                    "Firebase API key is incorrect."
            }

            return None, errors.get(
                error, f"Firebase error: {error}"
            )

        auth_data = {
            "uid": data["localId"],
            "email": data["email"],
            "token": data["idToken"]
        }

        return auth_data, (
            f"Successfully authenticated: {data['email']}"
        )

    except requests.exceptions.Timeout:
        return None, "Firebase connection timed out. Try again."

    except requests.exceptions.RequestException as error:
        print("Firebase authentication connection error:", str(error))
        return None, "Network connection error while contacting Firebase."

    except Exception as error:
        print("Firebase authentication error:", str(error))
        return None, f"Authentication error: {error}"


def login_or_signup(email, password, action):

    auth_data, message = firebase_auth(
        email, password, action
    )

    if auth_data:

        return (
            auth_data,
            message,
            gr.update(visible=False),
            gr.update(visible=True)
        )

    return (
        None,
        message,
        gr.update(visible=True),
        gr.update(visible=False)
    )


def firebase_logout():

    return (
        None,
        "You have logged out.",
        gr.update(visible=True),
        gr.update(visible=False)
    )


# =========================================================
# FIREBASE FORGOT PASSWORD
# =========================================================

def firebase_password_reset(email):

    if not FIREBASE_PROJECT_KEY:
        return "ERROR: FIREBASE_PROJECT_KEY is missing in Render."

    if not email or not email.strip():
        return "Please enter your registered email address."

    url = (
        "https://identitytoolkit.googleapis.com/v1/"
        "accounts:sendOobCode?key=" + FIREBASE_PROJECT_KEY
    )

    payload = {
        "requestType": "PASSWORD_RESET",
        "email": email.strip()
    }

    try:

        response = requests.post(
            url,
            json=payload,
            timeout=20
        )

        data = response.json()

        if response.ok:
            return (
                "Password reset email sent successfully!\n\n"
                "1. Open your email inbox.\n"
                "2. Open the Firebase password reset email.\n"
                "3. Follow the reset link and choose a new password.\n"
                "4. Return here and log in using your new password."
            )

        error = data.get(
            "error", {}
        ).get(
            "message", "UNKNOWN_ERROR"
        )

        error_messages = {
            "EMAIL_NOT_FOUND":
                "This email is not registered.",

            "INVALID_EMAIL":
                "Please enter a valid email address.",

            "INVALID_API_KEY":
                "Firebase API key is incorrect.",

            "API_KEY_INVALID":
                "Firebase API key is invalid.",

            "USER_DISABLED":
                "This account has been disabled.",

            "TOO_MANY_ATTEMPTS_TRY_LATER":
                "Too many attempts. Please try again later.",

            "OPERATION_NOT_ALLOWED":
                "Enable Email/Password authentication in Firebase."
        }

        print("Firebase password reset error:", error)

        return error_messages.get(
            error,
            "Firebase error: " + error
        )

    except requests.exceptions.Timeout:
        return "Firebase connection timed out. Try again."

    except requests.exceptions.RequestException as e:
        print("Firebase connection error:", str(e))
        return "Network connection error while contacting Firebase."

    except Exception as e:
        print("Unexpected Firebase error:", str(e))
        return "Unexpected error. Check Render Logs."


def show_forgot_password():

    return (
        gr.update(visible=True),
        "Enter your registered email address."
    )


def send_reset_email(email):

    return firebase_password_reset(email)


# =========================================================
# FIRESTORE ACTIVITY STORAGE
# =========================================================

def save_user_activity(auth_data, mode, question, result):

    if not auth_data:
        return False, "Please log in first."

    if not FIREBASE_PROJECT_ID:
        return False, "Firebase Project ID is missing."

    uid = auth_data.get("uid")
    token = auth_data.get("token")

    if not uid or not token:
        return False, "Invalid login session."

    document_id = uuid.uuid4().hex

    url = (
        f"https://firestore.googleapis.com/v1/projects/"
        f"{FIREBASE_PROJECT_ID}/databases/(default)/documents/"
        f"users/{uid}/activity/{document_id}"
    )

    payload = {
        "fields": {
            "mode": {
                "stringValue": str(mode or "")
            },

            "question": {
                "stringValue": str(question or "")[:5000]
            },

            "result": {
                "stringValue": str(result or "")[:10000]
            },

            "createdAt": {
                "timestampValue": datetime.now(timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            }
        }
    }

    try:

        response = requests.patch(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=20
        )

        if response.status_code in (200, 201):
            return True, "Activity saved."

        return False, f"Firestore error: {response.text}"

    except requests.exceptions.RequestException as error:
        print("Firestore connection error:", str(error))
        return False, "Could not connect to Firestore."


# =========================================================
# GEMINI AI RESPONSE
# =========================================================

def generate_ai_response(prompt, max_output_tokens=3000):

    try:

        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=(
                "IMPORTANT RESPONSE RULE: Answer the user's request directly. "
                "Do not start with greetings such as Hello, Hi, or Hey. "
                "Do not include a greeting at the beginning of any response. "
                "Begin with the actual answer, explanation, or requested content.\n\n"
                + prompt
            ),
            config={
                "max_output_tokens": max_output_tokens,
                "temperature": 0.7
            }
        )

        return response.text or "AI did not return an answer."

    except Exception as error:

        message = str(error)

        print("Gemini error:", message)

        if "404" in message or "NOT_FOUND" in message:
            return (
                f"AI model error: {MODEL_NAME} is unavailable. "
                "Check the GEMINI_MODEL environment variable in Render."
            )

        if "503" in message or "UNAVAILABLE" in message:
            return "AI service is busy. Please try again."

        if "429" in message or "RESOURCE_EXHAUSTED" in message:
            return "API usage limit reached. Please try again later."

        return f"AI error: {message}"


# =========================================================
# FILE READER
# =========================================================

def read_document(file_path):

    if not file_path:
        return ""

    extension = os.path.splitext(file_path)[1].lower()

    try:

        if extension == ".pdf":

            reader = PdfReader(file_path)

            return "\n".join(
                page.extract_text() or ""
                for page in reader.pages
            )

        elif extension == ".docx":

            document = Document(file_path)

            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif extension == ".txt":

            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()

        return "Unsupported file format."

    except Exception as error:
        return f"Unable to read file: {error}"


# =========================================================
# PDF QUESTION ANSWERING
# =========================================================

def rag_answer_from_pdf(question, pdf_file):

    if not pdf_file:
        return "Please upload a PDF first."

    if not question or not question.strip():
        return "Please enter your question."

    temp_directory = tempfile.mkdtemp()

    vector_db = None

    try:

        reader = PdfReader(pdf_file)

        pdf_text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

        if not pdf_text.strip():
            return "No readable text found in this PDF."

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_text(pdf_text)

        if not chunks:
            return "No readable text found."

        vector_db = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            collection_name="placement_" + uuid.uuid4().hex,
            persist_directory=temp_directory
        )
