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

        documents = vector_db.similarity_search(
            question,
            k=min(3, len(chunks))
        )

        context = "\n\n".join(
            document.page_content
            for document in documents
        )

        prompt = f"""
You are an AI Placement Preparation Assistant.

Answer the student's question using the PDF information.

PDF information:
{context}

Student question:
{question}

Instructions:
- Use simple English.
- Explain step by step.
- Give examples when useful.
- If the PDF does not contain the answer, say so.
- Do not invent information.
"""

        return generate_ai_response(prompt)

    except Exception as error:

        return f"PDF processing error: {error}"

    finally:

        if vector_db is not None:
            try:
                vector_db.delete_collection()
            except Exception:
                pass

        shutil.rmtree(temp_directory, ignore_errors=True)


# =========================================================
# MAIN PLACEMENT ASSISTANT
# =========================================================

def placement_assistant(
    mode,
    question,
    resume_file,
    pdf_file,
    difficulty,
    subject,
    practice_request,
    question_count
):

    question = question or ""
    practice_request = practice_request or ""

    # VALIDATE QUESTION COUNT

    try:
        count = int(question_count or 10)

        if count < 1:
            return "Please enter at least 1 question.", ""

    except (TypeError, ValueError, OverflowError):
        return "Please enter a valid whole number.", ""

    if mode == "PDF Based Q&A":

        return rag_answer_from_pdf(question, pdf_file), ""

    if mode == "Resume Assistant":

        resume_text = read_document(resume_file)

        if not resume_text:
            return "Please upload your resume.", ""

        if resume_text.startswith(
            ("Unsupported", "Unable")
        ):
            return resume_text, ""

        task = f"""
Analyze this student's resume:

{resume_text}

Provide:
1. Resume score out of 10.
2. Strengths.
3. Missing sections.
4. Skills improvements.
5. Project improvements.
6. Education improvements.
7. Placement preparation suggestions.

Do not invent qualifications or experience.
"""

    elif mode == "Concept Explanation":

        if not question.strip():
            return "Please enter a topic.", ""

        task = f"""
Explain {question}.

Use:
1. Simple definition.
2. Step-by-step explanation.
3. Real-life example.
4. Advantages and disadvantages if relevant.
5. Important points.
6. Short summary.

Explain like a beginner.
"""

    elif mode == "Technical Interview":

        task = f"""
Generate exactly 5 fresh technical interview questions
about {subject}.

Difficulty: {difficulty}

Rules:
- Include practical and conceptual questions.
- Do not provide answers.
- Number questions from 1 to 5.
- Use simple English.
"""

    # -----------------------------------------------------
    # APTITUDE PRACTICE
    # -----------------------------------------------------

    elif mode == "Aptitude Practice":

        if not practice_request.strip():
            return "Please enter an aptitude topic.", ""

        task = f"""
You are an expert aptitude question generator
for placement preparation.

Generate EXACTLY {count} aptitude practice questions.

Student's requested topic:
{practice_request}

Difficulty:
{difficulty}

Instructions:

1. Generate exactly {count} questions.
2. Every question must be related to the requested topic.
3. Use simple and clear English.
4. Include different question patterns where possible.
5. Number questions from 1 to {count}.
6. Provide four options for each question:
   A, B, C and D.
7. Make sure each question has one correct answer.
8. Do NOT provide answers or explanations in this response.
9. Do not generate fewer or more than {count} questions.
10. Avoid repeating the same question.
11. Keep the questions suitable for placement preparation.

Use this format:

Question 1:
[Question]

A. Option
B. Option
C. Option
D. Option

Continue until Question {count}.

(Do not include an answer key or explanations in this response.)
"""

    # -----------------------------------------------------
    # REASONING PRACTICE
    # -----------------------------------------------------

    elif mode == "Reasoning Practice":

        if not practice_request.strip():
            return "Please enter a reasoning topic.", ""

        task = f"""
You are an expert logical reasoning question generator
for placement preparation.

Generate EXACTLY {count} reasoning practice questions.

Student's requested topic:
{practice_request}

Difficulty:
{difficulty}

Instructions:

1. Generate exactly {count} questions.
2. Every question must be related to the requested topic.
3. Use simple and clear English.
4. Include different reasoning patterns where possible.
5. Number questions from 1 to {count}.
6. Provide four options for each question:
   A, B, C and D.
7. Make sure each question has one correct answer.
8. Do NOT provide answers or explanations in this response.
9. Do not generate fewer or more than {count} questions.
10. Avoid repeating the same question.
11. Keep the questions suitable for placement preparation.

Use this format:

Question 1:
[Question]

A. Option
B. Option
C. Option
D. Option

Continue until Question {count}.

(Do not include an answer key or explanations in this response.)
"""

    # -----------------------------------------------------
    # CODING PRACTICE
    # -----------------------------------------------------

    elif mode == "Coding Practice":

        if not practice_request.strip():
            practice_request = "Generate one beginner coding question."

        task = f"""
Generate ONE fresh coding practice question in {subject}.

Difficulty: {difficulty}

Student request:
{practice_request}

Include:
1. Problem statement.
2. Input format.
3. Output format.
4. Sample input.
5. Sample output.
6. Constraints.
7. Hints.

Do not provide the solution code.
"""

    # -----------------------------------------------------
    # MOCK INTERVIEW
    # -----------------------------------------------------

    elif mode == "Mock Interview":

        task = f"""
Act as a technical interviewer.

Ask ONE fresh {difficulty}-level interview question
about {subject}.

Do not provide the answer.
Wait for the candidate's response.
"""

    else:

        return "Please select a valid mode.", ""

    prompt = f"""
You are an AI Placement Preparation Assistant.

Selected mode: {mode}
Topic: {question}
Difficulty: {difficulty}
Subject: {subject}

Task:
{task}

Instructions:
- Use simple English.
- Explain clearly.
- Format the answer neatly.
- Avoid unnecessary information.
"""

    result = generate_ai_response(prompt)

    if mode == "Mock Interview":
        return "", result

    return result, ""


# =========================================================
# GENERATE AND SAVE ACTIVITY WITH LOADING MESSAGE
# =========================================================

def placement_assistant_with_history(
    mode, question, resume_file, pdf_file, difficulty,
    subject, practice_request, question_count, auth_data
):
    if not auth_data or not auth_data.get("token"):
        yield "Please log in first.", ""
        return

    yield "⏳ Please wait... AI is preparing your response.", ""

    result, mock_question = placement_assistant(
        mode, question, resume_file, pdf_file, difficulty,
        subject, practice_request, question_count
    )
    if mock_question:
        result = mock_question

    answer_key = ""
    if mode in ("Aptitude Practice", "Reasoning Practice") and result:
        answer_key = generate_ai_response(f"""
Create a separate answer key for these placement practice questions.
Give the correct option and explain each answer step by step.
Do not add or change questions. Use simple English.

Questions:
{result}
""")

    content_to_save = result
    if answer_key:
        content_to_save += "\\n\\nSEPARATE ANSWER KEY:\\n" + answer_key

    if content_to_save:
        success, save_message = save_user_activity(
            auth_data, mode, question or practice_request, content_to_save
        )
        if not success:
            print("Activity storage warning:", save_message)

    yield result, answer_key


# MOCK INTERVIEW EVALUATION
# =========================================================

def evaluate_mock_answer(
    interview_question,
    text_answer,
    audio_answer
):

    if not interview_question:
        return "Please generate an interview question first."

    if text_answer and text_answer.strip():

        prompt = f"""
You are a fair technical interview evaluator.

Interview question:
{interview_question}

Student answer:
{text_answer}

Evaluate and provide:
1. Score out of 10.
2. Correct points.
3. Missing points.
4. Mistakes.
5. Improved answer in simple English.
6. Suggestions for improvement.

Be encouraging and fair.
"""

        return generate_ai_response(prompt)

    if audio_answer:

        return (
            "Audio was recorded, but automatic speech-to-text "
            "evaluation is not included. Please type your answer."
        )

    return "Please type your answer."


# =========================================================
# TECHNICAL ANSWER EVALUATION
# =========================================================

def evaluate_technical_answers(questions, answers):

    if not questions:
        return "Please generate technical questions first."

    if not answers or not answers.strip():
        return "Please enter your answers."

    prompt = f"""
You are an AI technical interview evaluator.

Technical questions:
{questions}

Candidate answers:
{answers}

Evaluate and provide:

1. Overall score out of 10.
2. Question-wise evaluation.
3. Correct points.
4. Mistakes.
5. Missing concepts.
6. Correct answers in simple English.
7. Suggestions for improvement.

Be fair and encouraging.
"""

    return generate_ai_response(prompt)


# =========================================================
# CODING ANSWER EVALUATION
# =========================================================

def evaluate_coding_solution(question, solution):

    if not question:
        return "Generate a coding question first."

    if not solution or not solution.strip():
        return "Please write your code solution."

    prompt = f"""
You are an experienced programming instructor.

Coding question:
{question}

Student's submitted code:
{solution}

Evaluate the code.

Provide:
1. Score out of 10.
2. Is the logic correct?
3. Syntax errors.
4. Logical errors.
5. Time complexity.
6. Space complexity.
7. Corrected solution.
8. Explanation of the corrected code.

Use simple English.

Do not claim that you executed the code.
"""

    return generate_ai_response(prompt)


# =========================================================
def show_coding_solution():
    return gr.update(visible=True)


def evaluate_coding_solution_for_ui(problem, solution):
    return evaluate_coding_solution(problem, solution)


# SHOW / HIDE INPUTS
# =========================================================

def update_fields(selected_mode):
    is_resume = selected_mode == "Resume Assistant"
    is_concept = selected_mode == "Concept Explanation"
    is_mock = selected_mode == "Mock Interview"
    is_rag = selected_mode == "PDF Based Q&A"
    is_coding = selected_mode == "Coding Practice"
    is_practice_questions = selected_mode in ["Aptitude Practice", "Reasoning Practice"]

    is_subject = selected_mode in [
        "Technical Interview",
        "Concept Explanation",
        "Coding Practice",
        "Mock Interview"
    ]

    is_practice = selected_mode in [
        "Aptitude Practice",
        "Reasoning Practice",
        "Coding Practice"
    ]

    is_question_count = selected_mode in [
        "Aptitude Practice",
        "Reasoning Practice"
    ]

    show_question = selected_mode in [
        "Concept Explanation",
        "Technical Interview",
        "PDF Based Q&A"
    ]

    if selected_mode == "Aptitude Practice":
        practice_label = "Enter Aptitude Topic"
        practice_placeholder = (
            "Example: Percentages, Profit and Loss, Time and Work..."
        )
    elif selected_mode == "Reasoning Practice":
        practice_label = "Enter Reasoning Topic"
        practice_placeholder = (
            "Example: Number Series, Coding-Decoding, Blood Relations..."
        )
    elif selected_mode == "Coding Practice":
        practice_label = "Enter Coding Topic or Request"
        practice_placeholder = (
            "Example: Arrays, Strings, Loops, or generate a beginner problem..."
        )
    else:
        practice_label = "Enter your topic or question"
        practice_placeholder = "Enter your topic or question here..."

    return (
        gr.update(visible=show_question),
        gr.update(visible=is_rag),
        gr.update(visible=is_resume),
        gr.update(
            visible=(
                not is_resume
                and not is_concept
                and not is_mock
                and not is_rag
            )
        ),
        gr.update(visible=is_subject),
        gr.update(
            visible=is_practice,
            label=practice_label,
            placeholder=practice_placeholder
        ),
        gr.update(visible=is_question_count, value=10),
        gr.update(visible=is_practice_questions),
        gr.update(visible=is_coding),
        gr.update(visible=is_mock)
    )


def open_feature(selected_mode):
    """Open one dashboard feature and show only its relevant inputs."""
    return (
        selected_mode,
        gr.update(visible=False),
        gr.update(visible=True),
        f"## {selected_mode}",
        *update_fields(selected_mode)
    )


def back_to_dashboard():
    return gr.update(visible=True), gr.update(visible=False)


# =========================================================
# PROFESSIONAL UI DESIGN
# =========================================================

def website_help_chat(message, history):
    """Answer user questions about navigating this placement-preparation website."""
    message = (message or "").strip()
    history = history or []
    if not message:
        return history, ""

    recent = history[-8:]
    conversation = "\n".join(
        f"{item.get('role', 'user')}: {item.get('content', '')}"
        for item in recent
    )
    prompt = f"""
You are the friendly Help Assistant for the AI Placement Preparation Assistant website.
Your job is to explain how to use THIS website, not to act as a general chatbot.
Use simple, clear English and short numbered steps. Be polite and encouraging.
Website sections and how they work:
- Concept Explainer: enter a topic or question and generate a beginner-friendly explanation.
- Technical Interview: choose a subject and difficulty, then generate technical interview questions.
- Aptitude Arena: enter an aptitude topic, choose difficulty and number of questions, then generate practice questions. The answer key appears separately.
- Reasoning Zone: enter a reasoning topic, choose difficulty and question count, then generate practice questions and a separate answer key.
- Coding Studio: request a coding problem, generate it, open the solution editor, write code and ask AI to review it.
- Resume Builder: upload a PDF, DOCX or TXT resume and request an analysis.
- Mock Interview: generate an interview question, type an answer and request feedback.
- PDF Smart Reader: upload a PDF, type a question about it and generate an answer based on the PDF.
- Login/signup: create an account or log in. Forgot Password sends a reset email to the registered email address.
Navigation: choose a dashboard card to open a feature; use Back to Dashboard to return; use Logout to sign out.
If a user reports a technical error, ask them to share the exact error message or screenshot. Never ask for passwords, API keys, Firebase tokens, or other secrets. Do not claim to perform actions that the website does not support.
If the question is unrelated to using the website, gently explain that this chat is for website guidance.

Previous conversation:
{conversation}

Current user question:
{message}
"""
    reply = generate_ai_response(prompt, max_output_tokens=700)
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reply}
    ]
    return history, ""


def toggle_help_chat(is_open):
    new_state = not bool(is_open)
    return new_state, gr.update(visible=new_state)


CUSTOM_CSS = """
:root {
    --navy: #080d1d;
    --purple: #8b5cf6;
    --blue: #3b82f6;
    --text: #eef2ff;
}

html { scroll-behavior: smooth; }
body { background: #080d1d !important; }
.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    background:
        radial-gradient(circle at 8% 4%, rgba(139,92,246,.25), transparent 28%),
        radial-gradient(circle at 92% 12%, rgba(14,165,233,.20), transparent 30%),
        radial-gradient(circle at 50% 100%, rgba(59,130,246,.12), transparent 38%),
        #080d1d !important;
    color: var(--text) !important;
}

#app-header {
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(255,255,255,.20);
    border-radius: 28px;
    padding: 38px 40px;
    margin: 14px 0 26px 0;
    background: linear-gradient(120deg, rgba(124,58,237,.48), rgba(37,99,235,.30), rgba(15,23,42,.82));
    box-shadow: 0 22px 65px rgba(0,0,0,.30), inset 0 1px 0 rgba(255,255,255,.18);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
}
#app-header:after {
    content: "✦";
    position: absolute;
    right: 7%; top: 8%;
    color: rgba(255,255,255,.16);
    font-size: 112px;
    transform: rotate(12deg);
    pointer-events: none;
}
.hero-kicker { color: #ddd6fe; font-size: 12px; font-weight: 800; letter-spacing: 2.4px; text-transform: uppercase; }
.hero-title { color: #fff; font-size: clamp(28px,4vw,46px); font-weight: 850; line-height: 1.12; margin: 12px 0; letter-spacing: -.8px; }
.hero-subtitle { color: #e0e7ff; font-size: 16px; line-height: 1.7; margin: 0; max-width: 780px; }

.dashboard-welcome {
    border: 1px solid rgba(255,255,255,.14);
    border-radius: 22px;
    padding: 20px 24px;
    margin: 4px 0 18px 0;
    background: linear-gradient(115deg, rgba(30,41,75,.58), rgba(30,64,115,.28));
    box-shadow: inset 0 1px 0 rgba(255,255,255,.10), 0 12px 35px rgba(0,0,0,.16);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
}
.dashboard-welcome h3 { margin: 0 0 6px 0; color: #fff; font-size: 23px; }
.dashboard-welcome p { margin: 0; color: #cbd5e1; font-size: 14px; }

.feature-card-button {
    min-height: 132px !important;
    padding: 20px !important;
    border: 1px solid rgba(255,255,255,.18) !important;
    border-radius: 22px !important;
    text-align: left !important;
    white-space: pre-line !important;
    background: linear-gradient(145deg, rgba(51,65,105,.72), rgba(17,26,49,.68)) !important;
    color: #f8fafc !important;
    font-weight: 750 !important;
    line-height: 1.65 !important;
    box-shadow: 0 12px 30px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.14) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    transition: transform .28s cubic-bezier(.2,.8,.2,1), box-shadow .28s ease, border-color .28s ease, background .28s ease !important;
    animation: cardFloat 4.8s ease-in-out infinite;
}
.feature-card-button:nth-child(2) { animation-delay: .15s; }
.feature-card-button:nth-child(3) { animation-delay: .30s; }
.feature-card-button:nth-child(4) { animation-delay: .45s; }
.feature-card-button:hover {
    border-color: rgba(167,139,250,.95) !important;
    background: linear-gradient(145deg, rgba(91,65,160,.88), rgba(25,48,90,.86)) !important;
    transform: translateY(-8px) scale(1.025) !important;
    box-shadow: 0 22px 42px rgba(76,29,149,.38),
                0 0 22px rgba(139,92,246,.38),
                0 0 0 1px rgba(167,139,250,.25) !important;
}
.feature-card-button:active { transform: scale(.975) !important; }
@keyframes cardFloat {
    0%,100% { transform: translateY(0); }
    50% { transform: translateY(-5px); }
}

/* Fixed floating badge: stays visible on login, dashboard and feature screens. */
#floating-project-badge {
    position: fixed;
    right: 100px;
    bottom: 24px;
    z-index: 9999;
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 11px 17px;
    border: 1px solid rgba(196,181,253,.55);
    border-radius: 999px;
    color: #fff;
    background: linear-gradient(120deg, rgba(91,33,182,.88), rgba(29,78,216,.88));
    box-shadow: 0 8px 26px rgba(76,29,149,.35),
                0 0 18px rgba(139,92,246,.42),
                inset 0 1px 0 rgba(255,255,255,.28);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: .35px;
    pointer-events: none;
    animation: badgeBounce 3s ease-in-out infinite, badgeGlow 2.8s ease-in-out infinite;
}
#floating-project-badge .badge-sparkle {
    font-size: 17px;
    filter: drop-shadow(0 0 7px rgba(255,255,255,.9));
}
@keyframes badgeBounce {
    0%,100% { transform: translateY(0); }
    50% { transform: translateY(-7px); }
}
@keyframes badgeGlow {
    0%,100% {
        box-shadow: 0 8px 26px rgba(76,29,149,.32), 0 0 12px rgba(139,92,246,.28), inset 0 1px 0 rgba(255,255,255,.28);
    }
    50% {
        box-shadow: 0 10px 30px rgba(76,29,149,.48), 0 0 25px rgba(139,92,246,.62), inset 0 1px 0 rgba(255,255,255,.35);
    }
}

.panel, [class*="panel"] {
    border: 1px solid rgba(255,255,255,.15) !important;
    border-radius: 22px !important;
    background: linear-gradient(145deg, rgba(30,41,75,.66), rgba(15,23,42,.72)) !important;
    box-shadow: 0 16px 42px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.10) !important;
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
}
button.primary {
    background: linear-gradient(105deg,#8b5cf6,#3b82f6) !important;
    border: 1px solid rgba(255,255,255,.16) !important;
    color: white !important;
    font-weight: 800 !important;
    border-radius: 14px !important;
    min-height: 48px !important;
    box-shadow: 0 8px 22px rgba(79,70,229,.25) !important;
    transition: transform .2s ease, filter .2s ease, box-shadow .2s ease !important;
}
button.primary:hover { filter: brightness(1.12); transform: translateY(-2px); box-shadow: 0 12px 28px rgba(79,70,229,.35) !important; }
button.secondary, button.stop { border-radius: 13px !important; }
input, textarea, [data-testid="textbox"], .wrap { border-radius: 12px !important; }
label { color: #dbeafe !important; }
footer { display: none !important; }

/* Floating help-chat launcher and glass chat window */
#help-chat-launcher {
    position: fixed !important;
    right: 22px !important;
    bottom: 22px !important;
    z-index: 10001 !important;
    width: 62px !important;
    min-width: 62px !important;
    height: 62px !important;
    border: 1px solid rgba(255,255,255,.55) !important;
    border-radius: 50% !important;
    color: #fff !important;
    font-size: 27px !important;
    background: linear-gradient(135deg,#a855f7,#2563eb) !important;
    box-shadow: 0 8px 28px rgba(91,33,182,.48), 0 0 24px rgba(96,165,250,.48) !important;
    animation: helpBounce 2.4s ease-in-out infinite, helpGlow 2s ease-in-out infinite alternate;
}
#help-chat-launcher:hover { transform: translateY(-5px) scale(1.07) !important; }
#help-chat-panel {
    position: fixed !important;
    right: 22px !important;
    bottom: 96px !important;
    z-index: 10000 !important;
    width: min(370px, calc(100vw - 28px)) !important;
    max-height: min(540px, calc(100vh - 125px)) !important;
    overflow: auto !important;
    padding: 14px !important;
    border: 1px solid rgba(196,181,253,.48) !important;
    border-radius: 22px !important;
    background: rgba(15,23,42,.91) !important;
    box-shadow: 0 20px 65px rgba(0,0,0,.48), 0 0 25px rgba(139,92,246,.22) !important;
    backdrop-filter: blur(22px) !important;
    -webkit-backdrop-filter: blur(22px) !important;
}
#help-chat-panel .wrap, #help-chat-panel .bubble-wrap { border-radius: 14px !important; }
@keyframes helpBounce { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-6px); } }
@keyframes helpGlow { from { filter: drop-shadow(0 0 3px rgba(167,139,250,.35)); } to { filter: drop-shadow(0 0 12px rgba(96,165,250,.85)); } }

@media (max-width: 850px) {
    #app-header { padding: 26px 22px; border-radius: 22px; }
    .feature-card-button { min-height: 118px !important; padding: 15px !important; }
}
@media (max-width: 480px) {
    #app-header { padding: 22px 18px; }
    .hero-subtitle { font-size: 14px; }
    .dashboard-welcome { padding: 16px; }
    .feature-card-button { min-height: 108px !important; padding: 12px !important; font-size: 13px !important; }
}
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after { animation: none !important; transition: none !important; scroll-behavior: auto !important; }
}
"""


# =========================================================
# GRADIO USER INTERFACE
# =========================================================

with gr.Blocks(
    title="AI Placement Preparation Assistant"
) as demo:

    auth_state = gr.State(None)

    gr.HTML("""
    <div id="app-header">
        <div class="hero-kicker">🚀 Your smart career workspace</div>
        <div class="hero-title">AI Placement Preparation Assistant</div>
        <p class="hero-subtitle">
            Learn smarter, practise with AI, build confidence and get placement-ready.
            Your complete preparation space — all in one place.
        </p>
    </div>
    """)

    # Always-visible floating badge on every app screen/session.
    gr.HTML("""
    <div id="floating-project-badge" aria-label="AI powered placement assistant">
        <span class="badge-sparkle">✨</span>
        <span>AI POWERED</span>
        <span>🚀</span>
    </div>
    """)

    # Floating website-help chatbot: available on every screen, including login.
    help_chat_open = gr.State(False)
    help_chat_button = gr.Button(
        "💬",
        elem_id="help-chat-launcher",
        elem_classes=["help-chat-launcher"],
        size="lg"
    )
    with gr.Column(visible=False, elem_id="help-chat-panel") as help_chat_panel:
        gr.Markdown("### 💬 Website Help Assistant\nAsk me how to use any section of this website.")
        help_chatbot = gr.Chatbot(
            label="💬 Help chat",
            height=290,
            value=[
                {
                    "role": "assistant",
                    "content": (
                        "👋 Need help? Ask me how to use the dashboard, "
                        "practise questions, upload a resume or PDF, "
                        "or use any feature."
                    )
                }
            ]
        )
        with gr.Row():
            help_chat_input = gr.Textbox(
                placeholder="How do I use this feature?",
                show_label=False,
                scale=5,
                lines=1
            )
            help_chat_send = gr.Button("➤", variant="primary", scale=1)
        help_chat_close = gr.Button("✕ Close help", variant="secondary", size="sm")

    help_chat_button.click(
        fn=toggle_help_chat,
        inputs=[help_chat_open],
        outputs=[help_chat_open, help_chat_panel]
    )
    help_chat_close.click(
        fn=lambda: (False, gr.update(visible=False)),
        inputs=[],
        outputs=[help_chat_open, help_chat_panel]
    )
    help_chat_send.click(
        fn=website_help_chat,
        inputs=[help_chat_input, help_chatbot],
        outputs=[help_chatbot, help_chat_input]
    )
    help_chat_input.submit(
        fn=website_help_chat,
        inputs=[help_chat_input, help_chatbot],
        outputs=[help_chatbot, help_chat_input]
    )

    # -----------------------------------------------------
    # LOGIN / SIGNUP
    # -----------------------------------------------------

    with gr.Group(
        visible=True,
        elem_classes=["panel"]
    ) as login_panel:

        gr.Markdown("## 🔐 Student Login / Signup")

        gr.Markdown(
            "Create an account or log in to access all placement features."
        )

        email_input = gr.Textbox(
            label="Email address",
            placeholder="Enter your email",
            type="email"
        )

        password_input = gr.Textbox(
            label="Password",
            placeholder="Enter your password (minimum 6 characters)",
            type="password"
        )

        with gr.Row():

            signup_btn = gr.Button(
                "Create Account",
                variant="primary"
            )

            login_btn = gr.Button(
                "Login",
                variant="primary"
            )

        forgot_password_button = gr.Button(
            "Forgot Password?",
            variant="secondary"
        )

        with gr.Column(visible=False) as forgot_password_panel:

            gr.Markdown("### Reset Your Password")

            forgot_email_input = gr.Textbox(
                label="Registered Email Address",
                placeholder="Enter your registered email",
                type="email"
            )

            send_reset_button = gr.Button(
                "Send Reset Link",
                variant="primary"
            )

            forgot_password_message = gr.Markdown("")

        auth_status = gr.Textbox(
            label="Account status",
            interactive=False
        )

    # -----------------------------------------------------
    # PROTECTED APPLICATION
    # -----------------------------------------------------

    with gr.Column(visible=False) as app_content:

        with gr.Row():
            gr.Markdown("## 🏠 Student Dashboard")
            logout_btn = gr.Button("🚪 Logout", variant="stop")

        mode = gr.State("Concept Explanation")

        # DASHBOARD: every card directly opens its feature.
        with gr.Column(visible=True) as dashboard_view:
            gr.HTML("""
            <div class="dashboard-welcome">
                <h3>✨ Welcome back, Future Professional!</h3>
                <p>Choose your learning zone below and take one more step towards your dream placement.</p>
            </div>
            """)
            gr.Markdown("### 🌟 Explore Your Learning Zones")

            with gr.Row():
                concept_card = gr.Button(
                    "📘  CONCEPT EXPLAINER\nUnderstand any topic with simple AI explanations",
                    elem_classes=["feature-card-button"]
                )
                technical_card = gr.Button(
                    "🧑‍💻  TECHNICAL INTERVIEW\nGet ready for company technical rounds",
                    elem_classes=["feature-card-button"]
                )
                aptitude_card = gr.Button(
                    "🧮  APTITUDE ARENA\nBuild speed with AI-powered practice",
                    elem_classes=["feature-card-button"]
                )
                reasoning_card = gr.Button(
                    "🧠  REASONING ZONE\nSharpen your logical thinking skills",
                    elem_classes=["feature-card-button"]
                )

            with gr.Row():
                coding_card = gr.Button(
                    "⌨️  CODING STUDIO\nSolve problems and improve your code",
                    elem_classes=["feature-card-button"]
                )
                resume_card = gr.Button(
                    "📄  RESUME BUILDER\nReview and strengthen your resume",
                    elem_classes=["feature-card-button"]
                )
                mock_card = gr.Button(
                    "🎤  MOCK INTERVIEW\nPractise answering with confidence",
                    elem_classes=["feature-card-button"]
                )
                pdf_card = gr.Button(
                    "📚  PDF SMART READER\nAsk questions from your study materials",
                    elem_classes=["feature-card-button"]
                )

        # FEATURE WORKSPACE: hidden until a dashboard card is clicked.
        with gr.Column(visible=False) as feature_view:
            with gr.Row():
                back_btn = gr.Button("🏠 Back to Dashboard", variant="secondary")
                selected_feature_title = gr.Markdown("## Concept Explanation")

            with gr.Group(elem_classes=["panel"]):
                question = gr.Textbox(
                    label="Topic or question",
                    placeholder="Example: What is Python?",
                    lines=3
                )

                pdf_upload = gr.File(
                    label="Upload your placement PDF",
                    file_types=[".pdf"],
                    type="filepath",
                    visible=False
                )

                resume_file = gr.File(
                    label="Upload your resume (PDF, DOCX or TXT)",
                    file_types=[".pdf", ".docx", ".txt"],
                    type="filepath",
                    visible=False
                )

                with gr.Row():
                    difficulty = gr.Dropdown(
                        ["Beginner", "Intermediate", "Advanced"],
                        label="Difficulty",
                        value="Beginner"
                    )
                    subject = gr.Dropdown(
                        ["Python", "Java", "C", "DBMS", "Operating System", "Computer Networks"],
                        label="Subject",
                        value="Python"
                    )

                practice_request = gr.Textbox(
                    label="Enter your topic or question",
                    placeholder="Enter an aptitude or reasoning topic...",
                    lines=3,
                    visible=False
                )

                question_count = gr.Number(
                    label="🔢 How Many Questions Do You Want to Generate?",
                    value=10,
                    minimum=1,
                    precision=0,
                    visible=False
                )

                generate_btn = gr.Button(
                    "⚡ Generate with Gemini AI",
                    variant="primary"
                )
                open_coding_solution_btn = gr.Button(
                    "⌨️ Open Solution Editor",
                    variant="secondary",
                    visible=False
                )

            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("## 🤖 AI Response")
                output = gr.Textbox(
                    label="Questions / AI-generated result",
                    lines=20,
                    placeholder="Your AI-generated result will appear here..."
                )
                answer_output = gr.Textbox(
                    label="📝 Separate Answer Key and Explanations",
                    lines=16,
                    placeholder="Aptitude or reasoning answers will appear here...",
                    visible=False
                )

            with gr.Group(elem_classes=["panel"], visible=False) as coding_solution_panel:
                gr.Markdown("## 💻 Solve the Coding Problem")
                coding_solution = gr.Code(
                    label="Write your solution",
                    language="python",
                    lines=14
                )
                evaluate_coding_btn = gr.Button("Check My Solution", variant="primary")
                coding_feedback = gr.Textbox(
                    label="AI Code Review", lines=14, interactive=False
                )

            with gr.Group(elem_classes=["panel"], visible=False) as mock_answer_panel:
                gr.Markdown("## 🎤 Your Interview Answer")
                mock_answer = gr.Textbox(
                    label="Type your answer here",
                    placeholder="Write your answer to the interview question...",
                    lines=6
                )
                evaluate_mock_btn = gr.Button("Evaluate My Answer", variant="primary")
                mock_feedback = gr.Textbox(
                    label="Interview Feedback", lines=12, interactive=False
                )


        gr.Markdown(
            """
            <div style='text-align:center;color:#94a3b8;padding:18px 0 8px;'>
                Built with Python • Gradio • Gemini AI • Firebase
            </div>
            """
        )

        # -------------------------------------------------
        # DASHBOARD CARD NAVIGATION
        # -------------------------------------------------

        navigation_outputs = [
            mode, dashboard_view, feature_view, selected_feature_title,
            question, pdf_upload, resume_file, difficulty, subject,
            practice_request, question_count,
            answer_output, open_coding_solution_btn, mock_answer_panel
        ]

        concept_card.click(
            fn=lambda: open_feature("Concept Explanation"),
            inputs=[], outputs=navigation_outputs
        )
        technical_card.click(
            fn=lambda: open_feature("Technical Interview"),
            inputs=[], outputs=navigation_outputs
        )
        aptitude_card.click(
            fn=lambda: open_feature("Aptitude Practice"),
            inputs=[], outputs=navigation_outputs
        )
        reasoning_card.click(
            fn=lambda: open_feature("Reasoning Practice"),
            inputs=[], outputs=navigation_outputs
        )
        coding_card.click(
            fn=lambda: open_feature("Coding Practice"),
            inputs=[], outputs=navigation_outputs
        )
        resume_card.click(
            fn=lambda: open_feature("Resume Assistant"),
            inputs=[], outputs=navigation_outputs
        )
        mock_card.click(
            fn=lambda: open_feature("Mock Interview"),
            inputs=[], outputs=navigation_outputs
        )
        pdf_card.click(
            fn=lambda: open_feature("PDF Based Q&A"),
            inputs=[], outputs=navigation_outputs
        )

        back_btn.click(
            fn=back_to_dashboard,
            inputs=[],
            outputs=[dashboard_view, feature_view]
        )

        # -------------------------------------------------
        # GENERATE AI RESPONSE
        # -------------------------------------------------

        generate_btn.click(
            fn=placement_assistant_with_history,
            inputs=[
                mode,
                question,
                resume_file,
                pdf_upload,
                difficulty,
                subject,
                practice_request,
                question_count,
                auth_state
            ],
            outputs=[output, answer_output],
            show_progress="minimal"
        )

        open_coding_solution_btn.click(
            fn=show_coding_solution,
            inputs=[],
            outputs=[coding_solution_panel]
        )

        evaluate_coding_btn.click(
            fn=evaluate_coding_solution_for_ui,
            inputs=[output, coding_solution],
            outputs=[coding_feedback],
            show_progress="minimal"
        )

        evaluate_mock_btn.click(
            fn=evaluate_mock_answer,
            inputs=[output, mock_answer, gr.State(None)],
            outputs=[mock_feedback],
            show_progress="minimal"
        )

    # =====================================================
    # AUTHENTICATION EVENTS
    # =====================================================

    signup_btn.click(
        fn=lambda email, password: login_or_signup(
            email, password, "signup"
        ),
        inputs=[
            email_input,
            password_input
        ],
        outputs=[
            auth_state,
            auth_status,
            login_panel,
            app_content
        ],
        show_progress="minimal"
    )

    login_btn.click(
        fn=lambda email, password: login_or_signup(
            email, password, "login"
        ),
        inputs=[
            email_input,
            password_input
        ],
        outputs=[
            auth_state,
            auth_status,
            login_panel,
            app_content
        ],
        show_progress="minimal"
    )

    logout_btn.click(
        fn=firebase_logout,
        inputs=[],
        outputs=[
            auth_state,
            auth_status,
            login_panel,
            app_content
        ],
        show_progress="minimal"
    )

    # -----------------------------------------------------
    # FORGOT PASSWORD EVENTS
    # -----------------------------------------------------

    forgot_password_button.click(
        fn=show_forgot_password,
        inputs=[],
        outputs=[
            forgot_password_panel,
            forgot_password_message
        ]
    )

    send_reset_button.click(
        fn=send_reset_email,
        inputs=[forgot_email_input],
        outputs=[forgot_password_message],
        show_progress="minimal"
    )


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000)),
        theme=gr.themes.Soft(
            primary_hue="violet",
            secondary_hue="blue",
            neutral_hue="slate"
        ),
        css=CUSTOM_CSS,
        show_error=True
    )
