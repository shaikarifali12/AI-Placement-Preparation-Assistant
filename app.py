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
8. After all questions, provide a separate answer key.
9. Explain every answer step by step.
10. Do not generate fewer or more than {count} questions.
11. Avoid repeating the same question.
12. Keep the questions suitable for placement preparation.

Use this format:

Question 1:
[Question]

A. Option
B. Option
C. Option
D. Option

Continue until Question {count}.

Answer Key:
1. Correct option - Explanation
2. Correct option - Explanation

Continue until all answers are explained.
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
8. After all questions, provide a separate answer key.
9. Explain the logical reasoning behind every answer.
10. Do not generate fewer or more than {count} questions.
11. Avoid repeating the same question.
12. Keep the questions suitable for placement preparation.

Use this format:

Question 1:
[Question]

A. Option
B. Option
C. Option
D. Option

Continue until Question {count}.

Answer Key:
1. Correct option - Explanation
2. Correct option - Explanation

Continue until all answers are explained.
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
    mode,
    question,
    resume_file,
    pdf_file,
    difficulty,
    subject,
    practice_request,
    question_count,
    auth_data
):

    if not auth_data or not auth_data.get("token"):
        yield "", "", "Please log in first."
        return

    # SHOW LOADING MESSAGE

    yield (
        "⏳ Please wait... AI is preparing your response. "
        "This may take a few seconds.",
        "",
        ""
    )

    # GENERATE RESPONSE

    result, mock_question = placement_assistant(
        mode,
        question,
        resume_file,
        pdf_file,
        difficulty,
        subject,
        practice_request,
        question_count
    )

    # SAVE ACTIVITY IN FIRESTORE

    content_to_save = (
        mock_question if mock_question else result
    )

    if content_to_save:

        success, save_message = save_user_activity(
            auth_data,
            mode,
            question or practice_request,
            content_to_save
        )

        if not success:
            print("Activity storage warning:", save_message)

    coding_question = ""

    if mode == "Coding Practice":

        coding_question = result

        result = (
            "Coding question generated. "
            "Write your solution below."
        )

    # DISPLAY FINAL RESULT

    yield result, mock_question, coding_question


# =========================================================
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
# SHOW / HIDE INPUTS
# =========================================================

def update_fields(selected_mode):

    is_resume = selected_mode == "Resume Assistant"
    is_concept = selected_mode == "Concept Explanation"
    is_mock = selected_mode == "Mock Interview"
    is_technical = selected_mode == "Technical Interview"
    is_rag = selected_mode == "PDF Based Q&A"
    is_coding = selected_mode == "Coding Practice"
    is_aptitude = selected_mode == "Aptitude Practice"
    is_reasoning = selected_mode == "Reasoning Practice"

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

    is_question_count = (
        is_aptitude or is_reasoning
    )

    # MAIN QUESTION BOX

    show_question = (
        is_concept or is_rag or is_technical
    )

    # DYNAMIC PRACTICE BOX LABELS

    if is_aptitude:

        practice_label = "Enter Aptitude Topic"

        practice_placeholder = (
            "Example: Percentages, Profit and Loss, "
            "Time and Work..."
        )

    elif is_reasoning:

        practice_label = "Enter Reasoning Topic"

        practice_placeholder = (
            "Example: Number Series, Coding-Decoding, "
            "Blood Relations..."
        )

    elif is_coding:

        practice_label = "Enter Coding Topic or Request"

        practice_placeholder = (
            "Example: Arrays, Strings, Loops, or generate a beginner problem..."
        )

    else:

        practice_label = "Enter your topic or question"

        practice_placeholder = (
            "Enter your topic or question here..."
        )

    return (

        # 1. Main question

        gr.update(visible=show_question),

        # 2. PDF upload

        gr.update(visible=is_rag),

        # 3. Resume upload

        gr.update(visible=is_resume),

        # 4. Difficulty

        gr.update(
            visible=(
                not is_resume
                and not is_concept
                and not is_mock
                and not is_rag
            )
        ),

        # 5. Subject

        gr.update(visible=is_subject),

        # 6. Practice request

        gr.update(
            visible=is_practice,
            label=practice_label,
            placeholder=practice_placeholder
        ),

        # 7. QUESTION COUNT BOX

        gr.update(
            visible=is_question_count,
            value=10
        ),

        # 8. Interview question

        gr.update(visible=is_mock),

        # 9. Interview answer

        gr.update(visible=is_mock),

        # 10. Audio answer

        gr.update(visible=is_mock),

        # 11. Mock evaluation button

        gr.update(visible=is_mock),

        # 12. Technical answers

        gr.update(visible=is_technical),

        # 13. Technical evaluation button

        gr.update(visible=is_technical),

        # 14. Coding question

        gr.update(visible=is_coding),

        # 15. Coding solution

        gr.update(visible=is_coding),

        # 16. Coding evaluation button

        gr.update(visible=is_coding)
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

CUSTOM_CSS = """
:root {
    --navy: #080d1d;
    --purple: #8b5cf6;
    --blue: #3b82f6;
    --text: #eef2ff;
}

.gradio-container {
    max-width: 1180px !important;
    margin: 0 auto !important;
    background:
        radial-gradient(circle at 12% 0%, rgba(91,60,190,.22), transparent 32%),
        radial-gradient(circle at 90% 8%, rgba(37,99,235,.18), transparent 30%),
        #080d1d !important;
    color: var(--text) !important;
}

#app-header {
    border: 1px solid rgba(148,163,184,.20);
    border-radius: 24px;
    padding: 30px 32px;
    margin: 12px 0 22px 0;
    background: linear-gradient(
        120deg,
        rgba(91,33,182,.38),
        rgba(29,78,216,.28),
        rgba(15,23,42,.92)
    );
    box-shadow: 0 18px 55px rgba(0,0,0,.24);
}

.hero-kicker {
    color: #c4b5fd;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero-title {
    color: #ffffff;
    font-size: clamp(28px,4vw,42px);
    font-weight: 800;
    line-height: 1.15;
    margin: 10px 0;
}

.hero-subtitle {
    color: #dbeafe;
    font-size: 16px;
    margin: 0;
}

.feature-card-button {
    border: 1px solid rgba(148,163,184,.24) !important;
    border-radius: 16px !important;
    min-height: 112px !important;
    padding: 16px !important;
    text-align: left !important;
    white-space: pre-line !important;
    background: linear-gradient(145deg, rgba(30,41,75,.96), rgba(17,26,49,.96)) !important;
    color: #f8fafc !important;
    font-weight: 700 !important;
    transition: .2s ease !important;
}

.feature-card-button:hover {
    border-color: #8b5cf6 !important;
    transform: translateY(-2px);
}

.panel {
    border: 1px solid rgba(148,163,184,.18) !important;
    border-radius: 18px !important;
    background: rgba(17,26,49,.88) !important;
}

button.primary {
    background: linear-gradient(100deg,#7c3aed,#2563eb) !important;
    border: 0 !important;
    color: white !important;
    font-weight: 750 !important;
    border-radius: 12px !important;
    min-height: 48px !important;
}

button.primary:hover {
    filter: brightness(1.12);
}

input, textarea, [data-testid="textbox"], .wrap {
    border-radius: 10px !important;
}

footer {
    display: none !important;
}

@media (max-width: 850px) {
    #app-header {
        padding: 22px;
    }
}

@media (max-width: 480px) {
    .feature-card-button {
        min-height: 100px !important;
        padding: 10px !important;
    }
}
"""


# =========================================================
# GRADIO USER INTERFACE
# =========================================================

with gr.Blocks(
    title="AI Placement Preparation Assistant",
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS
) as demo:

    auth_state = gr.State(None)

    gr.HTML("""
    <div id="app-header">
        <div class="hero-kicker">Your career preparation workspace</div>
        <div class="hero-title">AI Placement Preparation Assistant</div>
        <p class="hero-subtitle">
            Learn concepts, practise questions, improve your resume
            and get ready for technical interviews — all in one place.
        </p>
    </div>
    """)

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
            gr.Markdown("## ✅ Student Dashboard")
            logout_btn = gr.Button("Logout", variant="stop")

        mode = gr.State("Concept Explanation")

        # DASHBOARD: every card directly opens its feature.
        with gr.Column(visible=True) as dashboard_view:
            gr.Markdown("Choose a feature to start your placement preparation.")

            with gr.Row():
                concept_card = gr.Button(
                    "📘  Concept Explanation\nUnderstand topics with simple explanations",
                    elem_classes=["feature-card-button"]
                )
                technical_card = gr.Button(
                    "💻  Technical Interview\nPrepare technical interview questions",
                    elem_classes=["feature-card-button"]
                )
                aptitude_card = gr.Button(
                    "🧮  Aptitude Practice\nPractise aptitude questions with AI",
                    elem_classes=["feature-card-button"]
                )
                reasoning_card = gr.Button(
                    "🧠  Reasoning Practice\nPractise logical reasoning questions",
                    elem_classes=["feature-card-button"]
                )

            with gr.Row():
                coding_card = gr.Button(
                    "⌨️  Coding Practice\nSolve coding problems and get feedback",
                    elem_classes=["feature-card-button"]
                )
                resume_card = gr.Button(
                    "📄  Resume Assistant\nReview and improve your resume",
                    elem_classes=["feature-card-button"]
                )
                mock_card = gr.Button(
                    "🎤  Mock Interview\nPractise your interview answers",
                    elem_classes=["feature-card-button"]
                )
                pdf_card = gr.Button(
                    "📚  PDF Based Q&A\nAsk questions from your study PDF",
                    elem_classes=["feature-card-button"]
                )

        # FEATURE WORKSPACE: hidden until a dashboard card is clicked.
        with gr.Column(visible=False) as feature_view:
            with gr.Row():
                back_btn = gr.Button("← Back to Dashboard", variant="secondary")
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
                    "✨ Generate with Gemini AI",
                    variant="primary"
                )

            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("## 🤖 AI Response")
                output = gr.Textbox(
                    label="Your personalised result",
                    lines=20,
                    placeholder="Your AI-generated result will appear here..."
                )

            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("## 📝 Technical Interview Evaluation")
                technical_answers = gr.Textbox(
                    label="Your answers",
                    placeholder="Write answers to the generated technical questions here...",
                    lines=7,
                    visible=False
                )
                evaluate_technical_btn = gr.Button("Evaluate My Answers", visible=False)
                technical_feedback = gr.Markdown(visible=False)

            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("## 🎙️ Mock Interview")
                interview_question = gr.Textbox(
                    label="Interview question",
                    interactive=False,
                    visible=False
                )
                interview_answer = gr.Textbox(
                    label="Type your answer",
                    placeholder="Write your interview answer here...",
                    lines=5,
                    visible=False
                )
                audio_answer = gr.Audio(
                    sources=["microphone"],
                    type="filepath",
                    label="Record your answer",
                    visible=False
                )
                evaluate_btn = gr.Button("Submit Interview Answer", visible=False)
                interview_feedback = gr.Textbox(
                    label="Interview feedback",
                    lines=12,
                    visible=False
                )

            with gr.Group(elem_classes=["panel"]):
                gr.Markdown("## 💻 Coding Solution Evaluation")
                coding_question = gr.Textbox(
                    label="Generated coding question",
                    lines=8,
                    interactive=False,
                    visible=False
                )
                coding_solution = gr.Textbox(
                    label="Write your code solution",
                    placeholder="Write your Python, Java or C code here...",
                    lines=12,
                    visible=False
                )
                evaluate_coding_btn = gr.Button("Evaluate My Code", visible=False)
                coding_feedback = gr.Markdown(visible=False)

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
            practice_request, question_count, interview_question,
            interview_answer, audio_answer, evaluate_btn,
            technical_answers, evaluate_technical_btn, coding_question,
            coding_solution, evaluate_coding_btn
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
            outputs=[
                output,
                interview_question,
                coding_question
            ],
            show_progress="minimal"
        )

        # -------------------------------------------------
        # MOCK INTERVIEW EVALUATION
        # -------------------------------------------------

        evaluate_btn.click(
            fn=evaluate_mock_answer,
            inputs=[
                interview_question,
                interview_answer,
                audio_answer
            ],
            outputs=interview_feedback,
            show_progress="minimal"
        )

        # -------------------------------------------------
        # TECHNICAL ANSWER EVALUATION
        # -------------------------------------------------

        evaluate_technical_btn.click(
            fn=evaluate_technical_answers,
            inputs=[
                output,
                technical_answers
            ],
            outputs=technical_feedback,
            show_progress="minimal"
        )

        # -------------------------------------------------
        # CODING ANSWER EVALUATION
        # -------------------------------------------------

        evaluate_coding_btn.click(
            fn=evaluate_coding_solution,
            inputs=[
                coding_question,
                coding_solution
            ],
            outputs=coding_feedback,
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
        server_port=int(os.environ.get("PORT", 10000))
    )
