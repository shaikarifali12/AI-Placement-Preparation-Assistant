import os
import uuid
import tempfile
import shutil
import random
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
                "Begin with the actual answer, explanation, or requested content. "
                "Present answers as polished, easy-to-read Markdown. Use a clear title, "
                "meaningful section headings, short paragraphs, bold key terms, numbered "
                "steps and bullet points where useful. Use tables only when they improve "
                "clarity. Format code in fenced code blocks. Use only a few relevant "
                "emojis when helpful. Avoid huge text blocks, filler and repetitive headings.\\n\\n"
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
# MODULE-SPECIFIC INPUT VALIDATION
# =========================================================

def is_request_relevant(mode, user_input, subject=""):
    """
    Check whether free-text input belongs to the selected feature.
    If the validation service is temporarily unavailable, allow the
    request to continue so existing features remain usable.
    """

    user_input = (user_input or "").strip()

    if not user_input:
        return True

    module_rules = {
        "Concept Explanation": (
            "computer science, information technology, programming, "
            "software, computers, databases, operating systems, networks, "
            "AI, cybersecurity, or placement-preparation technical concepts"
        ),
        "Aptitude Practice": (
            "quantitative aptitude and placement-exam mathematics, such as "
            "percentages, profit and loss, time and work, speed and distance, "
            "ratios, averages, number systems, probability, and data interpretation"
        ),
        "Reasoning Practice": (
            "logical, analytical, verbal, or non-verbal reasoning used in "
            "placement and competitive examinations, such as series, "
            "coding-decoding, blood relations, directions, syllogisms, and puzzles"
        ),
        "Coding Practice": (
            "programming, writing code, coding problems, algorithms, data "
            "structures, debugging, or programming-language concepts"
        ),
        "Resume Assistant": (
            "a student's resume or CV, including education, skills, projects, "
            "work experience, certifications, achievements, or career summary"
        ),
    }

    allowed_scope = module_rules.get(mode)

    # Technical Interview and Mock Interview use a selected technical
    # subject rather than a free-text topic. Their prompts are already
    # constrained to that subject.
    if not allowed_scope:
        return True

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=f"""
You are an input relevance checker for a student placement-preparation website.

Selected module: {mode}
Allowed topic area: {allowed_scope}
Selected subject (if any): {subject}

Student input:
{user_input}

Decide whether the student's input is genuinely related to the selected
module's allowed topic area. Accept questions, explanations, examples,
requests, and misspellings if their meaning is relevant. Do not accept
unrelated general-knowledge questions or unrelated topics.

Reply with only one word:
YES - if relevant.
NO - if unrelated.
""",
            config={
                "max_output_tokens": 5,
                "temperature": 0
            }
        )

        decision = (response.text or "").strip().upper()
        return decision.startswith("YES")

    except Exception as error:
        print("Input validation error:", str(error))
        return True


def is_question_relevant_to_pdf(question, pdf_context):
    """Allow PDF questions only when they relate to the uploaded PDF."""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=f"""
You are a relevance checker for a PDF question-answering feature.

PDF content:
{pdf_context[:7000]}

Student question:
{question}

Is the student's question about information, concepts, or details
contained in or reasonably discussed by this PDF?

Reply with only one word:
YES - if the question is related to the PDF.
NO - if it is unrelated to the PDF.
""",
            config={
                "max_output_tokens": 5,
                "temperature": 0
            }
        )

        return (response.text or "").strip().upper().startswith("YES")

    except Exception as error:
        print("PDF relevance validation error:", str(error))
        return True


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

        if not is_question_relevant_to_pdf(question, context):
            return (
                "Please ask a question related to the information "
                "in the uploaded PDF."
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

        if not is_request_relevant(mode, resume_text[:5000]):
            return (
                "Please upload a valid resume or CV in PDF, DOCX, or TXT format."
            ), ""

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

        if not is_request_relevant(mode, question, subject):
            return (
                "Please enter a computer science, programming, "
                "or technology-related topic."
            ), ""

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

        aptitude_topics = [
            "Percentages", "Profit and Loss", "Simple Interest and Compound Interest",
            "Time and Work", "Time, Speed and Distance", "Ratio and Proportion",
            "Averages", "Number System", "Probability", "Permutations and Combinations",
            "Mixtures and Allegations", "Ages", "Data Interpretation"
        ]
        requested_topic = (practice_request or "").strip()
        if not requested_topic or requested_topic.lower() in {
            "random", "generate random", "any topic", "surprise me",
            "generate random questions", "random questions"
        }:
            requested_topic = random.choice(aptitude_topics)
        elif not is_request_relevant(mode, requested_topic, subject):
            return (
                "Please enter an aptitude-related topic, such as "
                "Percentages, Profit and Loss, or Time and Work."
            ), ""

        task = f"""
You are an expert aptitude question generator
for placement preparation.

Generate EXACTLY {count} aptitude practice questions.

Selected aptitude topic:
{requested_topic}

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

        reasoning_topics = [
            "Number Series", "Letter Series", "Coding-Decoding",
            "Blood Relations", "Direction Sense", "Seating Arrangement",
            "Syllogisms", "Analogy", "Odd One Out", "Ranking and Order",
            "Statement and Conclusion", "Logical Puzzles", "Clocks and Calendars"
        ]
        requested_topic = (practice_request or "").strip()
        if not requested_topic or requested_topic.lower() in {
            "random", "generate random", "any topic", "surprise me",
            "generate random questions", "random questions"
        }:
            requested_topic = random.choice(reasoning_topics)
        elif not is_request_relevant(mode, requested_topic, subject):
            return (
                "Please enter a reasoning-related topic, such as "
                "Number Series, Coding-Decoding, or Blood Relations."
            ), ""

        task = f"""
You are an expert logical reasoning question generator
for placement preparation.

Generate EXACTLY {count} reasoning practice questions.

Selected reasoning topic:
{requested_topic}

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
        elif not is_request_relevant(mode, practice_request, subject):
            return (
                "Please enter a coding-related request, such as a "
                "programming topic, coding problem, or debugging question."
            ), ""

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
You are conducting a realistic SOFTWARE / COMPUTER SCIENCE TECHNICAL
PLACEMENT INTERVIEW. This is NOT an HR interview and NOT a general
personality or behavioural interview.

Interview configuration:
- Technical subject: {subject}
- Difficulty: {difficulty}

Your task:
1. Ask exactly ONE clear, fresh technical interview question related
   strictly to {subject}.
2. Select a question commonly asked in entry-level or campus placement
   technical rounds, adjusted to the selected difficulty.
3. Prefer a mix of technical concepts, problem-solving, code tracing,
   debugging, design reasoning, or practical real-world scenarios that
   genuinely belong to {subject}.
4. Make the question specific. For programming subjects, include a
   short code snippet or ask the candidate to explain/write logic when
   useful. For DBMS, OS and Computer Networks, use relevant technical
   scenarios and concepts.
5. Do not ask HR questions such as strengths, weaknesses, hobbies,
   family background, or why the candidate wants the job.
6. Do not reveal the answer, hints, or solution.
7. End by inviting the candidate to type their answer in the answer box.
8. Keep the question focused and avoid asking multiple unrelated
   questions at once.

Use this format:
### Technical Interview Question
**Subject:** {subject}
**Difficulty:** {difficulty}

[Ask one technical question]

*Type your answer in the box below, then select Evaluate My Answer.*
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
        yield "Please log in first.", gr.update(value="", visible=False), ""
        return

    yield "⏳ Please wait... AI is preparing your response.", gr.update(value="", visible=False), ""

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

    yield result, gr.update(value=answer_key, visible=bool(answer_key)), result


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
You are an experienced SOFTWARE / COMPUTER SCIENCE TECHNICAL
INTERVIEWER evaluating a candidate for a placement technical round.
Evaluate technical knowledge only. Do not assess personality or HR skills.

Technical interview question:
{interview_question}

Candidate's answer:
{text_answer}

Evaluate fairly and use this structure:

## Technical Interview Evaluation
1. **Overall technical score:** Give a score out of 10.
2. **Technical correctness:** Identify what is accurate and what is incorrect.
3. **Concept understanding:** Explain whether the candidate understands
   the underlying technical concept.
4. **Missing key points:** List important concepts, steps, edge cases,
   or terminology the answer should include.
5. **Errors or misconceptions:** Clearly explain any technical mistakes.
6. **Improved interview answer:** Provide a correct, concise answer in
   simple English that the candidate could give in an interview.
7. **Practical example:** Add a short relevant example or code snippet
   when appropriate to the subject.
8. **How to improve:** Give 2-3 specific suggestions for the next
   technical interview attempt.

Scoring guidance:
- 0-2: Mostly incorrect or no relevant technical understanding.
- 3-4: Limited understanding with major gaps.
- 5-6: Partly correct but missing important details.
- 7-8: Good and mostly correct technical explanation.
- 9-10: Accurate, clear, complete answer with strong understanding.

Be supportive, specific, and honest. Do not give a high score just
to encourage the candidate. If the answer is blank or unrelated,
explain that clearly and score accordingly.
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
        practice_label = "Enter Aptitude Topic (Optional)"
        practice_placeholder = (
            "Leave blank or type 'random' for a surprise aptitude topic. "
            "Examples: Percentages, Profit and Loss, Time and Work..."
        )
    elif selected_mode == "Reasoning Practice":
        practice_label = "Enter Reasoning Topic (Optional)"
        practice_placeholder = (
            "Leave blank or type 'random' for a surprise reasoning topic. "
            "Examples: Number Series, Coding-Decoding, Blood Relations..."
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
- Aptitude Arena: enter an aptitude topic, or leave the topic blank/type random. AI will select a random aptitude topic and generate practice questions. Choose difficulty and question count; the answer key appears separately.
- Reasoning Zone: enter a reasoning topic, or leave the topic blank/type random. AI will select a random reasoning topic and generate practice questions. Choose difficulty and question count; the answer key appears separately.
- Coding Studio: request a coding problem, generate it, open the solution editor, write code and ask AI to review it.
- Resume Builder: upload a PDF, DOCX or TXT resume and request an analysis.
- Mock Interview: select a technical subject and difficulty, receive one subject-specific technical placement interview question, type your answer and get a technical evaluation. It does not ask HR or behavioural questions.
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
    --ink: #26324b;
    --muted: #66738f;
    --purple: #8054e9;
    --pink: #f16ba8;
    --blue: #4d9df5;
    --mint: #42c9ad;
    --surface: rgba(255,255,255,.78);
}
html { scroll-behavior: smooth; }
body { background: #f7f5ff !important; }
.gradio-container {
    max-width: 1360px !important;
    margin: 0 auto !important;
    color: var(--ink) !important;
    background:
        radial-gradient(circle at 5% 4%, rgba(255,190,219,.55), transparent 26%),
        radial-gradient(circle at 95% 8%, rgba(171,205,255,.55), transparent 28%),
        radial-gradient(circle at 55% 95%, rgba(192,244,229,.55), transparent 32%),
        linear-gradient(135deg,#fffaff 0%,#f4f6ff 48%,#f3fffc 100%) !important;
}
#app-header {
    position: relative; overflow: hidden; isolation: isolate;
    border: 1px solid rgba(255,255,255,.8); border-radius: 30px;
    padding: 42px 44px; margin: 16px 0 28px;
    background: linear-gradient(115deg,#8657ed 0%,#a45de5 35%,#ef75b2 72%,#ffad83 100%);
    box-shadow: 0 20px 55px rgba(132,83,211,.22), inset 0 1px 0 rgba(255,255,255,.45);
}
#app-header:before, #app-header:after { content:""; position:absolute; z-index:-1; border-radius:50%; background:rgba(255,255,255,.13); }
#app-header:before { width:260px;height:260px;right:-55px;top:-130px; }
#app-header:after { width:170px;height:170px;right:18%;bottom:-115px; }
.hero-kicker { color:#30204f; font-size:12px; font-weight:900; letter-spacing:2px; text-transform:uppercase; }
.hero-title { color:#24133f; font-size:clamp(28px,4vw,48px); font-weight:950; line-height:1.12; margin:13px 0; letter-spacing:-.8px; text-shadow:0 1px 2px rgba(255,255,255,.22); }
.hero-subtitle { color:#30204f; font-size:16px; line-height:1.7; margin:0; max-width:800px; }
.dashboard-welcome {
    border:1px solid rgba(255,255,255,.9); border-radius:24px; padding:22px 26px;
    margin:5px 0 20px; background:linear-gradient(110deg,rgba(255,255,255,.9),rgba(255,241,249,.88),rgba(239,246,255,.9));
    box-shadow:0 12px 32px rgba(108,91,160,.10),inset 0 1px 0 #fff;
    backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px);
}
.dashboard-welcome h3 { margin:0 0 6px; color:#6541bd; font-size:24px; }
.dashboard-welcome p { margin:0; color:#66738f; font-size:14px; }
.feature-card-button {
    min-height:140px !important; padding:20px !important; border:1px solid rgba(255,255,255,.95) !important;
    border-radius:23px !important; text-align:left !important; white-space:pre-line !important;
    color:#34405c !important; font-weight:800 !important; line-height:1.65 !important;
    background:linear-gradient(145deg,rgba(255,255,255,.96),rgba(246,242,255,.88)) !important;
    box-shadow:0 10px 26px rgba(85,91,145,.10),inset 0 1px 0 #fff !important;
    backdrop-filter:blur(16px); -webkit-backdrop-filter:blur(16px);
    transition:transform .25s ease,box-shadow .25s ease,filter .25s ease !important;
    animation:cardFloat 5s ease-in-out infinite;
}
.feature-card-button:nth-child(2) { background:linear-gradient(140deg,#fff 0%,#ffe8f2 100%) !important; animation-delay:.12s; }
.feature-card-button:nth-child(3) { background:linear-gradient(140deg,#fff 0%,#e8f1ff 100%) !important; animation-delay:.24s; }
.feature-card-button:nth-child(4) { background:linear-gradient(140deg,#fff 0%,#e5fbf4 100%) !important; animation-delay:.36s; }
.feature-card-button:hover {
    transform:translateY(-8px) scale(1.025) !important; filter:saturate(1.12);
    box-shadow:0 20px 38px rgba(113,83,184,.18),0 0 0 2px rgba(174,139,255,.28),0 0 24px rgba(241,107,168,.16) !important;
}
.feature-card-button:active { transform:scale(.98) !important; }
@keyframes cardFloat { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-4px)} }
.panel, [class*="panel"] {
    border:1px solid rgba(255,255,255,.9) !important; border-radius:23px !important;
    background:rgba(255,255,255,.76) !important; color:var(--ink) !important;
    box-shadow:0 14px 38px rgba(89,91,145,.10),inset 0 1px 0 #fff !important;
    backdrop-filter:blur(18px); -webkit-backdrop-filter:blur(18px);
}
button.primary {
    background:linear-gradient(105deg,#8054e9,#bd62d9 55%,#ef75a8) !important;
    border:1px solid rgba(255,255,255,.7) !important; color:#fff !important;
    font-weight:850 !important; border-radius:15px !important; min-height:48px !important;
    box-shadow:0 9px 22px rgba(143,83,206,.22) !important;
    transition:transform .2s ease,filter .2s ease,box-shadow .2s ease !important;
}
button.primary:hover { filter:brightness(1.06); transform:translateY(-2px); box-shadow:0 13px 28px rgba(143,83,206,.3) !important; }
button.secondary, button.stop { border-radius:14px !important; }
input, textarea, [data-testid="textbox"], .wrap { border-radius:13px !important; }
label, .prose, .markdown { color:#26324b !important; }

/* Clear dark headings throughout the app, with a gentle hover highlight. */
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container h4,
.gradio-container .prose h1,
.gradio-container .prose h2,
.gradio-container .prose h3 {
    color:#24133f !important;
    font-weight:850 !important;
    transition:color .22s ease, background-color .22s ease, box-shadow .22s ease !important;
    border-radius:8px !important;
}
.gradio-container h1:hover,
.gradio-container h2:hover,
.gradio-container h3:hover,
.gradio-container h4:hover,
.gradio-container .prose h1:hover,
.gradio-container .prose h2:hover,
.gradio-container .prose h3:hover {
    color:#7138c8 !important;
    background:rgba(229,216,255,.58) !important;
    box-shadow:0 0 0 7px rgba(229,216,255,.58) !important;
}

/* Keep ordinary text dark; reserve white for text on intentionally dark controls. */
.gradio-container p,
.gradio-container li,
.gradio-container td,
.gradio-container th,
.gradio-container .prose,
.gradio-container .markdown {
    color:#202a40;
}

/* Clean, open AI answer presentation: no textbox-like result container. */
.ai-answer {
    width:100% !important;
    padding:10px 4px 24px !important;
    margin:8px 0 20px !important;
    border:0 !important;
    border-radius:0 !important;
    background:transparent !important;
    box-shadow:none !important;
    color:#293650 !important;
    font-size:16px !important;
    line-height:1.85 !important;
    overflow:visible !important;
}
/* Keep every generated answer clearly readable in solid black. */
.ai-answer,
.ai-answer *,
.ai-answer .prose,
.ai-answer .markdown,
.ai-answer p,
.ai-answer li,
.ai-answer strong,
.ai-answer em,
.ai-answer a,
.ai-answer td,
.ai-answer th {
    color:#000000 !important;
}
.ai-answer h1, .ai-answer h2, .ai-answer h3 {
    color:#000000 !important;
    font-weight:850 !important;
    line-height:1.35 !important;
    margin:24px 0 12px !important;
}
.ai-answer h1 { font-size:27px !important; }
.ai-answer h2 { font-size:23px !important; }
.ai-answer h3 { font-size:19px !important; }
.ai-answer h1:hover,
.ai-answer h2:hover,
.ai-answer h3:hover {
    color:#7138c8 !important;
    background:rgba(229,216,255,.62) !important;
    box-shadow:0 0 0 7px rgba(229,216,255,.62) !important;
    border-radius:8px !important;
}
.ai-answer p { margin:10px 0 14px !important; }
.ai-answer ul, .ai-answer ol {
    padding-left:26px !important;
    margin:10px 0 18px !important;
}
.ai-answer li { margin:7px 0 !important; padding-left:4px !important; }
.ai-answer strong { color:#5534a5 !important; font-weight:800 !important; }
.ai-answer blockquote {
    border-left:4px solid #b78af4 !important;
    background:linear-gradient(100deg,rgba(239,231,255,.72),rgba(255,239,247,.55)) !important;
    padding:12px 18px !important;
    border-radius:0 14px 14px 0 !important;
    margin:16px 0 !important;
}
.ai-answer pre {
    border:1px solid #d8c9f2 !important;
    border-radius:15px !important;
    background:#f3efff !important;
    color:#17132b !important;
    padding:16px !important;
    overflow-x:auto !important;
}
/* Make inline code readable instead of dark text on a dark code background. */
.ai-answer :not(pre) > code,
.ai-answer code {
    color:#17132b !important;
    background:#e9e1fb !important;
    border:1px solid #d6c8f1 !important;
    border-radius:6px !important;
    padding:2px 6px !important;
    font-family:Consolas, "Courier New", monospace !important;
    font-size:.92em !important;
    font-weight:650 !important;
    text-shadow:none !important;
}
.ai-answer pre code,
.ai-answer pre code * {
    color:#17132b !important;
    background:transparent !important;
    border:0 !important;
    padding:0 !important;
    text-shadow:none !important;
}
.ai-answer a {
    color:#4b2992 !important;
    text-decoration:underline !important;
    font-weight:700 !important;
}
.ai-answer table {
    width:100% !important;
    border-collapse:collapse !important;
    margin:16px 0 !important;
    border-radius:12px !important;
    overflow:hidden !important;
}
.ai-answer th {
    background:#eee7ff !important;
    color:#593a9e !important;
    font-weight:800 !important;
}
.ai-answer th, .ai-answer td {
    border:1px solid #e6def5 !important;
    padding:10px 12px !important;
    text-align:left !important;
}
.ai-answer hr {
    border:0 !important;
    border-top:1px solid #e8def8 !important;
    margin:22px 0 !important;
}

/* =========================================================
   HIGH-CONTRAST EVALUATION RESULTS
   The feedback area stays white even if the browser/Gradio
   theme or the surrounding panel uses a dark surface.
   ========================================================= */
.feedback-display,
#coding-feedback-output,
#mock-feedback-output {
    display:block !important;
    width:100% !important;
    box-sizing:border-box !important;
    background:#ffffff !important;
    color:#172033 !important;
    border:1px solid #d8dcec !important;
    border-left:5px solid #8054e9 !important;
    border-radius:16px !important;
    padding:22px 26px !important;
    margin:18px 0 12px !important;
    box-shadow:0 8px 24px rgba(31,41,55,.10) !important;
    font-size:16px !important;
    line-height:1.8 !important;
    opacity:1 !important;
    text-shadow:none !important;
}
.feedback-display *,
#coding-feedback-output *,
#mock-feedback-output * {
    color:#172033 !important;
    opacity:1 !important;
    text-shadow:none !important;
}
.feedback-display h1,
.feedback-display h2,
.feedback-display h3,
#coding-feedback-output h1,
#coding-feedback-output h2,
#coding-feedback-output h3,
#mock-feedback-output h1,
#mock-feedback-output h2,
#mock-feedback-output h3 {
    color:#4c268f !important;
    font-weight:850 !important;
    line-height:1.35 !important;
    margin:20px 0 10px !important;
}
.feedback-display h1, #coding-feedback-output h1, #mock-feedback-output h1 { font-size:27px !important; }
.feedback-display h2, #coding-feedback-output h2, #mock-feedback-output h2 { font-size:23px !important; }
.feedback-display h3, #coding-feedback-output h3, #mock-feedback-output h3 { font-size:19px !important; }
.feedback-display p,
.feedback-display li,
#coding-feedback-output p,
#coding-feedback-output li,
#mock-feedback-output p,
#mock-feedback-output li {
    color:#263247 !important;
    font-size:16px !important;
}
.feedback-display strong,
#coding-feedback-output strong,
#mock-feedback-output strong {
    color:#45217f !important;
    font-weight:850 !important;
}
.feedback-display pre,
#coding-feedback-output pre,
#mock-feedback-output pre {
    background:#f3f5fb !important;
    color:#172033 !important;
    border:1px solid #d7ddeb !important;
    border-radius:12px !important;
    padding:16px !important;
    overflow-x:auto !important;
}
.feedback-display pre code,
#coding-feedback-output pre code,
#mock-feedback-output pre code {
    color:#172033 !important;
    background:transparent !important;
}

/* =========================================================
   CLEAR SUBJECT / DIFFICULTY DROPDOWN MENUS
   Keep the expanded option list above nearby components.
   ========================================================= */
#subject-dropdown,
#difficulty-dropdown {
    position:relative !important;
    z-index:40 !important;
}
.gradio-container [role="listbox"],
.gradio-container [data-testid*="dropdown"] [role="listbox"],
.gradio-container .options,
.gradio-container ul.options {
    background:#ffffff !important;
    color:#172033 !important;
    border:1px solid #cbd3e1 !important;
    border-radius:12px !important;
    box-shadow:0 14px 32px rgba(25,35,55,.20) !important;
    z-index:99999 !important;
    max-height:300px !important;
    overflow-y:auto !important;
}
.gradio-container [role="option"],
.gradio-container .options li,
.gradio-container ul.options li,
.gradio-container [data-testid*="dropdown"] li {
    background:#ffffff !important;
    color:#172033 !important;
    opacity:1 !important;
    font-weight:600 !important;
    padding:10px 14px !important;
}
.gradio-container [role="option"]:hover,
.gradio-container [role="option"][aria-selected="true"],
.gradio-container .options li:hover,
.gradio-container ul.options li:hover,
.gradio-container [data-testid*="dropdown"] li:hover {
    background:#eee8ff !important;
    color:#4c268f !important;
}
#subject-dropdown input,
#difficulty-dropdown input,
#subject-dropdown [role="combobox"],
#difficulty-dropdown [role="combobox"] {
    color:#172033 !important;
    background:#ffffff !important;
}

footer { display:none !important; }
#help-chat-launcher {
    position:fixed !important; right:22px !important; bottom:22px !important; z-index:10001 !important;
    width:64px !important; min-width:64px !important; height:64px !important;
    border:2px solid rgba(255,255,255,.9) !important; border-radius:50% !important;
    color:#fff !important; font-size:28px !important;
    background:linear-gradient(135deg,#8657ed,#e765ad 65%,#ff9b83) !important;
    box-shadow:0 9px 28px rgba(142,75,202,.32),0 0 24px rgba(241,107,168,.3) !important;
    animation:helpBounce 2.5s ease-in-out infinite,helpGlow 2.1s ease-in-out infinite alternate;
}
#help-chat-launcher:hover { transform:translateY(-5px) scale(1.07) !important; }
#help-chat-panel {
    position:fixed !important; right:22px !important; bottom:98px !important; z-index:10000 !important;
    width:min(380px,calc(100vw - 28px)) !important; max-height:min(550px,calc(100vh - 125px)) !important;
    overflow:auto !important; padding:15px !important; border:1px solid rgba(255,255,255,.85) !important;
    border-radius:24px !important; background:rgba(255,255,255,.92) !important; color:#34405c !important;
    box-shadow:0 22px 65px rgba(88,72,140,.22),0 0 25px rgba(241,107,168,.12) !important;
    backdrop-filter:blur(24px) !important; -webkit-backdrop-filter:blur(24px) !important;
}
/* Open help-chat window: white surfaces and strong readable contrast. */
#help-chat-panel,
#help-chat-panel > *,
#help-chat-panel [data-testid="chatbot"],
#help-chat-panel .wrap,
#help-chat-panel .bubble-wrap,
#help-chat-panel .message-wrap {
    background:#ffffff !important;
    color:#111111 !important;
}
#help-chat-panel h1,
#help-chat-panel h2,
#help-chat-panel h3,
#help-chat-panel p,
#help-chat-panel label,
#help-chat-panel span,
#help-chat-panel textarea,
#help-chat-panel input {
    color:#111111 !important;
}
#help-chat-panel [data-testid="chatbot"] {
    border:1px solid #ded7ee !important;
    border-radius:16px !important;
}
#help-chat-panel [data-testid="chatbot"] * {
    color:#111111 !important;
}
#help-chat-panel [data-testid="chatbot"] .message.user,
#help-chat-panel [data-testid="chatbot"] .message.user *,
#help-chat-panel [data-testid="chatbot"] .user {
    color:#ffffff !important;
}
#help-chat-panel input,
#help-chat-panel textarea {
    background:#ffffff !important;
    border:1px solid #cfc7df !important;
}
#help-chat-panel .wrap, #help-chat-panel .bubble-wrap { border-radius:14px !important; }
@keyframes helpBounce { 0%,100%{transform:translateY(0)} 50%{transform:translateY(-6px)} }
@keyframes helpGlow { from{filter:drop-shadow(0 0 3px rgba(167,139,250,.3))} to{filter:drop-shadow(0 0 13px rgba(241,107,168,.7))} }
@media(max-width:850px) { #app-header{padding:27px 22px;border-radius:23px} .feature-card-button{min-height:120px !important;padding:15px !important} }
@media(max-width:480px) { #app-header{padding:23px 18px} .hero-subtitle{font-size:14px} .dashboard-welcome{padding:16px} .feature-card-button{min-height:108px !important;padding:12px !important;font-size:13px !important} }
@media(prefers-reduced-motion:reduce) { *,*::before,*::after{animation:none !important;transition:none !important;scroll-behavior:auto !important} }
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
                        value="Beginner",
                        elem_id="difficulty-dropdown"
                    )
                    subject = gr.Dropdown(
                        [
                            "Python", "Java", "C", "C++", "Data Structures and Algorithms",
                            "DBMS", "SQL", "Operating System", "Computer Networks",
                            "Object-Oriented Programming", "Web Development"
                        ],
                        label="Technical Interview Subject",
                        value="Python",
                        info="Mock Interview asks questions only from this selected technical subject.",
                        elem_id="subject-dropdown"
                    )

                practice_request = gr.Textbox(
                    label="Enter a topic (optional)",
                    placeholder="Leave blank or type 'random' to generate questions from a random topic.",
                    info="Aptitude/Reasoning: leave this empty if you do not know any topic. AI will choose one for you.",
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

            gr.Markdown("## 🤖 AI Response")
            output = gr.Markdown(
                value="✨ Your AI-generated result will appear here.",
                elem_classes=["ai-answer"]
            )
            generated_result_state = gr.State("")
            answer_output = gr.Markdown(
                value="",
                visible=False,
                elem_classes=["ai-answer", "answer-key-display"]
            )

            with gr.Group(elem_classes=["panel"], visible=False) as coding_solution_panel:
                gr.Markdown("## 💻 Solve the Coding Problem")
                coding_solution = gr.Code(
                    label="Write your solution",
                    language="python",
                    lines=14
                )
                evaluate_coding_btn = gr.Button("Check My Solution", variant="primary")
                coding_feedback = gr.Markdown(
                    value="",
                    elem_id="coding-feedback-output",
                    elem_classes=["ai-answer", "feedback-display"]
                )

            with gr.Group(elem_classes=["panel"], visible=False) as mock_answer_panel:
                gr.Markdown(
                    "## 💻 Your Technical Interview Answer\n"
                    "Answer the subject-specific technical question above. "
                    "Explain the concept, steps, logic, or code where relevant."
                )
                mock_answer = gr.Textbox(
                    label="Your technical answer",
                    placeholder="Type your technical explanation, approach, or code here...",
                    lines=8
                )
                evaluate_mock_btn = gr.Button("📊 Evaluate Technical Answer", variant="primary")
                mock_feedback = gr.Markdown(
                    value="",
                    elem_id="mock-feedback-output",
                    elem_classes=["ai-answer", "feedback-display"]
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
            outputs=[output, answer_output, generated_result_state],
            show_progress="minimal"
        )

        open_coding_solution_btn.click(
            fn=show_coding_solution,
            inputs=[],
            outputs=[coding_solution_panel]
        )

        evaluate_coding_btn.click(
            fn=evaluate_coding_solution_for_ui,
            inputs=[generated_result_state, coding_solution],
            outputs=[coding_feedback],
            show_progress="minimal"
        )

        evaluate_mock_btn.click(
            fn=evaluate_mock_answer,
            inputs=[generated_result_state, mock_answer, gr.State(None)],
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
