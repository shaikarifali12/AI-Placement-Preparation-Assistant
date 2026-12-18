
import os
import uuid
import tempfile
import shutil
import requests
import random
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

MODEL_NAME = os.environ.get(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

FIREBASE_PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID")
FIREBASE_PROJECT_KEY = os.environ.get("FIREBASE_PROJECT_KEY")

client = None

if API_KEY:
    client = genai.Client(api_key=API_KEY)


# =========================================================
# GENERAL HELPERS
# =========================================================

def current_time():
    return datetime.now(timezone.utc).isoformat()


def safe_error_message(error):
    message = str(error)

    if "429" in message or "RESOURCE_EXHAUSTED" in message:
        return "Gemini request limit reached. Please wait and try again."

    if "404" in message or "NOT_FOUND" in message:
        return (
            "Gemini model not found. Check the model available in "
            "Google AI Studio and set GEMINI_MODEL in Render."
        )

    if "401" in message or "403" in message:
        return "API authentication failed. Please check your API key."

    print("AI Error:", message)
    return "Something went wrong. Please try again."


def generate_ai_response(prompt, max_tokens=1800):

    if not API_KEY or client is None:
        return "Error: Gemini API key is missing."

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "max_output_tokens": max_tokens
            }
        )

        if response and response.text:
            return response.text

        return "The AI did not return a response. Please try again."

    except Exception as error:
        print("Gemini Error:", error)
        return safe_error_message(error)


# =========================================================
# FIREBASE AUTHENTICATION
# =========================================================

def firebase_auth(email, password, action):

    if not FIREBASE_PROJECT_KEY:
        return None, "Firebase Project Key is missing."

    if not email or not password:
        return None, "Please enter your email and password."

    if action == "signup" and len(password) < 6:
        return None, "Password must contain at least 6 characters."

    endpoint = (
        "signUp" if action == "signup"
        else "signInWithPassword"
    )

    url = (
        "https://identitytoolkit.googleapis.com/v1/accounts:"
        + endpoint
        + "?key="
        + FIREBASE_PROJECT_KEY
    )

    payload = {
        "email": email.strip(),
        "password": password,
        "returnSecureToken": True
    }

    try:
        response = requests.post(
            url,
            json=payload,
            timeout=20
        )

        data = response.json()

        if response.status_code != 200:

            error_code = data.get(
                "error", {}
            ).get("message", "")

            messages = {
                "EMAIL_EXISTS": "This email is already registered.",
                "INVALID_EMAIL": "Please enter a valid email address.",
                "INVALID_LOGIN_CREDENTIALS": "Incorrect email or password.",
                "EMAIL_NOT_FOUND": "No account found with this email.",
                "INVALID_PASSWORD": "Incorrect password.",
                "WEAK_PASSWORD": "Password must contain at least 6 characters.",
                "USER_DISABLED": "This account has been disabled."
            }

            return None, messages.get(
                error_code,
                "Authentication failed. Please check your details."
            )

        auth_data = {
            "uid": data.get("localId"),
            "email": data.get("email"),
            "token": data.get("idToken"),
            "refresh_token": data.get("refreshToken"),
            "expires_in": data.get("expiresIn")
        }

        if not auth_data["uid"] or not auth_data["token"]:
            return None, "Firebase authentication response was incomplete."

        return auth_data, "Success"

    except requests.RequestException as error:
        print("Firebase Authentication Error:", error)
        return None, "Unable to connect to Firebase. Please try again."


def firebase_signup(email, password):
    return firebase_auth(email, password, "signup")


def firebase_login(email, password):
    return firebase_auth(email, password, "login")


def firebase_logout():
    return None


def is_logged_in(auth_data):
    return bool(
        auth_data
        and auth_data.get("uid")
        and auth_data.get("token")
    )


# =========================================================
# FORGOT PASSWORD - FIREBASE
# =========================================================

def firebase_password_reset(email):

    if not FIREBASE_PROJECT_KEY:
        return "Firebase Project Key is missing."

    if not email or not email.strip():
        return "Please enter your registered email address."

    url = (
        "https://identitytoolkit.googleapis.com/v1/accounts:sendOobCode?key="
        + FIREBASE_PROJECT_KEY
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

        if response.status_code == 200:
            return (
                "Password reset email sent successfully!\n\n"
                "Please check your inbox and follow the reset link "
                "to create your new password."
            )

        error_code = data.get(
            "error", {}
        ).get("message", "")

        messages = {
            "EMAIL_NOT_FOUND": "No account found with this email address.",
            "INVALID_EMAIL": "Please enter a valid email address.",
            "USER_DISABLED": "This account has been disabled."
        }

        return messages.get(
            error_code,
            "Unable to send reset email. Please check your email and try again."
        )

    except requests.RequestException as error:

        print("Password Reset Error:", error)

        return "Unable to connect to Firebase. Please try again."


# =========================================================
# FIREBASE TOKEN REFRESH
# =========================================================

def refresh_firebase_token(auth_data):

    if not auth_data or not auth_data.get("refresh_token"):
        return False

    url = (
        "https://securetoken.googleapis.com/v1/token?key="
        + FIREBASE_PROJECT_KEY
    )

    payload = {
        "grant_type": "refresh_token",
        "refresh_token": auth_data["refresh_token"]
    }

    try:

        response = requests.post(
            url,
            data=payload,
            timeout=20
        )

        data = response.json()

        if response.status_code != 200:
            print("Firebase Token Refresh Error:", data)
            return False

        auth_data["token"] = data.get("id_token")

        auth_data["refresh_token"] = data.get(
            "refresh_token",
            auth_data["refresh_token"]
        )

        return bool(auth_data.get("token"))

    except requests.RequestException as error:
        print("Token Refresh Error:", error)
        return False


# =========================================================
# FIREBASE ACTIVITY STORAGE
# =========================================================

def save_user_activity(auth_data, mode, question, result):

    if not is_logged_in(auth_data):
        return False

    if not FIREBASE_PROJECT_ID or not FIREBASE_PROJECT_KEY:
        print("Firebase configuration is missing.")
        return False

    document_id = str(uuid.uuid4())

    url = (
        "https://firestore.googleapis.com/v1/projects/"
        + FIREBASE_PROJECT_ID
        + "/databases/(default)/documents/users/"
        + auth_data["uid"]
        + "/activity/"
        + document_id
    )

    payload = {
        "fields": {
            "mode": {
                "stringValue": str(mode)
            },
            "question": {
                "stringValue": str(question)[:5000]
            },
            "result": {
                "stringValue": str(result)[:10000]
            },
            "createdAt": {
                "timestampValue": current_time()
            }
        }
    }

    headers = {
        "Authorization": "Bearer " + auth_data["token"],
        "Content-Type": "application/json"
    }

    try:

        response = requests.patch(
            url,
            headers=headers,
            json=payload,
            timeout=20
        )

        if response.status_code in (401, 403):

            if refresh_firebase_token(auth_data):

                headers["Authorization"] = (
                    "Bearer " + auth_data["token"]
                )

                response = requests.patch(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=20
                )

        if response.status_code not in (200, 201):
            print("Firestore Error:", response.text)
            return False

        return True

    except requests.RequestException as error:
        print("Firestore Storage Error:", error)
        return False


# =========================================================
# DOCUMENT READER
# =========================================================

def read_document(file):

    if file is None:
        return ""

    path = file.name if hasattr(file, "name") else str(file)

    extension = os.path.splitext(path)[1].lower()

    try:

        if extension == ".pdf":

            reader = PdfReader(path)
            text_content = []

            for page in reader.pages:

                page_text = page.extract_text()

                if page_text:
                    text_content.append(page_text)

            return "\n".join(text_content)

        elif extension == ".docx":

            document = Document(path)

            return "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

        elif extension == ".txt":

            with open(
                path,
                "r",
                encoding="utf-8",
                errors="ignore"
            ) as file_object:

                return file_object.read()

        return "Unsupported file format."

    except Exception as error:
        print("Document Reading Error:", error)
        return "Unable to read this document."


# =========================================================
# CONCEPT EXPLANATION
# =========================================================

def build_concept_prompt(question):

    return f"""
You are an expert programming and placement preparation tutor.

STUDENT QUESTION:
{question}

INSTRUCTIONS:

1. Understand exactly what the student is asking.
2. Do not give unrelated information.
3. Use simple English.
4. Explain difficult ideas step by step.
5. Use practical examples where useful.
6. Keep the answer focused on the question.

If the student asks for a definition:
- Give the definition.
- Explain it in simple words.
- Give an example.
- Mention important uses.

If the student asks for a program:
- Give complete runnable code.
- Explain the logic.
- Show sample input if applicable.
- Show the correct output.
- Explain the output.

If the student asks to debug code:
- Identify the error.
- Explain why it happens.
- Give corrected code where necessary.

If the student asks for a comparison:
- Explain both concepts.
- Give a comparison table.
- Add a simple example.

Use headings and numbered steps.
Do not invent outputs or claim code was executed.
"""


def concept_explanation(question, auth_data):

    if not question or not question.strip():
        return "Please enter your question."

    answer = generate_ai_response(
        build_concept_prompt(question),
        max_tokens=2200
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Concept Explanation",
            question,
            answer
        )

    return answer


# =========================================================
# TECHNICAL INTERVIEW
# =========================================================

def technical_interview(subject, difficulty, auth_data):

    random_id = uuid.uuid4().hex[:8]

    prompt = f"""
You are an expert technical interviewer for placement preparation.

Generate 5 FRESH and RANDOM technical interview questions.

Subject: {subject}
Difficulty: {difficulty}

Random generation identifier: {random_id}

IMPORTANT:
- Generate a different set of questions each time.
- Do not repeat common questions unnecessarily.
- Select questions randomly from different subtopics.
- Questions must match the selected subject and difficulty.
- Give the correct answer below each question.
- Include a simple example wherever useful.
- Use simple English.
- Number the questions from 1 to 5.

The questions should be useful for real placement interviews.
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=1800
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Technical Interview",
            subject + " - " + difficulty,
            answer
        )

    return answer


# =========================================================
# APTITUDE PRACTICE
# =========================================================

def aptitude_practice(user_request, difficulty, auth_data):

    if not user_request or not user_request.strip():
        user_request = "Generate a mixed aptitude practice set."

    random_id = uuid.uuid4().hex[:8]

    prompt = f"""
You are an expert aptitude trainer for placement examinations.

STUDENT REQUEST:
{user_request}

DIFFICULTY:
{difficulty}

Random generation identifier:
{random_id}

INSTRUCTIONS:

1. Generate a fresh aptitude practice set.
2. Do not restrict the number of questions to a fixed count.
3. Generate a useful set based on the student's request.
4. If the student asks for a specific topic, focus on that topic.
5. If the student asks for more questions, generate new questions.
6. Include multiple-choice options.
7. Use correct mathematical calculations.
8. Put the answer key in a separate section.
9. Explain each answer step by step.
10. Use simple English.

Topics may include:
- Simple Interest
- Compound Interest
- Percentages
- Profit and Loss
- Time and Work
- Time, Speed and Distance
- Average
- Ratio and Proportion
- Number System
- Probability
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=3500
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Aptitude Practice",
            user_request,
            answer
        )

    return answer


# =========================================================
# REASONING PRACTICE
# =========================================================

def reasoning_practice(user_request, difficulty, auth_data):

    if not user_request or not user_request.strip():
        user_request = "Generate a mixed reasoning practice set."

    random_id = uuid.uuid4().hex[:8]

    prompt = f"""
You are an expert logical reasoning trainer.

STUDENT REQUEST:
{user_request}

DIFFICULTY:
{difficulty}

Random generation identifier:
{random_id}

INSTRUCTIONS:

1. Generate a fresh reasoning practice set.
2. Do not restrict the number of questions to a fixed count.
3. Generate questions based on the student's request.
4. If the student requests a particular topic, focus on it.
5. If the student asks for more questions, generate new questions.
6. Give four multiple-choice options.
7. Provide the answer key separately.
8. Explain the correct answer clearly.
9. Use simple English.

Topics may include:
- Number Series
- Letter Series
- Coding and Decoding
- Blood Relations
- Direction Sense
- Analogy
- Classification
- Logical Puzzles
- Seating Arrangement
- Syllogisms
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=3500
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Reasoning Practice",
            user_request,
            answer
        )

    return answer


# =========================================================
# CODING PRACTICE - GENERATE QUESTION
# =========================================================

def generate_coding_question(subject, difficulty, auth_data):

    random_id = uuid.uuid4().hex[:8]

    prompt = f"""
You are an expert coding interview question setter.

Generate ONE fresh and random coding challenge.

Programming Language:
{subject}

Difficulty:
{difficulty}

Random generation identifier:
{random_id}

IMPORTANT:

1. Generate only ONE coding problem.
2. Do not give the solution.
3. Do not show the complete code.
4. Give a clear problem statement.
5. Give input format.
6. Give output format.
7. Give sample input.
8. Give sample output.
9. Explain the sample output.
10. Include important constraints.
11. Make sure the question is solvable.
12. Use the selected programming language.

End with:
"Write your solution in the answer box and click Evaluate My Code."
"""

    question = generate_ai_response(
        prompt,
        max_tokens=1400
    )

    if not question.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Coding Practice - Question",
            subject + " - " + difficulty,
            question
        )

    return question


# =========================================================
# CODING PRACTICE - EVALUATE SOLUTION
# =========================================================

def evaluate_coding_solution(
    coding_question,
    student_code,
    subject,
    auth_data
):

    if not coding_question:
        return "Generate a coding question first."

    if not student_code or not student_code.strip():
        return "Please write your code in the solution box."

    prompt = f"""
You are an expert programming interviewer and code reviewer.

PROGRAMMING LANGUAGE:
{subject}

CODING QUESTION:
{coding_question}

STUDENT'S SOLUTION:
{student_code}

Evaluate the student's solution carefully.

Provide:

1. Score out of 10.
2. Is the solution logically correct?
3. Syntax errors, if any.
4. Logical errors, if any.
5. Edge cases the student should consider.
6. Time complexity.
7. Space complexity.
8. Suggestions to improve the code.
9. Corrected complete solution.
10. Explanation of the corrected solution.

IMPORTANT:
- Evaluate according to the actual problem.
- Do not give a high score to incorrect code.
- Do not claim that code was executed.
- If code is incomplete, explain what is missing.
- Use simple English.
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=2500
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Coding Practice - Evaluation",
            coding_question,
            answer
        )

    return answer


# =========================================================
# RESUME ASSISTANT
# =========================================================

def resume_assistant(file, auth_data):

    if file is None:
        return "Please upload your resume."

    resume_text = read_document(file)

    if not resume_text or resume_text.startswith("Unable"):
        return "Could not read your resume."

    if resume_text.startswith("Unsupported"):
        return resume_text

    if not resume_text.strip():
        return "No readable text was found in the document."

    prompt = f"""
You are an experienced resume reviewer.

Review the following resume.

RESUME CONTENT:
{resume_text[:15000]}

Provide:

1. Resume Summary
2. Skills Identified
3. Education Review
4. Projects Review
5. Strengths
6. Areas to Improve
7. Grammar and Formatting Suggestions
8. ATS-Friendly Suggestions
9. Recommended Technical Skills
10. Overall Improvement Plan

Use simple English.

Do not invent qualifications, achievements, or experience.
Only make recommendations based on the provided resume.
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=2200
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Resume Assistant",
            "Resume Review",
            answer
        )

    return answer


# =========================================================
# MOCK INTERVIEW - GENERATE QUESTION
# =========================================================

def start_mock_interview(subject, difficulty, auth_data):

    random_id = uuid.uuid4().hex[:8]

    prompt = f"""
You are a professional placement interviewer.

Conduct a realistic mock interview.

Subject:
{subject}

Difficulty:
{difficulty}

Random generation identifier:
{random_id}

Generate ONE fresh interview question only.

IMPORTANT:
- Ask only one question.
- Do not give the answer.
- Do not give hints.
- Do not evaluate yet.
- Make the question suitable for the selected subject and difficulty.
- Wait for the candidate to answer.

Display only the interview question.
"""

    question = generate_ai_response(
        prompt,
        max_tokens=700
    )

    if not question.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Mock Interview",
            subject,
            question
        )

    return question


# =========================================================
# MOCK INTERVIEW - EVALUATE ANSWER
# =========================================================

def evaluate_mock_interview(
    question,
    candidate_answer,
    auth_data
):

    if not question or not question.strip():
        return "Please generate an interview question first."

    if not candidate_answer or not candidate_answer.strip():
        return "Please enter your interview answer."

    prompt = f"""
You are a professional technical interviewer.

INTERVIEW QUESTION:
{question}

CANDIDATE ANSWER:
{candidate_answer}

Evaluate the candidate's answer.

Provide:

1. Score out of 10.
2. Correctness.
3. Important points covered.
4. Missing points.
5. Mistakes.
6. Improved model answer.
7. Suggestions for improvement.

Be fair and constructive.
Use simple English.
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=1400
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Mock Interview Evaluation",
            question,
            answer
        )

    return answer


# =========================================================
# TECHNICAL ANSWER EVALUATION
# =========================================================

def evaluate_technical_answers(questions, answers, auth_data):

    if not questions or not answers:
        return "Please provide the questions and your answers."

    prompt = f"""
You are an experienced technical interviewer.

QUESTIONS:
{questions}

STUDENT ANSWERS:
{answers}

Evaluate each answer separately.

For every question provide:
1. Question.
2. Student's answer summary.
3. Correctness.
4. Score out of 10.
5. Missing points.
6. Correct model answer.
7. Improvement suggestions.

At the end:
- Calculate the total score.
- Give the overall feedback.
- Suggest topics to revise.

Be accurate and constructive.
"""

    answer = generate_ai_response(
        prompt,
        max_tokens=2200
    )

    if not answer.startswith("Error:"):

        save_user_activity(
            auth_data,
            "Technical Answer Evaluation",
            questions,
            answer
        )

    return answer


# =========================================================
# AUDIO ANSWER INFORMATION
# =========================================================

def audio_answer_information(audio_file):

    if audio_file is None:
        return "Please upload an audio recording."

    return (
        "Audio uploaded successfully.\n\n"
        "This version does not perform speech-to-text transcription. "
        "Please type your interview answer in the text box to receive "
        "AI evaluation."
    )


# =========================================================
# PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_text(file):

    if file is None:
        return ""

    try:

        reader = PdfReader(file.name)
        pages = []

        for page in reader.pages:

            content = page.extract_text()

            if content:
                pages.append(content)

        return "\n".join(pages)

    except Exception as error:
        print("PDF Extraction Error:", error)
        return ""


# =========================================================
# PDF BASED QUESTION ANSWERING
# =========================================================

def pdf_question_answer(file, question, auth_data):

    if file is None:
        return "Please upload a PDF document."

    if not question or not question.strip():
        return "Please enter your question."

    pdf_text = extract_pdf_text(file)

    if not pdf_text.strip():
        return "No readable text found in this PDF."

    if not API_KEY:
        return "Gemini API key is missing."

    temp_directory = tempfile.mkdtemp(
        prefix="placement_rag_"
    )

    try:

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        documents = splitter.create_documents(
            [pdf_text[:100000]]
        )

        if not documents:
            return "Unable to process the PDF content."

        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=API_KEY
        )

        vector_db = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            persist_directory=temp_directory
        )

        relevant_docs = vector_db.similarity_search(
            question,
            k=4
        )

        context = "\n\n".join(
            document.page_content
            for document in relevant_docs
        )

        prompt = f"""
You are a document-based study assistant.

Answer the student's question using the PDF context below.

PDF CONTEXT:
{context}

STUDENT QUESTION:
{question}

INSTRUCTIONS:
1. Use the PDF context as your main source.
2. Explain in simple English.
3. Give a clear and direct answer.
4. If the answer is not available in the PDF, clearly say so.
5. Do not invent information.
6. Use examples only when helpful.
"""

        answer = generate_ai_response(
            prompt,
            max_tokens=1800
        )

        if not answer.startswith("Error:"):

            save_user_activity(
                auth_data,
                "PDF Based Q&A",
                question,
                answer
            )

        return answer

    except Exception as error:

        print("PDF Q&A Error:", error)

        return "Unable to process this PDF. Check the document and try again."

    finally:

        shutil.rmtree(
            temp_directory,
            ignore_errors=True
        )


# =========================================================
# AUTHENTICATION UI FUNCTIONS
# =========================================================

def signup_action(email, password):

    auth_data, message = firebase_signup(
        email,
        password
    )

    if auth_data:

        return (
            auth_data,
            gr.update(visible=False),
            gr.update(visible=True),
            "Account created successfully. Welcome!"
        )

    return (
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        message
    )


def login_action(email, password):

    auth_data, message = firebase_login(
        email,
        password
    )

    if auth_data:

        return (
            auth_data,
            gr.update(visible=False),
            gr.update(visible=True),
            "Login successful. Welcome back!"
        )

    return (
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        message
    )


def logout_action():

    return (
        None,
        gr.update(visible=True),
        gr.update(visible=False),
        "You have logged out successfully."
    )


# =========================================================
# FORGOT PASSWORD UI FUNCTIONS
# =========================================================

def show_forgot_password():

    return (
        gr.update(visible=True),
        "Enter your registered email address."
    )


def send_reset_email(email):

    message = firebase_password_reset(email)

    return message


# =========================================================
# MODE VISIBILITY
# =========================================================

def update_fields(selected_mode):

    is_concept = selected_mode == "Concept Explanation"
    is_pdf = selected_mode == "PDF Based Q&A"
    is_resume = selected_mode == "Resume Assistant"
    is_mock = selected_mode == "Mock Interview"
    is_technical = selected_mode == "Technical Interview"
    is_aptitude = selected_mode == "Aptitude Practice"
    is_reasoning = selected_mode == "Reasoning Practice"
    is_coding = selected_mode == "Coding Practice"

    show_difficulty = (
        is_technical
        or is_aptitude
        or is_reasoning
        or is_coding
        or is_mock
    )

    show_subject = (
        is_technical
        or is_coding
        or is_mock
    )

    show_practice_request = (
        is_aptitude
        or is_reasoning
    )

    show_coding_question = is_coding
    show_coding_solution = is_coding
    show_coding_evaluate = is_coding

    return (

        gr.update(
            visible=is_concept or is_pdf
        ),

        gr.update(
            visible=is_pdf
        ),

        gr.update(
            visible=is_resume
        ),

        gr.update(
            visible=show_difficulty
        ),

        gr.update(
            visible=show_subject
        ),

        gr.update(
            visible=show_practice_request
        ),

        gr.update(
            visible=is_mock
        ),

        gr.update(
            visible=is_mock
        ),

        gr.update(
            visible=is_mock
        ),

        gr.update(
            visible=is_mock
        ),

        gr.update(
            visible=is_technical
        ),

        gr.update(
            visible=is_technical
        ),

        gr.update(
            visible=is_technical
        ),

        gr.update(
            visible=show_coding_question
        ),

        gr.update(
            visible=show_coding_solution
        ),

        gr.update(
            visible=show_coding_evaluate
        )
    )


# =========================================================
# MAIN SUBMIT FUNCTION
# =========================================================

def run_assistant(
    mode,
    question,
    pdf_file,
    resume_file,
    difficulty,
    subject,
    practice_request,
    interview_question,
    interview_answer,
    audio_file,
    technical_answers,
    coding_question,
    coding_solution,
    auth_data
):

    if not is_logged_in(auth_data):
        return "Please login before using the assistant."

    if mode == "Concept Explanation":

        return concept_explanation(
            question,
            auth_data
        )

    elif mode == "Technical Interview":

        return technical_interview(
            subject,
            difficulty,
            auth_data
        )

    elif mode == "Aptitude Practice":

        return aptitude_practice(
            practice_request,
            difficulty,
            auth_data
        )

    elif mode == "Reasoning Practice":

        return reasoning_practice(
            practice_request,
            difficulty,
            auth_data
        )

    elif mode == "Coding Practice":

        return generate_coding_question(
            subject,
            difficulty,
            auth_data
        )

    elif mode == "Resume Assistant":

        return resume_assistant(
            resume_file,
            auth_data
        )

    elif mode == "Mock Interview":

        return start_mock_interview(
            subject,
            difficulty,
            auth_data
        )

    elif mode == "PDF Based Q&A":

        return pdf_question_answer(
            pdf_file,
            question,
            auth_data
        )

    return "Please select a valid feature."


# =========================================================
# PROFESSIONAL GRADIO UI
# =========================================================

CUSTOM_CSS = """
.gradio-container {
    background: linear-gradient(135deg, #080d22, #111b3d, #17133b) !important;
    color: white !important;
}

#main-title {
    text-align: center;
    font-size: 36px;
    font-weight: 800;
    color: #ffffff;
}

#subtitle {
    text-align: center;
    color: #b9c5ff;
    font-size: 16px;
}

.panel {
    background: rgba(255,255,255,0.07) !important;
    border: 1px solid rgba(255,255,255,0.15) !important;
    border-radius: 18px !important;
    padding: 18px !important;
}

.feature-card {
    background: linear-gradient(135deg, #222b55, #34306e) !important;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 14px;
    padding: 12px;
    text-align: center;
}

button.primary {
    background: linear-gradient(90deg, #625bff, #a855f7) !important;
    color: white !important;
    border: none !important;
}

textarea, input {
    background: #151d3c !important;
    color: white !important;
}

footer {
    display: none !important;
}
"""


with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS,
    title="AI Placement Preparation Assistant"
) as demo:

    auth_state = gr.State(None)

    gr.Markdown(
        "# AI Placement Preparation Assistant",
        elem_id="main-title"
    )

    gr.Markdown(
        "Your AI-powered companion for learning, coding and placements.",
        elem_id="subtitle"
    )

    # -----------------------------------------------------
    # LOGIN AND SIGNUP
    # -----------------------------------------------------

    with gr.Column(
        visible=True,
        elem_classes=["panel"]
    ) as auth_panel:

        gr.Markdown("## Account Login / Registration")

        email_input = gr.Textbox(
            label="Email Address",
            placeholder="Enter your email"
        )

        password_input = gr.Textbox(
            label="Password",
            type="password",
            placeholder="Enter your password"
        )

        with gr.Row():

            login_button = gr.Button(
                "Login",
                variant="primary"
            )

            signup_button = gr.Button(
                "Create Account"
            )

        # -------------------------------------------------
        # FORGOT PASSWORD BUTTON AND PANEL
        # -------------------------------------------------

        forgot_password_button = gr.Button(
            "Forgot Password?",
            variant="secondary"
        )

        with gr.Column(
            visible=False
        ) as forgot_password_panel:

            gr.Markdown("### Reset Your Password")

            forgot_email_input = gr.Textbox(
                label="Registered Email Address",
                placeholder="Enter your registered email"
            )

            send_reset_button = gr.Button(
                "Send Reset Link",
                variant="primary"
            )

            forgot_password_message = gr.Markdown("")

        auth_message = gr.Markdown("")

    # -----------------------------------------------------
    # DASHBOARD
    # -----------------------------------------------------

    with gr.Column(
        visible=False,
        elem_classes=["panel"]
    ) as dashboard:

        with gr.Row():

            gr.Markdown("## Placement Preparation Dashboard")

            logout_button = gr.Button(
                "Logout",
                variant="stop"
            )

        gr.Markdown(
            """
            ### Available AI Features

            - Concept Explanation
            - Technical Interview
            - Aptitude Practice
            - Reasoning Practice
            - Coding Practice
            - Resume Assistant
            - Mock Interview
            - PDF Based Q&A
            """
        )

        mode = gr.Dropdown(
            choices=[
                "Concept Explanation",
                "Technical Interview",
                "Aptitude Practice",
                "Reasoning Practice",
                "Coding Practice",
                "Resume Assistant",
                "Mock Interview",
                "PDF Based Q&A"
            ],
            value="Concept Explanation",
            label="Select AI Feature"
        )

        # -------------------------------------------------
        # CONCEPT / PDF QUESTION
        # -------------------------------------------------

        question_input = gr.Textbox(
            label="Enter Your Question",
            placeholder="Example: What is Python?",
            lines=4,
            visible=True
        )

        # -------------------------------------------------
        # PDF UPLOAD
        # -------------------------------------------------

        pdf_upload = gr.File(
            label="Upload PDF Document",
            file_types=[".pdf"],
            visible=False
        )

        # -------------------------------------------------
        # RESUME UPLOAD
        # -------------------------------------------------

        resume_upload = gr.File(
            label="Upload Resume",
            file_types=[".pdf", ".docx", ".txt"],
            visible=False
        )

        # -------------------------------------------------
        # DIFFICULTY
        # -------------------------------------------------

        difficulty_input = gr.Dropdown(
            choices=[
                "Easy",
                "Medium",
                "Hard"
            ],
            value="Medium",
            label="Difficulty Level",
            visible=False
        )

        # -------------------------------------------------
        # SUBJECT
        # -------------------------------------------------

        subject_input = gr.Dropdown(
            choices=[
                "Python",
                "C Programming",
                "Java",
                "C++",
                "Data Structures",
                "Algorithms",
                "DBMS",
                "Operating Systems",
                "Computer Networks",
                "SQL",
                "Web Development",
                "Artificial Intelligence",
                "Machine Learning"
            ],
            value="Python",
            label="Select Subject",
            visible=False
        )

        # -------------------------------------------------
        # APTITUDE / REASONING REQUEST BOX
        # -------------------------------------------------

        practice_request_input = gr.Textbox(
            label="What do you want to practice?",
            placeholder=(
                "Example: Give me percentage questions. "
                "Or: Generate more difficult questions."
            ),
            lines=3,
            visible=False
        )

        # -------------------------------------------------
        # MOCK INTERVIEW FIELDS
        # -------------------------------------------------

        interview_question_input = gr.Textbox(
            label="Generated Interview Question",
            placeholder="Click Generate AI Response to get a question.",
            lines=4,
            interactive=False,
            visible=False
        )

        interview_answer_input = gr.Textbox(
            label="Your Interview Answer",
            placeholder="Type your answer here.",
            lines=5,
            visible=False
        )

        audio_upload = gr.Audio(
            label="Optional Audio Recording",
            type="filepath",
            visible=False
        )

        evaluate_mock_button = gr.Button(
            "Evaluate My Answer",
            visible=False
        )

        # -------------------------------------------------
        # TECHNICAL ANSWER EVALUATION
        # -------------------------------------------------

        technical_answers_input = gr.Textbox(
            label="Paste Questions and Your Answers",
            placeholder="Paste the interview questions and your answers here.",
            lines=7,
            visible=False
        )

        evaluate_technical_button = gr.Button(
            "Evaluate Technical Answers",
            visible=False
        )

        technical_feedback_output = gr.Markdown(
            visible=False
        )

        # -------------------------------------------------
        # CODING PRACTICE FIELDS
        # -------------------------------------------------

        coding_question_input = gr.Textbox(
            label="AI Generated Coding Question",
            placeholder="Click Generate AI Response to get a coding challenge.",
            lines=9,
            interactive=False,
            visible=False
        )

        coding_solution_input = gr.Textbox(
            label="Write Your Code Here",
            placeholder="Write your complete solution here...",
            lines=12,
            visible=False
        )

        evaluate_coding_button = gr.Button(
            "Evaluate My Code",
            variant="primary",
            visible=False
        )

        coding_feedback_output = gr.Markdown(
            visible=False
        )

        # -------------------------------------------------
        # MAIN GENERATE BUTTON
        # -------------------------------------------------

        submit_button = gr.Button(
            "Generate AI Response",
            variant="primary"
        )

        output = gr.Markdown(
            label="AI Response"
        )

    # =====================================================
    # AUTH EVENTS
    # =====================================================

    login_button.click(
        fn=login_action,
        inputs=[
            email_input,
            password_input
        ],
        outputs=[
            auth_state,
            auth_panel,
            dashboard,
            auth_message
        ]
    )

    signup_button.click(
        fn=signup_action,
        inputs=[
            email_input,
            password_input
        ],
        outputs=[
            auth_state,
            auth_panel,
            dashboard,
            auth_message
        ]
    )

    logout_button.click(
        fn=logout_action,
        inputs=[],
        outputs=[
            auth_state,
            auth_panel,
            dashboard,
            auth_message
        ]
    )

    # =====================================================
    # FORGOT PASSWORD EVENTS
    # =====================================================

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
        inputs=[
            forgot_email_input
        ],
        outputs=[
            forgot_password_message
        ]
    )

    # =====================================================
    # MODE CHANGE EVENT
    # =====================================================

    mode.change(
        fn=update_fields,
        inputs=[mode],
        outputs=[
            question_input,
            pdf_upload,
            resume_upload,
            difficulty_input,
            subject_input,
            practice_request_input,
            interview_question_input,
            interview_answer_input,
            audio_upload,
            evaluate_mock_button,
            technical_answers_input,
            evaluate_technical_button,
            technical_feedback_output,
            coding_question_input,
            coding_solution_input,
            evaluate_coding_button
        ]
    )

    # =====================================================
    # MAIN AI GENERATION EVENT
    # =====================================================

    def generate_and_display(
        mode_value,
        question,
        pdf_file,
        resume_file,
        difficulty,
        subject,
        practice_request,
        interview_answer,
        audio_file,
        technical_answers,
        coding_question,
        coding_solution,
        auth_data
    ):

        result = run_assistant(
            mode_value,
            question,
            pdf_file,
            resume_file,
            difficulty,
            subject,
            practice_request,
            "",
            interview_answer,
            audio_file,
            technical_answers,
            coding_question,
            coding_solution,
            auth_data
        )

        if mode_value == "Mock Interview":

            return (
                result,
                result
            )

        if mode_value == "Coding Practice":

            return (
                result,
                result
            )

        return (
            "",
            result
        )

    submit_button.click(
        fn=generate_and_display,
        inputs=[
            mode,
            question_input,
            pdf_upload,
            resume_upload,
            difficulty_input,
            subject_input,
            practice_request_input,
            interview_answer_input,
            audio_upload,
            technical_answers_input,
            coding_question_input,
            coding_solution_input,
            auth_state
        ],
        outputs=[
            interview_question_input,
            output
        ]
    )

    # =====================================================
    # MOCK INTERVIEW EVALUATION
    # =====================================================

    evaluate_mock_button.click(
        fn=evaluate_mock_interview,
        inputs=[
            interview_question_input,
            interview_answer_input,
            auth_state
        ],
        outputs=[output]
    )

    # =====================================================
    # TECHNICAL ANSWER EVALUATION
    # =====================================================

    evaluate_technical_button.click(
        fn=evaluate_technical_answers,
        inputs=[
            interview_question_input,
            technical_answers_input,
            auth_state
        ],
        outputs=[technical_feedback_output]
    )

    # =====================================================
    # CODING SOLUTION EVALUATION
    # =====================================================

    evaluate_coding_button.click(
        fn=evaluate_coding_solution,
        inputs=[
            coding_question_input,
            coding_solution_input,
            subject_input,
            auth_state
        ],
        outputs=[coding_feedback_output]
    )

    # =====================================================
    # AUDIO INFORMATION EVENT
    # =====================================================

    audio_upload.change(
        fn=audio_answer_information,
        inputs=[audio_upload],
        outputs=[output]
    )


# =========================================================
# START APPLICATION
# =========================================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    demo.queue()

    demo.launch(
        server_name="0.0.0.0",
        server_port=port
    )
