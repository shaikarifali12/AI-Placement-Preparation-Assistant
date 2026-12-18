
import os
import time
import uuid

import gradio as gr
from google import genai
from pypdf import PdfReader
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma


# ---------------- CONFIGURATION ----------------

API_KEY = os.environ.get("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash"

if not API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it in Render > Environment."
    )

client = genai.Client(api_key=API_KEY)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=API_KEY
)


# ---------------- GEMINI RESPONSE ----------------

def generate_ai_response(prompt, max_output_tokens=3000):
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
            config={
                "max_output_tokens": max_output_tokens,
                "temperature": 0.7
            }
        )
        return response.text or "The AI did not return an answer. Please try again."

    except Exception as error:
        message = str(error)
        if "503" in message or "UNAVAILABLE" in message:
            return "The AI service is busy. Please wait and try again."
        if "429" in message or "RESOURCE_EXHAUSTED" in message:
            return "The API usage limit may have been reached. Please try again later."
        return f"AI error: {message}"


# ---------------- FILE READING ----------------

def read_resume(file_path):
    if not file_path:
        return ""

    extension = os.path.splitext(file_path)[1].lower()

    try:
        if extension == ".pdf":
            reader = PdfReader(file_path)
            return "\n".join(page.extract_text() or "" for page in reader.pages)

        if extension == ".docx":
            document = Document(file_path)
            return "\n".join(paragraph.text for paragraph in document.paragraphs)

        if extension == ".txt":
            with open(file_path, "r", encoding="utf-8") as file:
                return file.read()

        return "Unsupported file format. Upload PDF, DOCX or TXT."

    except Exception as error:
        return f"Unable to read the resume: {error}"


# ---------------- PDF QUESTION ANSWERING ----------------

def rag_answer_from_pdf(question, pdf_file):
    if not pdf_file:
        return "Please upload a PDF first."

    if not question or not question.strip():
        return "Please enter your question."

    try:
        reader = PdfReader(pdf_file)
        pdf_text = "\n".join(page.extract_text() or "" for page in reader.pages)

        if not pdf_text.strip():
            return "No readable text was found in this PDF."

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )
        chunks = splitter.split_text(pdf_text)

        if not chunks:
            return "No readable text was found in this PDF."

        vector_db = Chroma.from_texts(
            texts=chunks,
            embedding=embeddings,
            collection_name="placement_" + uuid.uuid4().hex
        )

        documents = vector_db.similarity_search(question, k=min(3, len(chunks)))
        context = "\n\n".join(document.page_content for document in documents)

        prompt = f"""
You are an AI Placement Preparation Assistant.
Answer the student's question using only the information in the PDF.

PDF context:
{context}

Student question:
{question}

Instructions:
- Use simple English.
- Explain step by step.
- Give examples only when supported by the PDF.
- If the PDF does not contain the answer, clearly say so.
- Do not invent information.
"""
        return generate_ai_response(prompt)

    except Exception as error:
        return f"PDF processing error: {error}"


# ---------------- MAIN PLACEMENT ASSISTANT ----------------

def placement_assistant(
    mode, question, resume_file, pdf_file,
    difficulty, subject, num_questions
):
    question = question or ""

    if mode == "PDF Based Q&A":
        return rag_answer_from_pdf(question, pdf_file), ""

    if mode == "Resume Assistant":
        resume_text = read_resume(resume_file)
        if not resume_text:
            return "Please upload your resume.", ""
        if resume_text.startswith("Unsupported") or resume_text.startswith("Unable"):
            return resume_text, ""

        task = f"""
Analyze this student's resume:

{resume_text}

Give:
1. Resume score out of 10.
2. Strengths.
3. Missing sections.
4. Skills and project improvements.
5. Education section improvements.
6. Placement preparation suggestions.

Do not invent qualifications or experience.
"""

    elif mode == "Concept Explanation":
        if not question.strip():
            return "Please enter a topic.", ""
        task = f"Explain {question} clearly with simple examples and step-by-step explanations."

    elif mode == "Technical Interview":
        task = f"""
Generate exactly 5 fresh technical interview questions about {subject}.
Difficulty: {difficulty}
- Include practical and conceptual questions.
- Do not provide answers.
- Number the questions from 1 to 5.
- Use simple English.
"""

    elif mode == "Aptitude Practice":
        count = max(1, min(int(num_questions or 5), 20))
        task = f"""
Generate exactly {count} aptitude multiple-choice questions.
Difficulty: {difficulty}
Cover a mix of number system, percentages, profit and loss, simple interest,
compound interest, time and work, speed and distance, averages, ratio and
proportion, and problems on ages.
Give exactly four options (A, B, C, D) on separate lines.
Give the correct answer and explain the solution step by step.
Use simple English.
"""

    elif mode == "Reasoning Practice":
        count = max(1, min(int(num_questions or 5), 20))
        task = f"""
Generate exactly {count} logical reasoning multiple-choice questions.
Difficulty: {difficulty}
Cover a mix of number series, alphabet series, coding and decoding,
blood relations, direction sense, analogy, classification, ranking,
syllogisms, and logical puzzles.
Give exactly four options (A, B, C, D) on separate lines.
Give the correct answer and explain the reasoning step by step.
Use simple English.
"""

    elif mode == "Coding Practice":
        count = max(1, min(int(num_questions or 5), 20))
        task = f"""
Generate {count} coding practice problems in {subject}.
Difficulty: {difficulty}
For each problem, include the problem statement, input/output example,
step-by-step logic, and a correct code solution.
Use simple English.
"""

    elif mode == "Mock Interview":
        task = f"""
Act as a technical interviewer.
Ask ONE fresh {difficulty}-level interview question about {subject}.
Do not provide the answer. Wait for the candidate's response.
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
- Start directly with the answer.
- Number questions clearly.
- Keep every MCQ option on a separate line.
"""
    result = generate_ai_response(prompt)

    if mode == "Mock Interview":
        return "", result

    return result, ""


# ---------------- MOCK INTERVIEW EVALUATION ----------------

def evaluate_mock_answer(interview_question, text_answer, audio_answer):
    if not interview_question:
        return "Please generate an interview question first."

    if text_answer and text_answer.strip():
        prompt = f"""
You are a fair and encouraging technical interview evaluator.

Interview question:
{interview_question}

Student answer:
{text_answer}

Give:
1. Score out of 10.
2. What is correct?
3. What needs improvement?
4. A correct answer in simple English.
"""
        return generate_ai_response(prompt)

    if audio_answer:
        return "Your audio was recorded, but automatic speech-to-text evaluation is not included yet. Please type your answer."

    return "Please type your answer."


# ---------------- TECHNICAL ANSWER EVALUATION ----------------

def evaluate_technical_answers(questions, answers):
    if not questions:
        return "Please generate technical interview questions first."
    if not answers or not answers.strip():
        return "Please enter your answers."

    prompt = f"""
You are an AI technical interview evaluator.

Technical questions:
{questions}

Candidate answers:
{answers}

Evaluate the candidate.
Give:
1. Overall score out of 10.
2. Question-wise evaluation.
3. Correct points.
4. Mistakes and missing concepts.
5. Correct answers in simple English.
6. Suggestions for improvement.

Be fair and encouraging.
"""
    return generate_ai_response(prompt)


# ---------------- SHOW / HIDE INPUTS ----------------

def update_fields(selected_mode):
    is_resume = selected_mode == "Resume Assistant"
    is_concept = selected_mode == "Concept Explanation"
    is_mock = selected_mode == "Mock Interview"
    is_technical = selected_mode == "Technical Interview"
    is_rag = selected_mode == "PDF Based Q&A"

    is_subject = selected_mode in [
        "Technical Interview", "Concept Explanation",
        "Coding Practice", "Mock Interview"
    ]
    is_questions = selected_mode in [
        "Aptitude Practice", "Reasoning Practice", "Coding Practice"
    ]

    return (
        gr.update(visible=is_concept or is_rag),
        gr.update(visible=is_rag),
        gr.update(visible=is_resume),
        gr.update(visible=not is_resume and not is_concept and not is_mock and not is_rag),
        gr.update(visible=is_subject),
        gr.update(visible=is_questions),
        gr.update(visible=is_mock),
        gr.update(visible=is_mock),
        gr.update(visible=is_mock),
        gr.update(visible=is_mock),
        gr.update(visible=is_technical),
        gr.update(visible=is_technical),
        gr.update(visible=is_technical)
    )


# ---------------- COLOURFUL GRADIO UI ----------------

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
        radial-gradient(circle at 12% 0%, rgba(91, 60, 190, .22), transparent 32%),
        radial-gradient(circle at 90% 8%, rgba(37, 99, 235, .18), transparent 30%),
        #080d1d !important;
    color: var(--text) !important;
}

#app-header {
    border: 1px solid rgba(148, 163, 184, .20);
    border-radius: 24px;
    padding: 30px 32px;
    margin: 12px 0 22px 0;
    background: linear-gradient(120deg, rgba(91, 33, 182, .38), rgba(29, 78, 216, .28), rgba(15, 23, 42, .92));
    box-shadow: 0 18px 55px rgba(0, 0, 0, .24);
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
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 800;
    line-height: 1.15;
    margin: 10px 0;
}

.hero-subtitle {
    color: #dbeafe;
    font-size: 16px;
    margin: 0;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 18px 0 24px 0;
}

.feature-card {
    border: 1px solid rgba(148, 163, 184, .20);
    border-radius: 16px;
    padding: 15px;
    min-height: 105px;
    background: linear-gradient(145deg, rgba(30, 41, 75, .92), rgba(17, 26, 49, .92));
}

.feature-icon {
    font-size: 23px;
    margin-bottom: 7px;
}

.feature-name {
    color: #f8fafc;
    font-weight: 700;
    font-size: 14px;
}

.feature-desc {
    color: #aebcda;
    font-size: 12px;
    margin-top: 5px;
    line-height: 1.4;
}

.panel {
    border: 1px solid rgba(148, 163, 184, .18) !important;
    border-radius: 18px !important;
    background: rgba(17, 26, 49, .88) !important;
}

button.primary {
    background: linear-gradient(100deg, #7c3aed, #2563eb) !important;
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
    .feature-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    #app-header {
        padding: 22px;
    }
}

@media (max-width: 480px) {
    .feature-grid {
        grid-template-columns: 1fr 1fr;
        gap: 8px;
    }

    .feature-card {
        padding: 11px;
        min-height: 100px;
    }
}
"""


# ---------------- GRADIO USER INTERFACE ----------------

with gr.Blocks(
    title="AI Placement Preparation Assistant",
    theme=gr.themes.Soft(
        primary_hue="violet",
        secondary_hue="blue",
        neutral_hue="slate"
    ),
    css=CUSTOM_CSS
) as demo:

    gr.HTML("""
    <div id="app-header">
        <div class="hero-kicker">Your career preparation workspace</div>
        <div class="hero-title">AI Placement Preparation Assistant</div>
        <p class="hero-subtitle">
            Learn concepts, practise questions, improve your resume and get ready
            for technical interviews — all in one place.
        </p>
    </div>
    """)

    gr.HTML("""
    <div class="feature-grid">
        <div class="feature-card">
            <div class="feature-icon">📘</div>
            <div class="feature-name">Concept Explanation</div>
            <div class="feature-desc">Understand topics with simple explanations.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">💻</div>
            <div class="feature-name">Technical Interview</div>
            <div class="feature-desc">Prepare for subject-based interview questions.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">🧮</div>
            <div class="feature-name">Aptitude Practice</div>
            <div class="feature-desc">Practise placement maths with solutions.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">🧠</div>
            <div class="feature-name">Reasoning Practice</div>
            <div class="feature-desc">Build logical thinking and accuracy.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">⌨️</div>
            <div class="feature-name">Coding Practice</div>
            <div class="feature-desc">Solve coding problems with explanations.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">📄</div>
            <div class="feature-name">Resume Assistant</div>
            <div class="feature-desc">Review your resume and find improvements.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">🎤</div>
            <div class="feature-name">Mock Interview</div>
            <div class="feature-desc">Answer interview questions and get feedback.</div>
        </div>

        <div class="feature-card">
            <div class="feature-icon">📚</div>
            <div class="feature-name">PDF Based Q&A</div>
            <div class="feature-desc">Ask questions from your study PDF.</div>
        </div>
    </div>
    """)

    gr.Markdown("## 🚀 Start practising")

    with gr.Group(elem_classes=["panel"]):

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
            label="Preparation mode",
            value="Concept Explanation",
            info="Select one of the eight placement preparation tools."
        )

        question = gr.Textbox(
            label="Topic or question",
            placeholder="Example: Explain OOP concepts with simple examples...",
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

        num_questions = gr.Number(
            label="Number of questions (1–20)",
            value=5,
            precision=0,
            minimum=1,
            maximum=20,
            visible=False
        )

        generate_btn = gr.Button(
            "✨ Generate with Gemini AI",
            variant="primary"
        )

    with gr.Group(elem_classes=["panel"]):

        gr.Markdown("## 🤖 AI response")

        output = gr.Textbox(
            label="Your personalised result",
            lines=20,
            placeholder="Your AI-generated result will appear here..."
        )

    with gr.Group(elem_classes=["panel"]):

        gr.Markdown("## 📝 Technical interview evaluation")

        technical_answers = gr.Textbox(
            label="Your answers",
            placeholder="Write your answers to the generated technical questions here...",
            lines=7,
            visible=False
        )

        evaluate_technical_btn = gr.Button(
            "Evaluate my answers",
            visible=False
        )

        technical_feedback = gr.Markdown(visible=False)

    with gr.Group(elem_classes=["panel"]):

        gr.Markdown("## 🎙️ Mock interview")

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

        evaluate_btn = gr.Button(
            "Submit interview answer",
            visible=False
        )

        interview_feedback = gr.Textbox(
            label="Interview feedback",
            lines=12,
            visible=False
        )

    gr.Markdown(
        "<div style='text-align:center;color:#94a3b8;padding:18px 0 8px;'>"
        "Built with Python • Gradio • Gemini AI</div>"
    )

    mode.change(
        fn=update_fields,
        inputs=mode,
        outputs=[
            question, pdf_upload, resume_file, difficulty, subject,
            num_questions, interview_question, interview_answer,
            audio_answer, evaluate_btn, technical_answers,
            evaluate_technical_btn, technical_feedback
        ]
    )

    generate_btn.click(
        fn=placement_assistant,
        inputs=[
            mode, question, resume_file, pdf_upload,
            difficulty, subject, num_questions
        ],
        outputs=[output, interview_question],
        show_progress="minimal"
    )

    evaluate_btn.click(
        fn=evaluate_mock_answer,
        inputs=[interview_question, interview_answer, audio_answer],
        outputs=interview_feedback,
        show_progress="minimal"
    )

    evaluate_technical_btn.click(
        fn=evaluate_technical_answers,
        inputs=[output, technical_answers],
        outputs=technical_feedback,
        show_progress="minimal"
    )


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 10000))
    )
