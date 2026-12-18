import os
import uuid
from datetime import datetime, timezone

import gradio as gr
import requests

from google import genai
from pypdf import PdfReader
from docx import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma


# ---------------- CONFIGURATION ----------------

API_KEY = os.environ.get("GEMINI_API_KEY") or os.environ.get("API_KEY2")
FIREBASE_PROJECT_ID = os.environ.get("FIREBASE_PROJECT_ID")
FIREBASE_PROJECT_KEY = os.environ.get("FIREBASE_PROJECT_KEY")

MODEL_NAME = "gemini-2.5-flash"

# Gemini is required for AI features. Firebase settings are checked when
# a student tries to sign up or log in, so a missing Firebase variable
# does not crash the entire Render service during startup.
if not API_KEY:
    raise RuntimeError(
        "Gemini API key is missing. Add GEMINI_API_KEY or API_KEY2 "
        "in Render > Environment."
    )

client = genai.Client(api_key=API_KEY)

embeddings = GoogleGenerativeAIEmbeddings(
