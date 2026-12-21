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
