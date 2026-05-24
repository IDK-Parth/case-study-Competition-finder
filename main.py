"""
Competition Tracker Backend
Flask + LangChain + PaddleOCR
"""

from flask import Flask, request, jsonify
from flask_cors import CORS

import json
import os
import re
import io

from typing import List

from PIL import Image
import numpy as np

from paddleocr import PaddleOCR

from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools.ddg_search import DuckDuckGoSearchRun

from dotenv import load_dotenv


# ─── Flask App ───────────────────────────────────────────────────────────────

app = Flask(__name__)
CORS(app)

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    raise ValueError("GOOGLE_API_KEY missing")


# ─── Global LLM (load once) ──────────────────────────────────────────────────

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
)


# ─── PaddleOCR (load once) ───────────────────────────────────────────────────

ocr_engine = PaddleOCR(
    use_angle_cls=True,
    lang="en",
    use_gpu=False,
    show_log=False,
)


# ─── DuckDuckGo Search (load once) ───────────────────────────────────────────

duckduckgo_search = DuckDuckGoSearchRun()


# ─── OCR Helper ──────────────────────────────────────────────────────────────

def extract_text_from_image(image_bytes: bytes) -> str:
    """
    Run PaddleOCR on image bytes
    and return detected text.
    """

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    img_array = np.array(image)

    result = ocr_engine.ocr(img_array, cls=True)

    lines = []

    if result and result[0]:
        for line in result[0]:
            text = line[1][0]
            lines.append(text)

    return "\n".join(lines)


# ─── Competition Extraction ──────────────────────────────────────────────────

def parse_competitions_from_text(raw_text: str) -> List[dict]:
    """
    Extract competitions from OCR text.
    """

    prompt = f"""
The following text was extracted via OCR from a screenshot
of a competition calendar.

----------------
{raw_text}
----------------

Extract every case study / business competition mentioned.

Return ONLY a JSON array.

Example:
[
  {{
    "name": "...",
    "month": "...",
    "year": "..."
  }}
]

Rules:
- No markdown
- No explanation
- Use null if year not visible
"""

    response = llm.invoke(prompt)

    raw = response.content.strip()

    raw = re.sub(
        r"^```json|^```|```$",
        "",
        raw,
        flags=re.MULTILINE,
    ).strip()

    try:
        return json.loads(raw)

    except json.JSONDecodeError:
        return []


# ─── LangChain Tools ─────────────────────────────────────────────────────────

@tool
def search_competition_details(competition_name: str) -> str:
    """
    Search competition details.
    """

    query = (
        f"{competition_name} case study competition "
        f"registration deadline 2025 2026 prize website"
    )

    return duckduckgo_search.run(query)


@tool
def search_competition_website(competition_name: str) -> str:
    """
    Find official competition website.
    """

    query = f"{competition_name} official website registration portal"

    return duckduckgo_search.run(query)


@tool
def search_prize_pool(competition_name: str) -> str:
    """
    Find competition prize pool.
    """

    query = f"{competition_name} prize pool cash prize winner amount"

    return duckduckgo_search.run(query)


# ─── System Prompt ───────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are an expert competition research assistant.

Given a competition name and month,
search the web and return:

1. Registration start date
2. Registration deadline
3. Competition dates
4. Prize pool
5. Platform / registration URL
6. Location
7. Organizer name

Cross-check information across sources.

Prefer official websites.

Return ONLY valid JSON.

Format:

{
  "name": "...",
  "month": "...",
  "registration_start": "...",
  "registration_deadline": "...",
  "competition_dates": "...",
  "prize_pool": "...",
  "platform": "...",
  "website": "...",
  "location": "...",
  "organizer": "...",
  "notes": "..."
}

Rules:
- Never guess
- Unknown fields = "Not found"
- No markdown
- No explanation
"""


# ─── Build Agent ─────────────────────────────────────────────────────────────

def build_agent() -> AgentExecutor:

    tools = [
        search_competition_details,
        search_competition_website,
        search_prize_pool,
    ]

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])

    agent = create_tool_calling_agent(
        llm,
        tools,
        prompt,
    )

    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=6,
    )


# ─── Global Agent (load once) ────────────────────────────────────────────────

agent_executor = build_agent()


# ─── Flask Routes ────────────────────────────────────────────────────────────

@app.route("/api/extract", methods=["POST"])
def extract_from_screenshot():

    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]

    image_bytes = file.read()

    raw_text = extract_text_from_image(image_bytes)

    competitions = parse_competitions_from_text(raw_text)

    return jsonify({
        "competitions": competitions,
        "ocr_text": raw_text,
    })


@app.route("/api/research", methods=["POST"])
def research_competition():

    payload = request.get_json()

    name = payload.get("name")

    month = payload.get("month", "")

    if not name:
        return jsonify({"error": "name is required"}), 400

    result = agent_executor.invoke({
        "input": (
            f"Research competition: {name}. "
            f"Month: {month or 'unknown'}"
        )
    })

    raw = result["output"].strip()

    raw = re.sub(
        r"^```json|^```|```$",
        "",
        raw,
        flags=re.MULTILINE,
    ).strip()

    try:
        data = json.loads(raw)

    except json.JSONDecodeError:
        data = {
            "name": name,
            "month": month,
            "raw": raw,
            "parse_error": True,
        }

    return jsonify(data)


@app.route("/api/health")
def health():

    return jsonify({
        "status": "ok",
        "ocr_engine": "PaddleOCR",
    })


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    app.run(
        debug=True,
        port=5000,
    )