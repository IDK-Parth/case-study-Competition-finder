# 🏆 Competition Tracker

Upload screenshots of competition calendars → **PaddleOCR** reads the text locally → **LangChain agent** searches for registration dates, prize pools, platforms, locations, and websites → One-click **Google Calendar** add.

---

## Architecture

```
Screenshot(s)
     ↓
PaddleOCR         ← open-source, ~200MB RAM, runs fully local (no API key)
     ↓
LLM parses OCR text → structured competition list
     ↓
LangChain Agent   ← orchestrates multi-step web research
  ├── search_competition_details()
  ├── search_competition_website()
  └── search_prize_pool()
     ↓
Structured JSON (name, dates, prize, platform, location, website)
     ↓
Flask API  →  Gradio UI
     ↓
📆 Add to Google Calendar (one-click deep link)
```

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| OCR | **PaddleOCR** | Open-source, CPU-only, ~200MB RAM, no API key |
| Agent Framework | **LangChain** | Multi-tool orchestration |
| LLM (agent reasoning) | Google Gemini 2.0 Flash | Fast + cheap for text tasks |
| Web Search | Serper API | 2500 free searches/month |
| Backend | **Flask** | Lightweight Python web server |
| Frontend | **Gradio** | File upload + results UI, zero HTML needed |

---

## Setup

### 1. Get API Keys

| Key | Where | Free tier |
|---|---|---|
| `GOOGLE_API_KEY` | https://aistudio.google.com/app/apikey | Yes |
| `SERPER_API_KEY` | https://serper.dev | 2500/month |

> PaddleOCR needs **no API key** — it downloads model weights (~200MB) on first run.

### 2. Install & Run Backend (Flask)

```bash
cd backend

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt

# On first run PaddleOCR downloads ~200MB of model weights automatically

cp .env.example .env
# Add GOOGLE_API_KEY and SERPER_API_KEY to .env

python main.py
# Flask runs on http://localhost:5000
```

### 3. Run Gradio UI

```bash
# In a second terminal (same venv)
pip install gradio

python gradio_app.py
# Opens at http://localhost:7860
```

That's it — open http://localhost:7860, upload your screenshots, click Research.

---

## How PaddleOCR works here

PaddleOCR is a two-stage pipeline:

1. **Detection** — finds bounding boxes around text regions in the image
2. **Recognition** — reads the text inside each box

The extracted raw text is then sent to Gemini (text-only, much cheaper than vision) to parse competition names and months from it. This split means OCR runs entirely locally and the LLM only sees plain text.

**RAM usage:** ~200MB at rest, ~400MB peak during inference (CPU). No GPU required.

**First run:** PaddleOCR auto-downloads ~200MB of model weights to `~/.paddleocr/`. Subsequent runs use the cache.

---

## API Reference

### `POST /api/extract`
Upload a screenshot. Returns OCR text + parsed competition list.

**Request:** `multipart/form-data`, field `file`

**Response:**
```json
{
  "ocr_text": "L'Oreal Brandstorm  April\nHult Prize  November...",
  "competitions": [
    {"name": "L'Oréal Brandstorm", "month": "April", "year": null}
  ]
}
```

### `POST /api/research`
Research one competition via LangChain agent.

**Request:** `{"name": "L'Oréal Brandstorm", "month": "April"}`

**Response:**
```json
{
  "name": "L'Oréal Brandstorm",
  "registration_start": "January 15, 2025",
  "registration_deadline": "February 28, 2025",
  "competition_dates": "April 10-12, 2025",
  "prize_pool": "€15,000 total",
  "platform": "https://brandstorm.loreal.com",
  "website": "https://brandstorm.loreal.com",
  "location": "Paris, France",
  "organizer": "L'Oréal",
  "notes": "Open to students worldwide"
}
```

### `GET /api/health`
Returns `{"status": "ok", "ocr_engine": "PaddleOCR"}`
