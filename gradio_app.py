"""
Competition Tracker — Gradio UI
Replaces Streamlit. Run with: python gradio_app.py
"""

import gradio as gr
import requests, json, urllib.parse

API = "http://localhost:5000"


def build_calendar_link(comp: dict) -> str:
    name = urllib.parse.quote(comp.get("name", "Competition"))
    details = urllib.parse.quote(
        "\n".join(filter(None, [
            f"Prize Pool: {comp.get('prize_pool', 'N/A')}",
            f"Website: {comp.get('website', 'N/A')}",
            f"Platform: {comp.get('platform', 'N/A')}",
            f"Location: {comp.get('location', 'N/A')}",
            f"Organizer: {comp.get('organizer', 'N/A')}",
        ]))
    )
    location = urllib.parse.quote(comp.get("location", ""))
    return (
        f"https://calendar.google.com/calendar/render"
        f"?action=TEMPLATE&text={name}&details={details}&location={location}"
    )


def format_result_md(comp: dict) -> str:
    """Format one competition result as Markdown for Gradio display."""
    lines = [f"## {comp.get('name', 'Unknown')}"]
    fields = [
        ("Registration opens",   comp.get("registration_start")),
        ("Registration deadline", comp.get("registration_deadline")),
        ("Competition dates",    comp.get("competition_dates")),
        ("Prize pool",           comp.get("prize_pool")),
        ("Platform",             comp.get("platform")),
        ("Website",              comp.get("website")),
        ("Location",             comp.get("location")),
        ("Organizer",            comp.get("organizer")),
        ("Notes",                comp.get("notes")),
    ]
    for label, val in fields:
        if val and val != "Not found":
            if label in ("Website", "Platform") and val.startswith("http"):
                lines.append(f"**{label}:** [{val}]({val})")
            else:
                lines.append(f"**{label}:** {val}")

    cal_url = build_calendar_link(comp)
    lines.append(f"\n[📆 Add to Google Calendar]({cal_url})")
    return "\n\n".join(lines)


def process_images(image_files, progress=gr.Progress()):
    """Main pipeline: images → OCR → LangChain research → Markdown results."""
    if not image_files:
        return "Please upload at least one screenshot.", ""

    # Step 1: Extract competition names via PaddleOCR
    all_competitions = []
    progress(0, desc="Running OCR on screenshots...")
    for i, img_path in enumerate(image_files):
        progress(i / len(image_files) * 0.3, desc=f"OCR: image {i+1}/{len(image_files)}")
        with open(img_path, "rb") as f:
            res = requests.post(f"{API}/api/extract", files={"file": f})
        if res.ok:
            all_competitions.extend(res.json().get("competitions", []))
        else:
            return f"OCR failed: {res.text}", ""

    if not all_competitions:
        return "No competitions found in the screenshots. Try a clearer image.", ""

    extracted_info = "**Found competitions:**\n" + "\n".join(
        f"- {c['name']} ({c.get('month', '?')})" for c in all_competitions
    )

    # Step 2: Research each competition with LangChain
    results_md = []
    for i, comp in enumerate(all_competitions):
        progress(
            0.3 + (i / len(all_competitions)) * 0.7,
            desc=f"Researching: {comp['name']}..."
        )
        res = requests.post(
            f"{API}/api/research",
            json={"name": comp["name"], "month": comp.get("month", "")},
            timeout=120,
        )
        if res.ok:
            results_md.append(format_result_md(res.json()))
        else:
            results_md.append(f"## {comp['name']}\n\nResearch failed.")

    progress(1.0, desc="Done!")
    return extracted_info, "\n\n---\n\n".join(results_md)


# ─── Gradio UI Layout ────────────────────────────────────────────────────────

with gr.Blocks(title="Competition Tracker", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🏆 Competition Tracker")
    gr.Markdown(
        "Upload screenshots of competition calendars → "
        "**PaddleOCR** extracts text → "
        "**LangChain** researches dates, prizes & websites → "
        "One-click Google Calendar add."
    )

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.File(
                label="Upload competition screenshots",
                file_types=["image"],
                file_count="multiple",
            )
            run_btn = gr.Button("🔍 Extract & Research", variant="primary")

        with gr.Column(scale=2):
            extracted_out = gr.Markdown(label="Extracted competitions")
            results_out = gr.Markdown(label="Research results")

    run_btn.click(
        fn=process_images,
        inputs=[image_input],
        outputs=[extracted_out, results_out],
    )

    gr.Markdown(
        "---\n*Powered by PaddleOCR + LangChain + Google Gemini + Serper API*"
    )

if __name__ == "__main__":
    demo.launch(server_port=7860, share=False)
