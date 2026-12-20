# CrewAI Projects API

A FastAPI server that exposes **10 CrewAI projects** (5 Crews and 5 Flows) as simple HTTP endpoints. Every project is a `POST` route that takes text and returns text.

```
POST /agent1 ... /agent10

Request : { "input": "......" }
Response: { "output": "....." }
```

Powered by [CrewAI](https://github.com/crewAIInc/crewAI), [FastAPI](https://fastapi.tiangolo.com/) and Google Gemini.

---

## Projects

| Route | Project | Type | What it does |
|---|---|---|---|
| `/agent1` | Blog Post Crew | Crew (sequential) | Researcher, Writer, Editor produce a ~600-word Markdown blog post |
| `/agent2` | Competitor Analysis Crew | Crew (hierarchical) | A manager delegates to website, pricing, news and strategy agents and returns a full competitor report with SWOT |
| `/agent3` | Meeting Notes Crew | Crew (async tasks) | Summary, action items and decisions are extracted in parallel, then formatted into meeting notes |
| `/agent4` | Data Report Crew | Crew (structured output) | Analyzes a weekly sales CSV with pandas and writes a reviewed Markdown report |
| `/agent5` | Customer Support Flow | Flow (router) | Categorizes a ticket (billing / account access / other), routes it, drafts the reply |
| `/agent6` | Resume Screening Flow | Flow (router) | Scores a resume out of 10, then writes a candidate summary (score >= 7) or a rejection email |
| `/agent7` | Bug Triage Flow | Flow (router) | Classifies an issue as bug / feature / question and runs the matching crew |
| `/agent8` | Content Repurposing Flow | Flow (parallel) | Turns an article into a LinkedIn post, a 6-tweet thread and a newsletter |
| `/agent9` | Lead Qualification Flow | Flow (router) | Enriches a lead, scores it hot / warm / cold, then drafts an email, nurture tips, or archives it |
| `/agent10` | Approval Report Flow | Flow (human-in-the-loop) | Research, write, **pause for human review**, then publish or revise (repeats until approved) |

---

## Quick start

### 1. Install

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

> `requirements.txt` installs `crewai[google-genai]`. The `google-genai` extra is required for the Gemini models.

### 2. Set your Gemini API key

```bash
export GEMINI_API_KEY="your-key"        # Windows (PowerShell): $env:GEMINI_API_KEY="your-key"
```

Or put it in a `.env` file next to `app.py` (loaded automatically):

```
GEMINI_API_KEY=your-key
```

### 3. Run

```bash
uvicorn app:app --host 0.0.0.0 --port 8000
# or
python app.py
```

- Interactive docs (Swagger): http://localhost:8000/docs
- Health check: `GET http://localhost:8000/`

---

## Configuration

| Environment variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | none (required) | Google Gemini API key |
| `OUTPUT_DIR` | `outputs` | Where generated files and the flow database are written |
| `PORT` | `8000` | Port used when running `python app.py` |

Models: `gemini/gemini-3.1-flash-lite-preview` (default) and `gemini/gemini-3.1-flash-lite` (Content Repurposing Flow). Change them in `app.py`.

---

## Input formats

Because every route accepts text only, each project reads its inputs from that text.

| Route | What to send in `input` |
|---|---|
| `/agent1` | The blog topic: `"Benefits of intermittent fasting"` |
| `/agent2` | Industry plus 1-3 competitor URLs: `"project management software: asana.com, trello.com, monday.com"` |
| `/agent3` | The full meeting transcript text |
| `/agent4` | The sales CSV as text. Required columns: `date, product, quantity, unit_price`. Optional: `region` |
| `/agent5` | The customer's ticket text |
| `/agent6` | The resume text. To use your own job description: `"JOB DESCRIPTION: ... RESUME: ..."` (otherwise a default Software Engineering Intern description is used) |
| `/agent7` | The first line is the issue title, the rest is the description |
| `/agent8` | An article URL (starting with `http`) or the article text itself |
| `/agent9` | Company name and website: `"Acme Corp, https://acme.com"` |
| `/agent10` | See [Approval Report Flow](#approval-report-flow-agent10) |

### Example

```bash
curl -X POST http://localhost:8000/agent5 \
  -H "Content-Type: application/json" \
  -d '{"input": "I was charged twice for my subscription this month."}'
```

```json
{ "output": "Dear customer, thank you for reaching out ..." }
```

### Python

```python
import requests

r = requests.post(
    "http://localhost:8000/agent1",
    json={"input": "How solar panels work"},
    timeout=600,
)
print(r.json()["output"])
```

---

## Approval Report Flow (`/agent10`)

This route uses CrewAI's `@human_feedback` decorator with a custom **FastAPI provider** that pauses the Flow and waits for a human.

```mermaid
flowchart TD
    A["POST /agent10<br/>Start ApprovalReportFlow"] --> B["Research Crew<br/>Researcher, Fact Checker, Analyst"]
    B --> C["Writing Crew<br/>Generate report"]
    C --> D{{"@human_feedback<br/>FastAPI provider pauses the Flow"}}
    D -- approved --> E["Publish Report<br/>final.md"]
    D -- revise --> F["Revision Crew"]
    F --> G["Human Review Again"]
    G -. repeats until approved .-> D
```

When the Flow pauses, its state is saved to SQLite (`outputs/flow_states.db`) and the draft is returned with a **flow id**. Your next request to the same route resumes it.

**1. Start**

```bash
curl -X POST http://localhost:8000/agent10 \
  -H "Content-Type: application/json" \
  -d '{"input": "AI in farming | agricultural entrepreneurs"}'
```

The topic and audience can also be written as `"topic: AI in farming\naudience: agricultural entrepreneurs"`. If no audience is given, "general readers" is used.

The response contains the draft report followed by:

```
HUMAN REVIEW REQUIRED - the flow is paused (flow id: 2748297e-9b8f-403d-b791-3de37d49f6ab)
To approve and publish, send input: 2748297e-...: APPROVE
To request changes, send input: 2748297e-...: <your revision instructions>
```

**2. Request changes** (the Revision Crew runs and the Flow pauses again with the same id)

```bash
curl -X POST http://localhost:8000/agent10 \
  -H "Content-Type: application/json" \
  -d '{"input": "2748297e-9b8f-403d-b791-3de37d49f6ab: add more real-world examples"}'
```

**3. Approve** (publishes `final.md` and returns the final report)

```bash
curl -X POST http://localhost:8000/agent10 \
  -H "Content-Type: application/json" \
  -d '{"input": "2748297e-9b8f-403d-b791-3de37d49f6ab: APPROVE"}'
```

Your feedback text is interpreted by the LLM and mapped to `approved` or `revise`. If it can't decide, it defaults to `revise`.

---

## Responses and errors

| Status | Meaning |
|---|---|
| `200` | Success: `{"output": "..."}` |
| `400` | The text in `input` could not be used (missing URL, bad CSV columns, unknown flow id, ...). The `detail` field explains what to fix |
| `422` | The request body is not `{"input": "<non-empty text>"}` |
| `500` | The crew or flow failed (for example an LLM or network error). The `detail` field has the error |

---

## Generated files

Each request writes to its own folder under `OUTPUT_DIR`, so parallel requests never overwrite each other.

```
outputs/
├── blog-<id>/blog_post.md
├── competitor-<id>/report.md
├── meeting-<id>/transcript.txt, notes.md
├── report-<id>/sales.csv, report.md
├── content-<id>/linkedin_post.md, twitter_thread.md, newsletter.md
├── lead-<id>/outreach_email.txt        (hot leads only)
├── report10-<id>/final.md              (after approval)
├── results.csv                         (resume screening log, appended)
├── leads.csv                           (lead qualification log, appended)
└── flow_states.db                      (paused /agent10 flows)
```

---

## Project structure

```
.
├── app.py              # FastAPI app: all 10 crews/flows and the /agent1../agent10 routes
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Notes

- **Long-running requests.** Some projects (especially `/agent2` and `/agent10`) run several agents and can take a few minutes. Use a generous client timeout.
- **Concurrency.** Routes are plain `def` endpoints, so FastAPI runs them in worker threads and one slow crew doesn't block the server.
- **Web tools.** `/agent1`, `/agent2` and `/agent10` use DuckDuckGo search. `/agent2`, `/agent7` and `/agent8` scrape web pages, so the server needs outbound internet access.
- **Running in Google Colab.** Install the requirements, set `GEMINI_API_KEY`, start uvicorn in a background thread and expose the port with a tunnel such as ngrok or cloudflared.
- **Telemetry.** CrewAI telemetry and tracing prompts are disabled in `app.py` so the server never waits for console input.
- **Security.** CORS is open (`*`) and there is no authentication. Add an API key check and restrict origins before exposing this publicly.

---

## License

Add your license here (for example MIT).
