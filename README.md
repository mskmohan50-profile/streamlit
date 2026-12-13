# Talent Market Scout

An AI-powered talent market intelligence platform built using Python, LangGraph, and Streamlit. It analyzes job postings and generates evidence-backed hiring reports covering market demand, salary trends, required skills, and hiring patterns.

## Key Features
- Human-in-the-loop LangGraph AI agent.
- Live Adzuna job market data integration.
- AI-powered hiring demand and salary analysis.
- Skill extraction and market trend insights.
- Human clarification and search-plan approval.
- Confidence scores and source references.
- Interactive Streamlit dashboard.
- Offline deterministic demo mode without API keys.
- Exportable JSON and Markdown reports.
- Run history, audit logs, caching, and error handling.

## Tech Stack
Python, LangGraph, Streamlit, Adzuna API, LLMs, Pandas, HTTPX, Pytest, Ruff, MyPy.

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mskmohan50-profile/streamlit.git
cd streamlit
```

### 2. Create Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Windows CMD:

```cmd
.venv\Scripts\activate.bat
```

### 4. Install Dependencies

```bash
pip install -e ".[ui,dev]"
```

### 5. Run Offline Demo

```bash
talent-scout run --fixture --heuristic "Hiring a Data Analyst in Bengaluru, India"
```

### 6. Run Ambiguous Request Demo

```bash
talent-scout run --fixture --heuristic --answers-file samples/02-ambiguous-engineer-texas/answers.json "I need an Engineer in Texas."
```

### 7. Launch Streamlit Application

```bash
streamlit run streamlit_app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

## Live API Configuration

Create a `.env` file using `.env.example` as a template.

Configure:

```env
ADZUNA_APP_ID=your_app_id
ADZUNA_APP_KEY=your_app_key
OPENAI_API_KEY=your_api_key
```

Run live analysis:

```bash
talent-scout run "Senior Data Analyst in London" --out runs/london-analyst
```

Check configured providers:

```bash
talent-scout providers
```

## Quality Checks

```bash
pytest
ruff check src app tests streamlit_app.py
ruff format --check src app tests streamlit_app.py
mypy src/talent_scout
```

## Project Documentation

- `docs/WRITEUP.md` – Project overview.
- `docs/ARCHITECTURE.md` – System architecture.
- `samples/README.md` – Sample executions and reports.

## License

MIT License.

**Note:** Offline fixture data is synthetic. Live market insights depend on Adzuna coverage and available salary information.
