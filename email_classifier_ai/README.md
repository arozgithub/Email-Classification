# Email Classifier AI

A production-ready Python application that classifies Outlook `.msg` email files into maintenance workflow categories using OpenAI (or Azure OpenAI), and displays the results in an interactive Streamlit dashboard.

---

## Project Structure

```
email_classifier_ai/
├── main.py            # CLI pipeline (scan → classify → save → export)
├── email_loader.py    # Recursively load .msg files via extract-msg
├── classifier.py      # AI classification (OpenAI / Azure OpenAI)
├── database.py        # SQLite persistence + CSV export
├── dashboard.py       # Streamlit interactive dashboard
├── prompts.py         # Prompt engineering & category definitions
├── requirements.txt   # Python dependencies
└── .env.example       # Environment variable template
```

---

## Categories

| Category | Description |
|---|---|
| **Reactive Works** | Unplanned maintenance from failures or urgent requests |
| **Planned Maintenance (PPM)** | Scheduled or preventive maintenance activities |
| **Quoted Works** | Requests for quotes, estimates, or pricing |
| **Remedial Works** | Follow-up work after a previous job was completed |
| **Cross-Workflows** | Emails spanning two or more categories |
| **Irrelevant** | Does not relate to any maintenance workflow |

---

## Installation

### 1. Create & activate a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API credentials

Copy `.env.example` to `.env` and fill in your OpenAI (or Azure OpenAI) credentials:

```bash
copy .env.example .env   # Windows
cp .env.example .env     # macOS / Linux
```

Then either:
- Set `OPENAI_API_KEY` for standard OpenAI, **or**
- Set `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`, and `OPENAI_API_KEY` for Azure OpenAI.

You can load the `.env` file automatically with [python-dotenv](https://pypi.org/project/python-dotenv/):

```bash
pip install python-dotenv
```

And add to the top of `main.py` / `dashboard.py`:

```python
from dotenv import load_dotenv; load_dotenv()
```

Or set environment variables directly in your shell:

```powershell
# PowerShell
$env:OPENAI_API_KEY = "sk-..."
```

---

## Usage

### Step 1 – Run the classification pipeline

```bash
python main.py --email_folder "C:\path\to\emails"
```

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--email_folder` | *(required)* | Root folder containing `.msg` files |
| `--db_path` | `email_results.db` | SQLite database output path |
| `--csv_path` | `results.csv` | CSV export path |
| `--model` | `gpt-4o-mini` | OpenAI model name |
| `--workers` | `4` | Parallel API threads |
| `--log_level` | `INFO` | DEBUG / INFO / WARNING / ERROR |
| `--skip_existing` | `False` | Skip already-classified emails |

**Example with all options:**

```bash
python main.py \
  --email_folder "C:\emails" \
  --db_path "my_results.db" \
  --csv_path "my_results.csv" \
  --model "gpt-4o" \
  --workers 8 \
  --skip_existing
```

### Step 2 – Launch the dashboard

```bash
streamlit run dashboard.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Dashboard Features

- **Summary metrics** – total emails + count per category
- **Pie chart** – category distribution
- **Bar chart** – emails per category  
- **Timeline chart** – weekly email volume by category
- **Filterable, searchable email table** – filter by category, confidence, date range, keyword search
- **Email detail view** – subject, sender, body, classification, reasoning
- **Reclassification** – manual override or AI re-call per email
- **Upload new email folder** – upload a ZIP of `.msg` files and classify on the fly
- **CSV export** – download all or filtered results

---

## Architecture

```
main.py
  └── email_loader.py   → scan .msg files, extract fields
  └── classifier.py     → call OpenAI, parse + validate JSON response
  └── database.py       → upsert to SQLite, export CSV

dashboard.py
  └── database.py       → read SQLite into DataFrame
  └── classifier.py     → reclassify individual emails
  └── email_loader.py   → process uploaded ZIP files
  └── prompts.py        → category definitions displayed in UI
```

---

## Environment Variables Reference

| Variable | Required | Description |
|---|---|---|
| `OPENAI_API_KEY` | Yes | OpenAI or Azure OpenAI API key |
| `OPENAI_MODEL` | No | Model name (default: `gpt-4o-mini`) |
| `OPENAI_BASE_URL` | No | Custom OpenAI-compatible endpoint |
| `AZURE_OPENAI_ENDPOINT` | Azure only | Azure resource endpoint URL |
| `AZURE_OPENAI_DEPLOYMENT` | Azure only | Azure deployment name |
| `AZURE_OPENAI_API_VERSION` | Azure only | API version (default: `2024-02-01`) |
| `DB_PATH` | No | Override default database path |
| `CSV_PATH` | No | Override default CSV export path |

---

## Logs

A `classifier.log` file is written alongside the script. Adjust verbosity with `--log_level DEBUG`.
