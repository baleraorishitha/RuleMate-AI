# RuleMate AI

**Your Academic Rules. Decoded.**

RuleMate AI answers students' questions about the KL University Y25 B.Tech. AI & Data Science
regulations. Every answer comes from `data/KLH_Document.pdf` and shows the section, the page and the
exact passage. If the document does not cover a question, RuleMate says so.

## Start it (Windows)

1. **Get an AI key.** One is enough: Groq at <https://console.groq.com/keys>, or Google Gemini at
   <https://aistudio.google.com/apikey>. With both, Gemini is tried first and Groq is the backup.
2. **Add the key.** Open the file named `.env` in this folder (if it is missing, copy `.env.example`
   and name the copy `.env`). Paste the key after `GROQ_API_KEY=` or `GEMINI_API_KEY=` and save. Never share this file.
3. **Double-click `run.bat`.** The site opens at <http://localhost:8501>.

The first start on a new computer installs everything and downloads two small search models, so it
needs internet and a few minutes. Python 3.11 or newer must be installed.

### Or use a terminal

```powershell
python -m venv "$HOME\.venvs\rulemate-ai"
& "$HOME\.venvs\rulemate-ai\Scripts\Activate.ps1"
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python ingest.py
streamlit run app.py
```

If PowerShell blocks `Activate.ps1`, use `run.bat`, which does not need it. The environment lives
outside this folder so OneDrive does not try to sync thousands of library files.

## Put it online (Streamlit Community Cloud)

1. Sign in at <https://share.streamlit.io> with GitHub and choose **Create app**.
2. Pick this repository, branch `main`, main file `app.py`.
3. Open **Advanced settings**, choose Python 3.13, and paste this into **Secrets** with your own key:
   `GROQ_API_KEY = "your-key"`
4. Choose **Deploy**. The first start takes several minutes because it installs everything and builds the index.

Never put the key in a file on GitHub. Everyone who opens the site shares its daily AI limit.

## Features

| Feature | What it does |
|---|---|
| Ask RuleMate | Chat with follow-up questions, answered from the document |
| Evidence Lens | Shows the supporting passage, section and PDF page, and can open the original page with the passage highlighted |
| Trust meter | Strong, partial or insufficient, based on checked quotes and never on a made-up percentage |
| Scenario Simulator | Finds the rules, conditions and open points for a described situation |
| Compare Rules | Looks up two concepts and explains the documented differences |

**Page numbers:** RuleMate shows the PDF page number, the one in your PDF viewer. The number printed
in the page corner is one higher (PDF page 11 is printed as 12).

## Files

| File | Purpose |
|---|---|
| `ingest.py` | Reads the PDF, including image tables, and builds the search index |
| `rag.py` | Search, prompts and quote checking. Main function: `answer_question()` |
| `llm.py` | Talks to Gemini and Groq, and switches when one fails |
| `app.py`, `ui.py` | The website and its styling |
| `config.py` | Settings and model names |
| `tests/` | Automatic checks that need no API key |
| `evaluation/evaluate.py` | Marks the 10 official queries and 5 unrelated questions |
| `docs/DESIGN_NOTE.md` | One-page note on chunking, retrieval and prompts |

## Check it

```powershell
python -m pytest tests
python evaluation/evaluate.py --retrieval-only
python evaluation/evaluate.py
```

The last command uses your AI key (15 questions, and it pauses when a per-minute limit is reached) and saves every answer to
`evaluation/results.json`. Its marking looks for key facts, so read the answers yourself too.

## If something goes wrong

| Message | Fix |
|---|---|
| No AI key found | Paste a key into `.env` and save. No restart needed. |
| Gemini or Groq rejected the API key | Copy the key again, without spaces or quotes. |
| Google does not offer the free tier for its project | The key is fine, its Google project is not. Use a key from another AI Studio project, or set up billing. |
| The free limit was reached | Wait a minute. Free plans also have a daily limit, so avoid running the evaluation many times on demo day. |
| The document index is missing | Run `python ingest.py`. |
| You replaced the PDF | Keep the same file name and run `python ingest.py`. It rebuilds by itself. |

To choose a model yourself, add `GROQ_MODEL=model-name` or `GEMINI_MODEL=model-name` to `.env`. Otherwise RuleMate tries
the list in `config.py` in order.
