# VerifiAI

AI-powered fact-checker. Paste any text (tweet, WhatsApp forward, news article) and get a full credibility report with citations.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up environment
cp .env.example .env
# Edit .env and fill in your API keys

# 3. Run the app
streamlit run app/main.py
```

## API Keys Needed

| Key | Where to get | Cost |
|-----|-------------|------|
| `GROQ_API_KEY` | [console.groq.com](https://console.groq.com) | Free |
| `TAVILY_API_KEY` | [app.tavily.com](https://app.tavily.com) | Free tier |
| `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) | Optional (Phase 3 eval) |

## Pipeline

```
Input Text
  → [1] Input Processor     (clean, detect language)
  → [2] Claim Extractor     (LLM → list of verifiable claims)
  → [3] Query Builder       (LLM → search queries per claim)
  → [4] Retriever           (Tavily + BM25 + dense embedding hybrid)
  → [5] Evidence Selector   (dedup, rank, trim chunks)
  → [6] Verifier            (embed similarity + LLM → verdict per claim)
  → [7] Contradiction Handler (flag contested claims)
  → [8] Credibility Scorer  (weighted formula → 0-100 score)
  → [9] Bias Detector       (sensational phrases, loaded words, vague authority)
  → Report (Streamlit UI with gauge, claim table, citations, PDF export)
```

## Project Structure

```
VerifiAI/
├── app/main.py              # Streamlit UI
├── pipeline/                # 9 pipeline modules + orchestrator
├── models/schemas.py        # Pydantic data contracts
├── utils/                   # LLM client, search client, trusted sources
├── prompts/                 # LLM prompt templates (.txt)
└── tests/                   # Unit tests (pytest)
```

## Run Tests

```bash
pytest tests/ -v
```