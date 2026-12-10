# Mini-PaperArena Hub

Local benchmark and evaluation app based on PaperArena (arXiv:2510.10909) comparing a standard ReAct agent against an adaptive tool-routing agent.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and fill in the credentials for the provider you want to use (OpenAI, Gemini, Ollama, or a custom OpenAI-compatible endpoint). Offline mock mode works without any keys.

To download the official 100-paper corpus and build the conference SQLite database:

```bash
python -m benchmark.download_official_data
```

## Usage

Run the Streamlit interface:

```bash
streamlit run app.py
```

Run a benchmark from the CLI:

```bash
python -m benchmark.runner --dataset mini --agent baseline_react --model Qwen3.8-27B
python -m benchmark.runner --dataset mini --agent adaptive_agent --model Qwen3.8-27B
```

Run tests:

```bash
pytest tests/ -v
```
