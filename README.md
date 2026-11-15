# Wanda

A local, private AI assistant with a chat history UI, built with Flask, SQLite and Ollama (Llama 3.2).

> Fan-inspired project, not affiliated with Marvel or Disney.

## Run it
1. Install [Ollama](https://ollama.com) and run `ollama pull llama3.2:3b`
2. `python -m venv venv` then `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python app.py` and open http://localhost:5004

## Features so far@'
# Wanda AI

A private, local AI assistant with chat history, RAG over your own notes, and a Scarlet-Witch-inspired UI.
Runs fully on your laptop with Ollama (Llama 3.2). No cloud and no API key.

> Fan-inspired project, not affiliated with Marvel or Disney.

## Features
- Local LLM (llama3.2:3b) with streaming answers
- Chat history in SQLite, with rename, delete and search
- RAG: upload .txt, .md or .pdf notes and Wanda answers from them, with sources shown
- Light and dark theme, responsive sidebar, voice input (browser speech recognition)

## Run it
1. Install Ollama from https://ollama.com, then run:
   `ollama pull llama3.2:3b` and `ollama pull nomic-embed-text`
2. `python -m venv venv` then `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python app.py` and open http://localhost:5004

The home-screen silhouettes use your own images in `static/silhouettes/` (sc1.png to sc4.png).
They are not included in this repo. Without them the app works and the background stays plain.

## Roadmap
Login with 2FA, prompt-injection defense, sensitive-data masking, audit log, CVE lookup.
'@ | Set-Content -Encoding ascii README.md
- Local LLM, no cloud and no API key
- Streaming answers
- Chat history saved in SQLite
- Light and dark theme

## Planned
RAG over your own notes, login with 2FA, prompt-injection defense, CVE lookup.