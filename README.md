# Wanda AI

A private, local AI assistant with chat history, RAG over your own notes, and a Scarlet-Witch-inspired UI.
Runs fully on your laptop with Ollama (Llama 3.2). No cloud, no API key.

> Fan-inspired project, not affiliated with Marvel or Disney.

## Features
- Local LLM (`llama3.2:3b`) with streaming answers
- Chat history in SQLite, with rename, delete and search
- RAG: upload `.txt`, `.md` or `.pdf` notes and Wanda answers from them, with sources shown
- Light and dark theme, responsive sidebar, voice input (browser speech recognition)

## Run it

1. Install [Ollama](https://ollama.com), then pull the required models:
   ```
   ollama pull llama3.2:3b
   ollama pull nomic-embed-text
   ```
2. Create and activate a virtual environment:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
4. Start the app:
   ```
   python app.py
   ```
5. Open [http://localhost:5004](http://localhost:5004) in your browser.

## Project structure

```
wanda/
  app.py               - Flask server + API routes
  templates/
    index.html         - Full SPA frontend
  static/
    silhouettes/       - sc1-sc4.png (background figures)
  wanda.db             - SQLite database (auto-created on first run)
  requirements.txt     - Python dependencies
  make_transparent.py  - Utility to prep silhouette PNGs
```

The home-screen silhouettes use images in `static/silhouettes/` (sc1.png to sc4.png).
They are not included in this repo. Without them the app still works and the background stays as an animated glow.

## Roadmap
- [ ] Login with 2FA
- [ ] Prompt-injection defense
- [ ] Sensitive-data masking
- [ ] Audit log
- [ ] CVE lookup
- [ ] Vision / image model support