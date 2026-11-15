import requests

BASE = "http://localhost:5004/api"

notes = ("Wanda lab notes. The project demo is on 20 December. "
         "The secret launch code word for the demo is Crimson Falcon. "
         "The demo laptop must have Ollama running before the presentation starts.")

r = requests.post(f"{BASE}/docs", files={"file": ("test_notes.txt", notes.encode("utf-8"))})
print("upload:", r.status_code, r.json())

chat_id = requests.post(f"{BASE}/chats").json()["id"]
q = "What is the secret launch code word for the demo?"
r = requests.post(f"{BASE}/chats/{chat_id}/message", json={"message": q}, timeout=300)
print("Q:", q)
print("A:", r.text)
print("docs:", requests.get(f"{BASE}/docs").json())