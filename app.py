import os, uuid, sqlite3, datetime, base64, io, re
from typing import List, Dict, Optional, Iterable

from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, PlainTextResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import google.generativeai as genai
from pypdf import PdfReader

# ===== .env =====
load_dotenv()
API_KEY = os.getenv("GOOGLE_API_KEY")
if not API_KEY:
    raise RuntimeError("GOOGLE_API_KEY が .env から読み込めません。")
genai.configure(api_key=API_KEY)
MODEL_NAME = "gemini-2.5-flash"
model = genai.GenerativeModel(MODEL_NAME)

# ===== DB =====
DB_PATH = os.path.join(os.path.dirname(__file__), "gemini.db")
def db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    con = db(); cur = con.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS sessions(
        id TEXT PRIMARY KEY,
        title TEXT,
        created_at TEXT
    )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS messages(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        role TEXT,
        content TEXT,
        ts TEXT
    )""")
    cur.execute("""CREATE TABLE IF NOT EXISTS docs(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT,
        chunk TEXT
    )""")
    con.commit(); con.close()
init_db()

# ===== FastAPI =====
app = FastAPI(title="Gemini Chat – stream/history/image/pdf")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500","http://localhost:5500",
        "http://127.0.0.1:8000","http://localhost:8000","*"
    ],
    allow_origin_regex=".*",
    allow_methods=["*"], allow_headers=["*"], allow_credentials=False,
)

# ===== schema =====
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    session_id: Optional[str] = None
    mode: Optional[str] = "general"
    messages: List[Message]
    stream: Optional[bool] = False  # ストリーミング切替（/chat_stream 用）

class ChatResponse(BaseModel):
    session_id: str
    reply: str

# ===== helpers =====
SYSTEM_PROMPTS = {
    "general": "あなたは親切で簡潔な日本語アシスタントです。",
    "study":   "中学生の学習サポートAI。ヒント→手順→答えの順で。",
    "club":    "部活連絡の要約AI。日時・場所・持ち物を箇条書きで。",
    "streamer":"配信者支援AI。短く箇条書きで提案。"
}
def now_iso(): return datetime.datetime.utcnow().isoformat()

def ensure_session(con: sqlite3.Connection, sid: Optional[str], mode: str, first_user: Optional[str]) -> str:
    cur = con.cursor()
    if sid:
        row = cur.execute("SELECT id FROM sessions WHERE id=?", (sid,)).fetchone()
        if row: return sid
    sid = str(uuid.uuid4())
    title = (first_user or "新しいチャット").strip()[:30]
    cur.execute("INSERT INTO sessions(id,title,created_at) VALUES(?,?,?)",(sid,title,now_iso()))
    sys = SYSTEM_PROMPTS.get(mode or "general", SYSTEM_PROMPTS["general"])
    cur.execute("INSERT INTO messages(session_id,role,content,ts) VALUES(?,?,?,?)",(sid,"system",sys,now_iso()))
    con.commit()
    return sid

def add_message(con: sqlite3.Connection, sid:str, role:str, content:str):
    con.execute("INSERT INTO messages(session_id,role,content,ts) VALUES(?,?,?,?)",(sid,role,content,now_iso()))
    con.commit()

def get_history(con: sqlite3.Connection, sid:str, limit:int=50)->List[Dict[str,str]]:
    rows = con.execute("SELECT role,content FROM messages WHERE session_id=? ORDER BY id ASC",(sid,)).fetchall()
    msgs = [{"role":r["role"],"content":r["content"]} for r in rows]
    return msgs[-limit:]

def summarize_title(first_user:str, assistant_reply:str)->str:
    prompt = f"以下の会話のタイトルを日本語で12文字以内、名詞中心で：\nユーザー: {first_user}\nAI: {assistant_reply}"
    try:
        t = genai.GenerativeModel(MODEL_NAME).generate_content(prompt).text.strip()
        t = re.sub(r"[\n\r]", "", t)
        return t[:20] if t else "新しいチャット"
    except:
        return (first_user or "新しいチャット")[:20] if first_user else "新しいチャット"

def add_doc_chunks(con: sqlite3.Connection, sid:str, text:str, chunk_size:int=1000, overlap:int=120):
    text = re.sub(r"\s+", " ", text)
    i=0
    while i < len(text):
        chunk = text[i:i+chunk_size]
        con.execute("INSERT INTO docs(session_id,chunk) VALUES(?,?)",(sid,chunk))
        i += chunk_size - overlap
    con.commit()

def retrieve_chunks(con: sqlite3.Connection, sid:str, query:str, k:int=3)->List[str]:
    rows = con.execute("SELECT chunk FROM docs WHERE session_id=?", (sid,)).fetchall()
    if not rows: return []
    qwords = [w for w in re.split(r"\W+", query.lower()) if w]
    def score(ch):
        s=0; low=ch.lower()
        for w in qwords:
            if w in low: s+=1
        return s
    ranked = sorted([r["chunk"] for r in rows], key=score, reverse=True)
    return [c for c in ranked[:k] if c]

def build_prompt_with_rag(history:List[Dict[str,str]], ctx_chunks:List[str])->str:
    prefix = ""
    if ctx_chunks:
        joined = "\n---\n".join(ctx_chunks)
        prefix = f"[参考資料]\n{joined}\n\n[会話]\n"
    convo = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    return prefix + convo

# ===== API =====
@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_NAME}

@app.get("/sessions")
def list_sessions():
    con = db()
    rows = con.execute("SELECT id,title,created_at FROM sessions ORDER BY created_at DESC").fetchall()
    con.close()
    return [{"id":r["id"],"title":r["title"],"created_at":r["created_at"]} for r in rows]

@app.get("/sessions/{sid}")
def session_detail(sid:str):
    con = db()
    s = con.execute("SELECT id,title,created_at FROM sessions WHERE id=?", (sid,)).fetchone()
    if not s: con.close(); raise HTTPException(404, "session not found")
    msgs = con.execute("SELECT role,content,ts FROM messages WHERE session_id=? ORDER BY id ASC",(sid,)).fetchall()
    con.close()
    return {"id":s["id"],"title":s["title"],"messages":[{"role":m["role"],"content":m["content"],"ts":m["ts"]} for m in msgs]}

@app.post("/sessions")
def new_session():
    con = db()
    sid = ensure_session(con, None, "general", "新しいチャット")
    con.close()
    return {"id": sid}

@app.patch("/sessions/{sid}/title")
def rename_session(sid:str, title:str):
    con = db(); con.execute("UPDATE sessions SET title=? WHERE id=?", (title[:60], sid)); con.commit(); con.close()
    return {"ok": True}

@app.delete("/sessions/{sid}")
def delete_session(sid:str):
    con = db()
    con.execute("DELETE FROM messages WHERE session_id=?", (sid,))
    con.execute("DELETE FROM sessions WHERE id=?", (sid,))
    con.execute("DELETE FROM docs WHERE session_id=?", (sid,))
    con.commit(); con.close()
    return {"ok": True}

# ---- 互換：/fild/sessions を叩かれても動くように（保険）----
@app.get("/fild/sessions")
def list_sessions_alias():
    return list_sessions()

@app.get("/fild/sessions/{sid}")
def session_detail_alias(sid: str):
    return session_detail(sid)

# ---- 画像質問（multipart）----
@app.post("/chat_image", response_class=PlainTextResponse)
async def chat_image(session_id: Optional[str] = Form(None),
                     mode: Optional[str] = Form("general"),
                     prompt: str = Form("この画像を説明して"),
                     file: UploadFile = File(...)):
    con = db()
    sid = ensure_session(con, session_id, mode or "general", prompt)
    add_message(con, sid, "user", f"(画像質問) {prompt}")

    data = await file.read()
    mime = file.content_type or "image/png"
    img_part = {"inline_data": {"mime_type": mime, "data": base64.b64encode(data).decode()}}

    try:
        resp = model.generate_content([{"text": prompt}, img_part])
        text = resp.text or "(no text)"
    except Exception as e:
        con.close(); raise HTTPException(500, f"Gemini error: {e}")

    add_message(con, sid, "assistant", text)
    con.close()
    return text

# ---- PDF取り込み（RAG用）----
@app.post("/upload_pdf")
async def upload_pdf(session_id: Optional[str] = Form(None),
                     mode: Optional[str] = Form("general"),
                     file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "PDFのみ対応")
    con = db()
    sid = ensure_session(con, session_id, mode or "general", "PDF取り込み")
    data = await file.read()
    reader = PdfReader(io.BytesIO(data))
    text = ""
    for page in reader.pages:
        t = page.extract_text() or ""
        text += "\n" + t
    add_doc_chunks(con, sid, text)
    con.close()
    return {"ok": True, "session_id": sid, "pages": len(reader.pages)}

# ---- 通常チャット（まとめ返答）----
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    con = db()
    first_user = next((m.content for m in req.messages if m.role=="user"), None)
    sid = ensure_session(con, req.session_id, req.mode or "general", first_user)

    for m in req.messages:
        if m.role not in ("system","user","assistant"):
            con.close(); raise HTTPException(400, "invalid role")
        content = (m.content or "").strip()
        if content: add_message(con, sid, m.role, content)

    history = get_history(con, sid, limit=50)
    ctx = retrieve_chunks(con, sid, first_user or "", k=3)
    prompt_text = build_prompt_with_rag(history, ctx)

    try:
        resp = model.generate_content(prompt_text)
        text = resp.text or "(no text)"
    except Exception as e:
        con.close(); raise HTTPException(500, f"Gemini error: {e}")

    add_message(con, sid, "assistant", text)

    # 初回応答後、タイトルを短く自動要約
    cur = con.cursor()
    row = cur.execute("SELECT title FROM sessions WHERE id=?", (sid,)).fetchone()
    if row and first_user and (row["title"] in ("新しいチャット", first_user[:30])):
        new_title = summarize_title(first_user, text)
        cur.execute("UPDATE sessions SET title=? WHERE id=?", (new_title, sid)); con.commit()

    con.close()
    return ChatResponse(session_id=sid, reply=text)

# ---- ストリーミング（タイピング風）----
@app.post("/chat_stream")
def chat_stream(req: ChatRequest):
    con = db()
    first_user = next((m.content for m in req.messages if m.role=="user"), None)
    sid = ensure_session(con, req.session_id, req.mode or "general", first_user)
    for m in req.messages:
        if m.role not in ("system","user","assistant"):
            con.close(); raise HTTPException(400, "invalid role")
        content = (m.content or "").strip()
        if content: add_message(con, sid, m.role, content)

    history = get_history(con, sid, limit=50)
    ctx = retrieve_chunks(con, sid, first_user or "", k=3)
    prompt_text = build_prompt_with_rag(history, ctx)

    def gen() -> Iterable[bytes]:
        full = []
        try:
            stream = model.generate_content(prompt_text, stream=True)
            for ev in stream:
                piece = getattr(ev, "text", None)
                if piece:
                    full.append(piece)
                    yield piece.encode("utf-8")
        except Exception as e:
            yield f"\n[ERROR] {e}".encode("utf-8")
        # 保存とタイトル要約
        text = "".join(full) if full else "(no text)"
        add_message(db(), sid, "assistant", text)  # 別接続で保存
        con2 = db()
        if first_user:
            row = con2.execute("SELECT title FROM sessions WHERE id=?", (sid,)).fetchone()
            if row and (row["title"] in ("新しいチャット", first_user[:30])):
                new_title = summarize_title(first_user, text)
                con2.execute("UPDATE sessions SET title=? WHERE id=?", (new_title, sid)); con2.commit()
        con2.close()

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8")
from fastapi.staticfiles import StaticFiles  # ← 追加

# これをどこかで1回だけ（例えば /health の下あたり）
app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
