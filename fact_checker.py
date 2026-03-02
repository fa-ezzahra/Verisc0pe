"""
╔══════════════════════════════════════════════════════════════════╗
║  VERISCOPE — News & Claim Verification · Multi-Agent System     ║
║  Stack  : LangGraph · LangChain · OpenAI · Gradio               ║
║  MCP    : Tavily (web search) · Instagram (custom MCP server)   ║
║  Output : Correction posts · HTML blogs · Audio (gTTS)          ║
║  Image  : gpt-image-1 (AI) with PIL fallback                    ║
║  Trace  : Langfuse observability (optional)                     ║
╚══════════════════════════════════════════════════════════════════╝

Setup:
    pip install -r requirements.txt
    node --version          # Node.js required for Tavily MCP (npx)

.env:
    OPENAI_API_KEY=sk-...
    TAVILY_API_KEY=tvly-...              # free tier: 1000 req/month
    INSTAGRAM_USERNAME=your_username
    INSTAGRAM_PASSWORD=your_password
    LANGFUSE_SECRET_KEY=sk-lf-...       # optional
    LANGFUSE_PUBLIC_KEY=pk-lf-...       # optional

Commands:
    Verify: vaccines cause autism
    Monitor #covid19 on Instagram
    Check this news: [paste article or headline]
    Post correction to Instagram
"""

import os, operator, asyncio, threading, datetime, httpx, json, textwrap, re, webbrowser
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_mcp_adapters.client import MultiServerMCPClient

# ── RAG: FAISS vector store for checked facts ──
FACTS_FAISS_PATH = "veriscope_facts.index"
FACTS_META_PATH = "veriscope_facts_meta.json"
_facts_db = None
_facts_meta = []

def _init_facts_db():
    global _facts_db, _facts_meta
    embeddings = OpenAIEmbeddings(openai_api_key=os.getenv("OPENAI_API_KEY"))
    if os.path.exists(FACTS_FAISS_PATH):
        _facts_db = FAISS.load_local(FACTS_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
        if os.path.exists(FACTS_META_PATH):
            with open(FACTS_META_PATH, "r", encoding="utf-8") as f:
                _facts_meta = json.load(f)
    else:
        _facts_db = FAISS.from_texts([""], embeddings)
        _facts_db.delete([0])
        _facts_meta = []

def _save_facts_db():
    if _facts_db:
        _facts_db.save_local(FACTS_FAISS_PATH)
    with open(FACTS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(_facts_meta, f, ensure_ascii=False, indent=2)

def store_fact(claim, verdict, evidence, meta=None):
    """Store a checked fact in the FAISS vector store."""
    if _facts_db is None:
        _init_facts_db()
    text = f"Claim: {claim}\nVerdict: {verdict}\nEvidence: {evidence}"
    _facts_db.add_texts([text])
    _facts_meta.append({"claim": claim, "verdict": verdict, "evidence": evidence, "meta": meta or {}})
    _save_facts_db()

def retrieve_similar_fact(claim, k=1, threshold=0.85):
    """Retrieve similar checked facts from the FAISS vector store."""
    if _facts_db is None:
        _init_facts_db()
    if not _facts_meta:
        return None
    results = _facts_db.similarity_search_with_score(claim, k=k)
    for doc, score in results:
        # Lower score is better (cosine distance)
        if score < (1-threshold):
            idx = doc.metadata.get("index", None)
            if idx is not None and idx < len(_facts_meta):
                return _facts_meta[idx]
            # fallback: parse from doc.page_content
            return {"text": doc.page_content}
    return None
from typing import TypedDict, Optional, Annotated, List
from pathlib import Path
from dotenv import load_dotenv

REPORTS_DIR = Path("veriscope_reports")
REPORTS_DIR.mkdir(exist_ok=True)
_last_report_path: list[str] = [""]   # tracks last saved HTML report

load_dotenv()

import sys
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

import gradio as gr
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END

# ── Optional deps ──────────────────────────────────────────────────
try:
    from PIL import Image, ImageDraw
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    from gtts import gTTS
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False

import importlib.util
INSTA_AVAILABLE = importlib.util.find_spec("instagrapi") is not None


# ── LLM ────────────────────────────────────────────────────────────
_llm_kw = {
    "model": "gpt-4o-mini",
    "max_tokens": 1200,
    "temperature": 0.3,
    "openai_api_key": os.getenv("OPENAI_API_KEY"),
    "openai_api_base": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
}

# Langfuse (optional tracing)
try:
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler as LFHandler

    if (pk := os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()) and \
       (sk := os.getenv("LANGFUSE_SECRET_KEY", "").strip()) and \
       not pk.endswith("...") and not sk.endswith("..."):

        Langfuse(public_key=pk, secret_key=sk,
                 host=os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com").rstrip("/"))

        _llm_kw["callbacks"] = [LFHandler()]
        print("✓ Langfuse tracing enabled")
    # else: silently skip

except Exception:
    pass  # fail silently – don't break the app

llm = ChatOpenAI(**_llm_kw)
# ══════════════════════════════════════════════════════════════════
#  MCP SETUP
#  We keep a persistent background event loop so MCP subprocess
#  connections (stdio transport) stay alive for the app's lifetime.
# ══════════════════════════════════════════════════════════════════

_bg_loop = asyncio.new_event_loop()
threading.Thread(target=_bg_loop.run_forever, daemon=True, name="mcp-loop").start()


def _sync(coro, timeout: int = 30):
    """Submit a coroutine to the background MCP event loop and wait for it."""
    return asyncio.run_coroutine_threadsafe(coro, _bg_loop).result(timeout=timeout)


# Build MCP server config from available credentials
_mcp_cfg: dict = {}

_tavily_key = os.getenv("TAVILY_API_KEY", "")
if _tavily_key:
    _mcp_cfg["tavily"] = {
        "command": "npx",
        "args": ["-y", "tavily-mcp@latest"],
        "env": {**os.environ, "TAVILY_API_KEY": _tavily_key},
        "transport": "stdio",
    }

_ig_user = os.getenv("INSTAGRAM_USERNAME", "")
_ig_pass = os.getenv("INSTAGRAM_PASSWORD", "")
_ig_server = str(Path(__file__).parent / "instagram_mcp_server.py")
if _ig_user and _ig_pass and INSTA_AVAILABLE and Path(_ig_server).exists():
    _mcp_cfg["instagram"] = {
        "command": "python",
        "args": [_ig_server],
        "env": {
            **os.environ,
            "INSTAGRAM_USERNAME": _ig_user,
            "INSTAGRAM_PASSWORD": _ig_pass,
        },
        "transport": "stdio",
    }

# Initialize MCP client (stays alive in background loop)
_mcp_client = None
_mcp_tools   = {}

async def _init_mcp_async():
    global _mcp_client, _mcp_tools
    if not _mcp_cfg:
        print("No MCP servers configured in _mcp_cfg.")
        return

    print("Initializing MultiServerMCPClient ...")
    _mcp_client = MultiServerMCPClient(_mcp_cfg)

    # This line discovers and loads the tools (connects lazily under the hood)
    tools_list = await _mcp_client.get_tools()
    _mcp_tools = {t.name: t for t in tools_list}

    loaded = list(_mcp_tools.keys())
    if loaded:
        print(f"✓ MCP tools loaded successfully: {loaded}")
    else:
        print("⚠ No tools discovered from MCP servers.")


try:
    _sync(_init_mcp_async(), timeout=60)
except Exception as exc:
    print(f"⚠ MCP initialization failed: {exc}")
    print("   → Falling back to Wikipedia / DuckDuckGo search.")
    print("   → Check that your MCP servers (Tavily npx, instagram_mcp_server.py) are startable.")


def _call_mcp(tool_name: str, **kwargs) -> Optional[str]:
    """Call an MCP tool by name. Returns None if the tool is not loaded."""
    tool = _mcp_tools.get(tool_name)
    if tool is None:
        return None
    return _sync(tool.ainvoke(kwargs))


# ── Fallback search (no Tavily MCP) ───────────────────────────────
def _fallback_search(query: str) -> str:
    """ddgs (renamed from duckduckgo_search) then Wikipedia."""
    # Try ddgs (new package name) first, then old name
    for pkg in ("ddgs", "duckduckgo_search"):
        try:
            mod = __import__(pkg, fromlist=["DDGS"])
            DDGS = mod.DDGS
            with DDGS() as d:
                results = list(d.text(query, max_results=5))
            if results:
                return "\n---\n".join(
                    f"[{r.get('title','')}]\n{r.get('body','')}\nURL: {r.get('href','')}"
                    for r in results
                )
            break
        except Exception:
            continue
    # Wikipedia fallback
    try:
        slug = "_".join(query.split()[:4])
        r = httpx.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}", timeout=8
        )
        if r.status_code == 200:
            d = r.json()
            return f"[Wikipedia: {d.get('title','')}]\n{d.get('extract','')}"
    except Exception:
        pass
    return "No search results available."


def web_search(query: str) -> str:
    """Search via Tavily MCP, or fallback to ddgs/Wikipedia."""
    result = _call_mcp("tavily-search", query=query)
    if result is not None:
        return result
    return _fallback_search(query)


# ── Instagram direct fallback (when MCP not loaded) ───────────────
def _insta_direct(action: str, **kwargs) -> Optional[str]:
    """Use instagrapi directly when the Instagram MCP isn't available."""
    if not INSTA_AVAILABLE:
        return None
    u = os.getenv("INSTAGRAM_USERNAME", "")
    p = os.getenv("INSTAGRAM_PASSWORD", "")
    if not u or not p:
        return None
    try:
        from instagrapi import Client
        cl = Client()
        sess = Path("ig_session.json")
        if sess.exists():
            cl.load_settings(str(sess))
        cl.login(u, p)
        cl.dump_settings(str(sess))
        if action == "monitor":
            tag = kwargs["hashtag"].lstrip("#").strip()
            medias = cl.hashtag_medias_top(tag, amount=6)
            posts = [
                f"URL: https://www.instagram.com/p/{m.code}/\n"
                f"Caption: {(m.caption_text or '')[:300]}\n"
                f"Likes: {m.like_count}"
                for m in medias
            ]
            return "\n\n---\n\n".join(posts) if posts else f"No posts for #{tag}"
        if action == "post":
            media = cl.photo_upload(Path(kwargs["image_path"]), caption=kwargs["caption"])
            return f"✓ Posted: https://www.instagram.com/p/{media.code}/"
    except Exception as e:
        return f"Instagram direct error: {e}"
    return None


def instagram_monitor(hashtag: str) -> str:
    """Monitor Instagram hashtag — MCP first, direct fallback."""
    result = _call_mcp("monitor_hashtag", hashtag=hashtag)
    if result is not None:
        return result
    result = _insta_direct("monitor", hashtag=hashtag)
    if result is not None:
        return result
    return "Instagram not configured. Set INSTAGRAM_USERNAME/PASSWORD in .env"


def instagram_post(image_path: str, caption: str) -> str:
    """Post to Instagram — MCP first, direct fallback."""
    result = _call_mcp("post_photo", image_path=image_path, caption=caption)
    if result is not None:
        return result
    result = _insta_direct("post", image_path=image_path, caption=caption)
    if result is not None:
        return result
    return "Instagram not configured. Set INSTAGRAM_USERNAME/PASSWORD in .env"


# ── State ──────────────────────────────────────────────────────────
class State(TypedDict):
    user_input: str
    task_type: str               # "verify" | "monitor" | "post"
    content: Optional[str]
    claims: Optional[List[str]]
    evidence: Optional[str]
    verdict: Optional[str]       # true | false | misleading | unverified
    confidence: Optional[float]
    correction_caption: Optional[str]
    correction_article: Optional[str]
    image_path: Optional[str]
    audio_path: Optional[str]
    html: Optional[str]
    instagram_result: Optional[str]
    log: Annotated[List[str], operator.add]


# ── Helpers ────────────────────────────────────────────────────────
def ask(system: str, user: str) -> str:
    return llm.invoke(
        [SystemMessage(content=system), HumanMessage(content=user)]
    ).content.strip()


LAST_STATE_FILE = Path("last_correction.json")


def save_last(state: dict):
    data = {k: state.get(k) for k in (
        "claims", "verdict", "confidence",
        "correction_caption", "correction_article", "image_path", "audio_path",
    )}
    LAST_STATE_FILE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def load_last() -> dict:
    if LAST_STATE_FILE.exists():
        return json.loads(LAST_STATE_FILE.read_text(encoding="utf-8"))
    return {}


# ── Correction image (PIL — free, no API) ─────────────────────────
def make_image(title: str, body: str, verdict: str, confidence: float,
               path: str = "correction_post.png") -> Optional[str]:
    if not PIL_AVAILABLE:
        return None
    _vc = {"false": "#cf222e", "misleading": "#e36209",
           "true": "#1a7f37", "unverified": "#6e7781"}
    accent = _vc.get(verdict, "#6e7781")
    img = Image.new("RGB", (1080, 1080), "#0d1117")
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, 1080, 110], fill=accent)
    draw.text((40, 28), "VERISCOPE", fill="white")
    draw.text((700, 28), f"Confidence: {int(confidence*100)}%", fill="white")
    draw.text((700, 65), verdict.upper(), fill="white")
    draw.rectangle([0, 110, 1080, 118], fill="#161b22")
    for i, line in enumerate(textwrap.wrap(title, 46)[:2]):
        draw.text((40, 140 + i * 52), line, fill="#f0f6fc")
    y = 280
    for line in textwrap.wrap(body, 54)[:13]:
        draw.text((40, y), line, fill="#c9d1d9")
        y += 44
    draw.rectangle([0, 1000, 1080, 1080], fill="#161b22")
    draw.text((40, 1032), "VeriScope · News & Claim Verification", fill="#6e7781")
    draw.text((800, 1032), datetime.date.today().isoformat(), fill="#6e7781")
    try:
        img.save(path)
        return path
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
#  AGENT NODES
# ══════════════════════════════════════════════════════════════════

def router_agent(state: State) -> dict:
    """Determines task type and strips the command prefix.

    Tasks (say any of these):
      verify   : "verify: [claim]" | "check: ..." | plain claim text
      blog     : "create blog" | "generate blog" | "make blog" | "blog"
      monitor  : "monitor #tag" | "search instagram" | any input with #hashtag
      post     : "post to instagram" | "post correction" | "publish correction"
    """
    inp = state["user_input"]
    low = inp.lower()
    if any(k in low for k in ["post correction", "post to instagram",
                               "publish correction", "post it", "post now"]):
        task = "post"
    elif any(k in low for k in ["create blog", "generate blog", "make blog",
                                 "build blog", "write blog", "blog report", "blog"]):
        task = "blog"
    elif any(k in low for k in ["monitor", "hashtag", "search instagram"]) or "#" in inp:
        task = "monitor"
    else:
        task = "verify"   # covers "verify", "check", "news", plain claim text
    content = inp
    for p in ["verify:", "verify ", "check this claim:", "check this news:",
              "check:", "check ", "news:", "monitor:", "monitor ", "search instagram:"]:
        if low.startswith(p):
            content = inp[len(p):].strip()
            break
    return {"task_type": task, "content": content, "log": [f"✓ Router → {task}"]}


def blog_loader_agent(state: State) -> dict:
    """Loads the last saved verification into state so image/tts/html can run."""
    print(f"  [Blog Loader] loading last verification (task={state.get('task_type')})...")
    last = load_last()
    if not last.get("claims"):
        return {
            "log": ["✗ No saved verification — run 'verify: [claim]' first, then say 'create blog'"],
        }
    return {
        "claims": last["claims"],
        "verdict": last["verdict"],
        "confidence": last["confidence"],
        "correction_caption": last.get("correction_caption"),
        "correction_article": last.get("correction_article"),
        "log": [f"✓ Blog Loader → '{str(last['claims'][0])[:60]}'"],
    }


def monitor_agent(state: State) -> dict:
    """Fetches Instagram posts via Instagram MCP + web context via Tavily MCP."""
    print("  [Monitor] calling Instagram MCP...")
    raw = state["content"].split()[0] if state["content"] else "news"
    tag = re.sub(r"[^a-zA-Z0-9_]", "", raw)

    ig_data = instagram_monitor(tag)
    web_ctx = web_search(f"{tag} misinformation fact check")

    combined = f"INSTAGRAM POSTS (#{tag}):\n{ig_data}\n\nWEB CONTEXT:\n{web_ctx[:800]}"
    return {"content": combined, "log": [f"✓ Monitor → #{tag} (Instagram MCP + Tavily MCP)"]}


def extractor_agent(state: State) -> dict:
    """Extracts verifiable factual claims from the content."""
    print("  [Extractor] extracting claims...")
    content = state["content"] or ""

    # If the input is a short, direct claim (< 120 chars), use it as-is
    if len(content.strip()) < 120 and "\n" not in content.strip():
        claims = [content.strip()]
        return {"claims": claims, "log": [f"✓ Extractor → direct claim: {claims[0][:60]}"]}

    raw = ask(
        system=(
            "You are a claim extractor. Read the text and list every verifiable "
            "factual assertion (things that can be true or false). "
            "Ignore pure opinions, emotions, and rhetorical questions. "
            "If the text IS a single claim, return it as a one-element array. "
            'Return ONLY a JSON array of strings, e.g. ["claim one","claim two"]. '
            "No explanation, no markdown, no code fences."
        ),
        user=content[:2500],
    )
    # Strip markdown fences if present
    raw = re.sub(r"```(?:json)?|```", "", raw).strip()
    try:
        claims = json.loads(raw)
        if not isinstance(claims, list) or len(claims) == 0:
            raise ValueError
        claims = [str(c).strip() for c in claims if str(c).strip()]
    except Exception:
        # Last resort: treat entire content as one claim
        claims = [content[:200]]
    return {"claims": claims[:5], "log": [f"✓ Extractor → {len(claims)} claim(s)"]}


def verifier_agent(state: State) -> dict:
    """Verifies claims using Tavily MCP (or fallback search), with RAG lookup first."""
    print("  [Verifier] checking RAG/FAISS for similar facts...")
    claims = state.get("claims") or [state["content"]]
    claim = claims[0]
    rag_fact = retrieve_similar_fact(claim)
    if rag_fact:
        print("  [Verifier] found similar checked fact in RAG DB.")
        return {
            "evidence": rag_fact.get("evidence", "(from RAG DB)"),
            "verdict": rag_fact.get("verdict", "unverified"),
            "confidence": 0.99,
            "log": [f"✓ Verifier → {rag_fact.get('verdict','unverified')} (RAG DB)"]
        }
    print("  [Verifier] no similar fact found, running normal verification...")
    query = " ".join(claims[:2]) + " fact check debunked"
    source_label = "Tavily MCP" if "tavily-search" in _mcp_tools else "Wikipedia fallback"
    evidence = web_search(query)
    verdict_raw = ask(
        system=(
            "You are a fact-checker. Assess the claims using the evidence.\n"
            "Return ONLY valid JSON (no markdown, no code fences):\n"
            '{"verdict":"true|false|misleading|unverified",'
            '"confidence":0.0-1.0,'
            '"explanation":"max 80 words"}'
        ),
        user=f"CLAIMS:\n{json.dumps(claims[:3])}\n\nEVIDENCE:\n{evidence[:2500]}",
    )
    cleaned = re.sub(r"```(?:json)?|```", "", verdict_raw).strip()
    try:
        d = json.loads(cleaned)
        verdict = d.get("verdict", "unverified")
        confidence = float(d.get("confidence", 0.5))
    except Exception:
        verdict, confidence = "unverified", 0.5
    # Store the checked fact in RAG DB
    store_fact(claim, verdict, evidence)
    return {
        "evidence": evidence[:2000],
        "verdict": verdict,
        "confidence": confidence,
        "log": [f"✓ Verifier → {verdict} ({int(confidence*100)}%) via {source_label}"],
    }


def correction_writer_agent(state: State) -> dict:
    """Writes the Instagram caption and the full blog article."""
    print("  [Writer] drafting correction content...")
    claims_str = "\n".join(f"- {c}" for c in (state.get("claims") or ["unknown"])[:3])
    conf_pct = int((state.get("confidence") or 0.5) * 100)
    ctx = (
        f"CLAIMS:\n{claims_str}\n"
        f"VERDICT: {state.get('verdict','unverified')} ({conf_pct}% confidence)\n"
        f"EVIDENCE:\n{(state.get('evidence') or '')[:1200]}"
    )
    caption = ask(
        system=(
            "You write for VeriScope, a news and fact-verification platform. "
            "Write a 150-word Instagram post. Include:\n"
            "1. The claim or news headline (in quotes)\n"
            "2. The verdict and one key evidence point\n"
            "3. A call to verify before sharing\n"
            "4. Hashtags ending with #VeriScope #FactCheck\n"
            "Tone: calm, authoritative, non-aggressive."
        ),
        user=ctx,
    )
    article = ask(
        system=(
            "You write for VeriScope, a news and fact-verification platform. "
            "Write a 500-word verification article in plain text (no markdown).\n"
            "Sections (use ALL CAPS headers):\n"
            "THE CLAIM | VERDICT | THE EVIDENCE | CONTEXT | CONCLUSION\n"
            "Be factual, cite sources, explain why people believe or share it."
        ),
        user=ctx,
    )
    # Persist so "create blog" / "post to instagram" commands can reuse this result
    save_last({**state, "correction_caption": caption, "correction_article": article})
    return {
        "correction_caption": caption,
        "correction_article": article,
        "log": [
            "✓ Correction Writer done",
            "  → say 'create blog' for the full report",
            "  → say 'post to instagram' to share the correction",
        ],
    }


def _openai_image(prompt: str, path: str = "correction_post.png") -> Optional[str]:
    """Generate image with gpt-image-1 via OpenAI API."""
    try:
        import base64
        from openai import OpenAI
        client = OpenAI(
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        )
        resp = client.images.generate(
            model="gpt-image-1.5",
            prompt=prompt,
            n=1,
            size="1024x1024",
        )
        img_data = resp.data[0]
        if getattr(img_data, "b64_json", None):
            with open(path, "wb") as f:
                f.write(base64.b64decode(img_data.b64_json))
        else:
            # url fallback
            import httpx as _hx
            content = _hx.get(img_data.url, timeout=30).content
            with open(path, "wb") as f:
                f.write(content)
        return path
    except Exception as e:
        print(f"  ⚠ gpt-image-1 failed: {e}")
        return None


def image_agent(state: State) -> dict:
    """Generates a correction image — gpt-image-1 first, PIL fallback."""
    print("  [Image] generating AI correction image...")
    claims = state.get("claims") or ["Unverified claim"]
    verdict = state.get("verdict") or "unverified"

    # Build DALL-E prompt
    dalle_prompt = (
        f"Editorial fact-check infographic for VeriScope news platform. "
        f"Topic: {claims[0][:80]}. "
        f"Verdict: {verdict}. "
        "Professional journalism style, clean layout, bold typography, "
        "dark background with accent colors. No explicit text in image."
    )

    img_path = _openai_image(dalle_prompt)
    method = "gpt-image-1.5"

    if not img_path:
        # PIL fallback
        img_path = make_image(
            title=claims[0][:60],
            body=(state.get("correction_caption") or "")[:400],
            verdict=verdict,
            confidence=state.get("confidence") or 0.5,
            path="correction_post.png",
        )
        method = "PIL fallback"

    label = f"correction_post.png ({method})" if img_path else "failed"
    return {"image_path": img_path, "log": [f"✓ Image → {label}"]}


def tts_agent(state: State) -> dict:
    """Generates a spoken audio summary with gTTS (free)."""
    print("  [TTS] generating audio...")
    if not TTS_AVAILABLE:
        return {"audio_path": None, "log": ["⚠ TTS skipped (install gtts)"]}
    try:
        script = ask(
            system="Summarize this VeriScope verification in 80 words for spoken audio. Start with 'VeriScope Alert:'",
            user=(state.get("correction_article") or state.get("correction_caption") or "")[:1000],
        )
        path = "correction_audio.mp3"
        gTTS(text=script, lang="en").save(path)
        return {"audio_path": path, "log": ["✓ TTS → correction_audio.mp3"]}
    except Exception as e:
        return {"audio_path": None, "log": [f"⚠ TTS failed: {e}"]}


def html_agent(state: State) -> dict:
    """Builds the VeriScope-branded HTML report and saves it to veriscope_reports/."""
    print("  [HTML] building VeriScope report...")
    date = datetime.date.today().strftime("%B %d, %Y")
    ts   = datetime.datetime.now().strftime("%H:%M")
    claims  = state.get("claims") or ["Unknown claim"]
    verdict = state.get("verdict") or "unverified"
    conf    = int((state.get("confidence") or 0.5) * 100)

    _vc = {"false": "#dc2626", "misleading": "#f97316",
           "true":  "#16a34a", "unverified": "#6b7280"}
    color = _vc.get(verdict, "#6b7280")
    icons = {"false": "✗ FALSE", "misleading": "⚠ MISLEADING",
             "true":  "✓ TRUE",  "unverified": "? UNVERIFIED"}
    verdict_label = icons.get(verdict, "? UNVERIFIED")
    mcp_label = ", ".join(_mcp_tools.keys()) if _mcp_tools else "Wikipedia"

    # Format article body
    paras = ""
    for line in (state.get("correction_article") or "").splitlines():
        line = line.strip()
        if not line:
            paras += "<br/>"
            continue
        if re.match(r"^[A-Z][A-Z ]{2,}$", line):
            paras += f'<h3 class="sec">{line}</h3>'
        else:
            paras += f"<p>{line}</p>"

    img_abs = ""
    if state.get("image_path") and Path(state["image_path"]).exists():
        img_abs = Path(state["image_path"]).absolute().as_uri()

    audio_abs = ""
    if state.get("audio_path") and Path(state["audio_path"]).exists():
        audio_abs = Path(state["audio_path"]).absolute().as_uri()

    ig_res = state.get("instagram_result") or ""
    caption = (state.get("correction_caption") or "").replace("<", "&lt;").replace(">", "&gt;")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>VeriScope — {claims[0][:70]}</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');
:root{{
  --red:#dc2626;--red-light:#fee2e2;--red-mid:#fca5a5;
  --acc:{color};--acc-light:{color}18;--acc-mid:{color}55;
  --bg:#f9fafb;--surface:#ffffff;--surface2:#f3f4f6;
  --border:#e5e7eb;--border2:#d1d5db;
  --text:#111827;--text2:#374151;--muted:#6b7280;--muted2:#9ca3af;
}}
*{{box-sizing:border-box;margin:0;padding:0}}
body{{font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--text);
      line-height:1.75;min-height:100vh;-webkit-font-smoothing:antialiased}}

/* ── NAV ── */
nav{{background:var(--surface);border-bottom:1px solid var(--border);padding:0 40px;
     display:flex;align-items:center;justify-content:space-between;height:64px;
     position:sticky;top:0;z-index:99;box-shadow:0 1px 8px rgba(0,0,0,.06)}}
.logo{{font-size:1.4rem;font-weight:900;letter-spacing:-1.5px;text-decoration:none;display:flex;align-items:center;gap:0}}
.logo .v{{color:var(--red)}}.logo .rest{{color:#111827}}
.nav-right{{display:flex;align-items:center;gap:16px}}
.nav-tag{{color:var(--muted);font-size:.75rem;font-weight:500}}
.nav-badge{{background:var(--surface2);border:1px solid var(--border2);color:var(--muted);
            font-size:.68rem;font-weight:600;padding:3px 10px;border-radius:20px;letter-spacing:.3px}}

/* ── HERO / HEADER ── */
.hero{{background:var(--surface);border-bottom:1px solid var(--border);padding:56px 40px 44px}}
.hero-inner{{max-width:860px;margin:0 auto}}
.eyebrow{{display:inline-flex;align-items:center;gap:8px;margin-bottom:24px}}
.eyebrow-chip{{background:var(--red);color:#fff;font-size:.65rem;font-weight:700;
               letter-spacing:2px;text-transform:uppercase;padding:4px 12px;border-radius:3px}}
.eyebrow-date{{color:var(--muted);font-size:.8rem}}
.hero h1{{font-size:2.1rem;font-weight:800;line-height:1.22;color:var(--text);
          margin-bottom:24px;max-width:780px;letter-spacing:-.5px}}
.verdict-banner{{display:inline-flex;align-items:center;gap:10px;
                 background:var(--acc-light);border-left:4px solid var(--acc);
                 color:var(--acc);padding:10px 20px;border-radius:0 8px 8px 0;
                 font-weight:800;font-size:1rem;letter-spacing:.4px;margin-bottom:14px}}
.hero-byline{{display:flex;align-items:center;gap:20px;margin-top:12px;
              color:var(--muted);font-size:.82rem}}
.hero-byline span{{display:flex;align-items:center;gap:6px}}
.dot{{width:3px;height:3px;background:var(--muted2);border-radius:50%;display:inline-block}}

/* ── CONTENT AREA ── */
.content{{max-width:860px;margin:0 auto;padding:44px 40px}}

/* confidence meter */
.conf-card{{background:var(--surface);border:1px solid var(--border);border-radius:12px;
            padding:20px 24px;margin-bottom:32px;box-shadow:0 1px 4px rgba(0,0,0,.04)}}
.conf-row{{display:flex;justify-content:space-between;align-items:center;margin-bottom:12px}}
.conf-label{{font-weight:700;color:var(--text2);font-size:.88rem;text-transform:uppercase;
             letter-spacing:.8px}}
.conf-pct{{font-size:1.6rem;font-weight:900;color:var(--acc);letter-spacing:-1px}}
.bar{{height:6px;background:var(--surface2);border-radius:3px;overflow:hidden}}
.fill{{height:100%;background:linear-gradient(90deg,var(--acc),var(--acc-mid));
       border-radius:3px;width:{conf}%;transition:width .8s ease}}

/* claims */
.claims-card{{background:var(--surface);border:1px solid var(--border);border-radius:12px;
              padding:20px 24px;margin-bottom:32px;border-left:4px solid var(--acc);
              box-shadow:0 1px 4px rgba(0,0,0,.04)}}
.section-label{{font-size:.68rem;font-weight:700;text-transform:uppercase;
                letter-spacing:2px;color:var(--muted);margin-bottom:12px}}
.claims-card ul{{list-style:none;display:flex;flex-direction:column;gap:6px}}
.claims-card li{{color:var(--text2);font-size:.95rem;display:flex;align-items:flex-start;gap:10px;padding:4px 0}}
.claims-card li::before{{content:"{icons.get(verdict,'?')[0]}";color:var(--acc);font-weight:800;font-size:1rem;flex-shrink:0;margin-top:1px}}

/* image */
.article-img{{width:100%;max-width:100%;border-radius:12px;margin:8px 0 32px;
              display:block;border:1px solid var(--border);
              box-shadow:0 4px 24px rgba(0,0,0,.08)}}

/* article body */
.article{{margin-bottom:36px}}
.article .sec{{color:var(--red);font-size:.7rem;font-weight:800;text-transform:uppercase;
               letter-spacing:2.5px;margin:36px 0 12px;padding-bottom:8px;
               border-bottom:2px solid var(--red-light)}}
.article p{{color:var(--text2);margin-bottom:18px;font-size:1.02rem;line-height:1.8}}

/* divider */
.divider{{height:1px;background:var(--border);margin:36px 0}}

/* info cards */
.card{{background:var(--surface);border:1px solid var(--border);border-radius:12px;
       padding:22px 24px;margin:24px 0;box-shadow:0 1px 4px rgba(0,0,0,.04)}}
.card h4{{color:var(--text);font-size:.82rem;font-weight:700;text-transform:uppercase;
          letter-spacing:1.2px;margin-bottom:14px;display:flex;align-items:center;gap:8px}}
.ig-text{{white-space:pre-wrap;font-family:'Inter',sans-serif;color:var(--text2);
          font-size:.93rem;line-height:1.7;background:var(--surface2);
          border-radius:8px;padding:16px;border:1px solid var(--border)}}
.ig-posted{{color:#15803d;font-weight:600;font-size:.95rem}}

/* audio */
audio{{width:100%;border-radius:8px;margin-top:4px}}

/* pipeline log */
.log{{background:var(--surface2);border:1px solid var(--border);border-radius:12px;
      padding:18px 22px;margin-top:40px;font-family:'SF Mono',monospace;
      font-size:.78rem;color:var(--muted);line-height:2}}
.log strong{{color:var(--text2);font-size:.72rem;text-transform:uppercase;letter-spacing:1px}}

/* footer */
footer{{text-align:center;color:var(--muted2);font-size:.75rem;
        margin-top:56px;padding:28px 0;border-top:1px solid var(--border);
        letter-spacing:.3px}}
footer .fl{{color:var(--red);font-weight:800}}
</style>
</head>
<body>

<nav>
  <a class="logo" href="#"><span class="v">Veri</span><span class="rest">Scope</span></a>
  <div class="nav-right">
    <span class="nav-tag">News &amp; Claim Verification</span>
    <span class="nav-badge">MCP: {mcp_label}</span>
  </div>
</nav>

<div class="hero">
  <div class="hero-inner">
    <div class="eyebrow">
      <span class="eyebrow-chip">Verification Report</span>
      <span class="eyebrow-date">{date} &nbsp;·&nbsp; {ts}</span>
    </div>
    <h1>{claims[0][:120]}</h1>
    <div class="verdict-banner">{verdict_label}</div>
    <div class="hero-byline">
      <span>VeriScope Multi-Agent System</span>
      <span class="dot"></span>
      <span>Confidence: <strong style="color:var(--acc)">{conf}%</strong></span>
      <span class="dot"></span>
      <span>{len(claims)} claim(s) analyzed</span>
    </div>
  </div>
</div>

<div class="content">

  <div class="conf-card">
    <div class="conf-row">
      <span class="conf-label">Verification Confidence</span>
      <span class="conf-pct">{conf}%</span>
    </div>
    <div class="bar"><div class="fill"></div></div>
  </div>

  <div class="claims-card">
    <div class="section-label">Claims Analyzed</div>
    <ul>{"".join(f"<li>{c}</li>" for c in claims[:5])}</ul>
  </div>

  {"<img class='article-img' src='" + img_abs + "' alt='VeriScope AI illustration'/>" if img_abs else ""}

  <div class="article">{paras}</div>

  {"<div class='card'><h4>🔊 Audio Summary</h4><audio controls><source src='" + audio_abs + "' type='audio/mpeg'></audio></div>" if audio_abs else ""}

  <div class="divider"></div>

  <div class="card">
    <h4>📱 Instagram Correction Post</h4>
    <div class="ig-text">{caption}</div>
  </div>

  {"<div class='card' style='border-color:#16a34a;border-left-width:4px'><h4>✅ Posted to Instagram</h4><p class='ig-posted'>" + ig_res + "</p></div>" if ig_res else ""}

  <div class="log">
    <strong>Pipeline Log</strong><br/>
    {"<br/>".join(state.get("log", []))}
  </div>

</div>

<footer>
  <span class="fl">Veri</span>Scope &nbsp;·&nbsp; News &amp; Claim Verification &nbsp;·&nbsp; {date}
</footer>

</body>
</html>"""

    save_last(state)
    fname = REPORTS_DIR / f"report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
    fname.write_text(html, encoding="utf-8")
    _last_report_path[0] = str(fname.absolute())
    print(f"  [HTML] saved → {fname}")
    return {
        "html": html,
        "log": [f"✓ VeriScope report → {fname.name}"],
    }


def instagram_post_agent(state: State) -> dict:
    """Posts the correction image + caption via Instagram MCP."""
    print("  [Instagram Post] calling Instagram MCP...")
    img_path = state.get("image_path")
    caption = state.get("correction_caption")

    if state["task_type"] == "post":
        last = load_last()
        img_path = img_path or last.get("image_path")
        caption = caption or last.get("correction_caption") or "VeriScope verification. #VeriScope #FactCheck"

    if not img_path or not Path(img_path).exists():
        img_path = make_image(
            title="VERISCOPE",
            body=(caption or "")[:300],
            verdict=state.get("verdict") or "unverified",
            confidence=state.get("confidence") or 0.5,
        )

    if not img_path:
        return {
            "instagram_result": "No image available (install Pillow).",
            "log": ["✗ Instagram: no image"],
        }

    result = instagram_post(img_path, caption or "")
    return {"instagram_result": result, "log": [f"✓ Instagram MCP: {result[:80]}"]}


# ══════════════════════════════════════════════════════════════════
#  LANGGRAPH
# ══════════════════════════════════════════════════════════════════

def _route(state: State) -> str:
    t = state["task_type"]
    if t == "post":
        return "instagram_post"
    if t == "blog":
        return "blog_loader"
    if t == "monitor":
        return "monitor"
    return "extractor"   # "verify" (default)


def build_graph():
    g = StateGraph(State)
    g.add_node("router",         router_agent)
    g.add_node("blog_loader",    blog_loader_agent)
    g.add_node("monitor",        monitor_agent)
    g.add_node("extractor",      extractor_agent)
    g.add_node("verifier",       verifier_agent)
    g.add_node("writer",         correction_writer_agent)
    g.add_node("image",          image_agent)
    g.add_node("tts",            tts_agent)
    g.add_node("html",           html_agent)
    g.add_node("instagram_post", instagram_post_agent)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router", _route,
        {
            "extractor":      "extractor",
            "monitor":        "monitor",
            "blog_loader":    "blog_loader",
            "instagram_post": "instagram_post",
        },
    )

    # ── verify / monitor path ──────────────────────────────────────
    # router → (monitor →) extractor → verifier → writer → END
    # writer saves state; user can then say "create blog" or "post to instagram"
    g.add_edge("monitor",   "extractor")
    g.add_edge("extractor", "verifier")
    g.add_edge("verifier",  "writer")
    g.add_edge("writer",    END)

    # ── blog path ─────────────────────────────────────────────────
    # router → blog_loader → image ─┐
    #                      → tts  ──┴→ html → END
    g.add_edge("blog_loader", "image")
    g.add_edge("blog_loader", "tts")
    g.add_edge("image",       "html")
    g.add_edge("tts",         "html")
    g.add_edge("html",        END)

    # ── post path ─────────────────────────────────────────────────
    g.add_edge("instagram_post", END)

    return g.compile()


pipeline = build_graph()
print("✓ LangGraph pipeline compiled")


# ══════════════════════════════════════════════════════════════════
#  GRADIO UI
# ══════════════════════════════════════════════════════════════════

def _blank_state(user_input: str) -> State:
    return {
        "user_input": user_input,
        "task_type": "",
        "content": None,
        "claims": None,
        "evidence": None,
        "verdict": None,
        "confidence": None,
        "correction_caption": None,
        "correction_article": None,
        "image_path": None,
        "audio_path": None,
        "html": None,
        "instagram_result": None,
        "log": [],
    }


def _fmt(result: dict) -> str:
    task = result.get("task_type", "")

    # ── Post path ──────────────────────────────────────────────────
    if task == "post":
        r = result.get("instagram_result") or "Not posted."
        return f"Instagram result:\n{r}"

    # ── Blog path ──────────────────────────────────────────────────
    if task == "blog":
        lines = ["Blog report generated — click 'Open Report in Browser'."]
        if result.get("image_path"):
            lines.append(f"Image : {result['image_path']}")
        if result.get("audio_path"):
            lines.append(f"Audio : {result['audio_path']}")
        return "\n".join(lines)

    # ── Verify / Monitor path ──────────────────────────────────────
    verdict = result.get("verdict") or "unverified"
    conf = int((result.get("confidence") or 0.5) * 100)
    icon = {"false": "✗", "misleading": "⚠", "true": "✓"}.get(verdict, "?")
    lines = [f"Verdict: {icon} {verdict.upper()} — {conf}% confidence"]

    claims = result.get("claims") or []
    if claims:
        lines.append(f"\nClaims analyzed ({len(claims)}):")
        for c in claims[:3]:
            lines.append(f"  • {c}")

    cap = (result.get("correction_caption") or "")[:300]
    if cap:
        lines.append(f"\nDraft Instagram correction:\n{cap}")

    lines.append("\nNext steps:")
    lines.append("  → Say 'create blog' to generate the full HTML report")
    lines.append("  → Say 'post to instagram' to publish the correction")
    return "\n".join(lines)


VS_CSS = """
/* ══ VeriScope — Light Mode UI ══ */
body, .gradio-container {
  background:#f9fafb !important;
  font-family:'Segoe UI',system-ui,sans-serif !important;
}
.gradio-container { max-width:1280px !important; }
footer.svelte-1rjryqp, footer { display:none !important; }

/* header band */
#vs-header {
  background:#ffffff;
  border-bottom:3px solid #dc2626;
  border-radius:10px 10px 0 0;
  padding:20px 28px;
  box-shadow:0 1px 4px rgba(0,0,0,.06);
}
#vs-header h1 { font-size:1.7rem; font-weight:900; letter-spacing:-1.5px; margin:0; color:#111827; }
#vs-header h1 .v { color:#dc2626; }
#vs-header .sub { color:#6b7280; font-size:.82rem; margin-top:4px; }
#vs-header .mcp-pill {
  background:#f3f4f6; border:1px solid #e5e7eb;
  color:#9ca3af; font-size:.7rem; padding:3px 10px; border-radius:10px;
  display:inline-block; margin-top:8px;
}

/* panels */
.vs-panel { background:#ffffff !important; border:1px solid #e5e7eb !important;
  border-radius:10px !important; box-shadow:0 1px 4px rgba(0,0,0,.04) !important; }
label { color:#374151 !important; font-size:.78rem !important; font-weight:600 !important;
  text-transform:uppercase !important; letter-spacing:1px !important; }
textarea, input[type=text] {
  background:#ffffff !important; color:#111827 !important;
  border:1px solid #d1d5db !important; border-radius:8px !important; }
textarea:focus, input[type=text]:focus { border-color:#dc2626 !important; outline:none !important; box-shadow:0 0 0 3px #fee2e2 !important; }

/* buttons */
button.primary { background:#dc2626 !important; color:#fff !important;
  border:none !important; border-radius:8px !important;
  font-weight:700 !important; letter-spacing:.3px !important;
  box-shadow:0 1px 4px rgba(220,38,38,.3) !important; }
button.primary:hover { background:#b91c1c !important; }
button.secondary { background:#ffffff !important; color:#6b7280 !important;
  border:1px solid #d1d5db !important; border-radius:8px !important; }
button.secondary:hover { background:#f3f4f6 !important; color:#374151 !important; }

/* response box */
#response-box textarea { color:#111827 !important; font-size:.95rem !important;
  line-height:1.7 !important; }
/* log box */
#log-box textarea { font-family:'SF Mono',Consolas,monospace !important;
  font-size:.78rem !important; color:#6b7280 !important; background:#f9fafb !important; }
/* open btn */
#open-btn button { background:#16a34a !important; color:#fff !important;
  border:none !important; border-radius:8px !important; font-weight:700 !important;
  box-shadow:0 1px 4px rgba(22,163,74,.25) !important; }
#open-btn button:hover { background:#15803d !important; }
/* examples */
.examples-header { color:#9ca3af !important; font-size:.78rem !important; }
"""


def _run(user_input: str):
    """Send a task to the multi-agent orchestrator and return results."""
    if not user_input.strip():
        return "Please enter a task.", "", ""
    try:
        result = pipeline.invoke(_blank_state(user_input))
    except Exception as e:
        return f"Error: {e}", "",
    response = _fmt(result)
    logs = "\n".join(result.get("log") or [])
    return response, logs


def _open_report():
    """Open the last saved HTML report in the system browser."""
    path = _last_report_path[0]
    if path and Path(path).exists():
        webbrowser.open(Path(path).as_uri())
        return f"Opened: {Path(path).name}"
    return "No report yet — run a verification first."


def build_ui():
    mcp_status = ", ".join(_mcp_tools.keys()) if _mcp_tools else "none — Wikipedia fallback active"

    with gr.Blocks(title="VeriScope", css=VS_CSS) as demo:

        # ── Header ─────────────────────────────────────────────────
        gr.HTML(f"""
        <div id="vs-header">
          <h1><span class="v">Veri</span>Scope</h1>
          <div class="sub">News &amp; Claim Verification &nbsp;·&nbsp; Multi-Agent System</div>
          <span class="mcp-pill">MCP: {mcp_status}</span>
        </div>
        """)

        with gr.Row(equal_height=False):

            # ── Left column — input ─────────────────────────────────
            with gr.Column(scale=1, min_width=420):

                task_input = gr.Textbox(
                    label="Task for the orchestrator",
                    placeholder=(
                        "Step 1 — verify a claim:\n"
                        "  Verify: vaccines cause autism\n"
                        "  Check this news: Scientists prove coffee cures cancer\n"
                        "  Monitor #covid19 on Instagram\n\n"
                        "Step 2 — generate the blog (after verifying):\n"
                        "  create blog\n\n"
                        "Step 3 — post the correction to Instagram:\n"
                        "  post to instagram"
                    ),
                    lines=8,
                    elem_classes="vs-panel",
                )

                with gr.Row():
                    run_btn  = gr.Button("▶  Run agents",      variant="primary", scale=3)
                    clear_btn = gr.Button("✕  Clear",           variant="secondary", scale=1)

                gr.Examples(
                    label="Quick examples",
                    examples=[
                        ["Verify: 5G towers spread COVID-19"],
                        ["Verify: the moon landing was faked"],
                        ["Check this news: Scientists prove coffee cures cancer"],
                        ["Monitor #vaccinedangers on Instagram"],
                        ["create blog"],
                        ["post to instagram"],
                    ],
                    inputs=task_input,
                )

                agent_response = gr.Textbox(
                    label="Orchestrator response",
                    lines=14,
                    interactive=False,
                    elem_id="response-box",
                    elem_classes="vs-panel",
                )

            # ── Right column — outputs ──────────────────────────────
            with gr.Column(scale=1, min_width=360):

                with gr.Row():
                    open_btn = gr.Button("🌐  Open Report in Browser", elem_id="open-btn")
                open_status = gr.Textbox(
                    label="Report status", lines=1, interactive=False, elem_classes="vs-panel"
                )

                logs_out = gr.Textbox(
                    label="Pipeline logs",
                    lines=26,
                    interactive=False,
                    elem_id="log-box",
                    elem_classes="vs-panel",
                )

        # ── Wiring ─────────────────────────────────────────────────
        run_btn.click(
            _run, inputs=task_input,
            outputs=[agent_response, logs_out],
        )
        task_input.submit(
            _run, inputs=task_input,
            outputs=[agent_response, logs_out],
        )
        open_btn.click(_open_report, outputs=open_status)
        clear_btn.click(
            lambda: ("", "", ""),
            outputs=[task_input, agent_response, logs_out],
        )

    return demo


if __name__ == "__main__":
    print("\n🔍 VeriScope — News & Claim Verification")
    print(f"   Tavily MCP    : {'✓' if 'tavily_search' in _mcp_tools else '✗  set TAVILY_API_KEY'}")
    ig_ok = "monitor_hashtag" in _mcp_tools or (INSTA_AVAILABLE and os.getenv("INSTAGRAM_USERNAME"))
    print(f"   Instagram     : {'✓ (direct)' if ig_ok else '✗  set INSTAGRAM_USERNAME/PASSWORD'}")
    print(f"   gpt-image-1.5   : {'✓' if os.getenv('OPENAI_API_KEY') else '✗  set OPENAI_API_KEY'}")
    print(f"   PIL fallback  : {'✓' if PIL_AVAILABLE else '✗  pip install Pillow'}")
    print(f"   gTTS audio    : {'✓' if TTS_AVAILABLE else '✗  pip install gtts'}")
    #print(f"   Langfuse      : {'✓' if langfuse_handler else '✗  (optional)'}")
    print()
    build_ui().launch(inbrowser=True)
