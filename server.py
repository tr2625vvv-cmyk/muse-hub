#!/usr/bin/env python3
"""mcp-hub (deploy version): a small remote MCP server (Streamable HTTP).

Same four read/fetch tools as the local version:

  ask_claude       -> Anthropic API directly (key from ANTHROPIC_API_KEY)
  ask_gemini       -> Google Gemini API directly (key from GOOGLE_API_KEY)
  ask_chatgpt      -> OpenAI API directly (key from OPENAI_API_KEY)
  fetch_url_text   -> fetch a public web page, return readable text

Differences from the local version (~/workspace/mcp-hub/server.py):
  - No subprocess calls to the connector helper scripts; the three APIs
    are called directly over HTTPS using only the Python standard library.
  - API keys are read from environment variables only. They are never
    written to files, never logged, and never included in error text.
  - The only live routes are under /<HUB_SECRET_PATH>/: POST .../mcp (the
    MCP endpoint), GET .../letters/pending and POST .../replies (Muse's
    own letter-box polling endpoints, plain JSON, not MCP). The secret
    path itself acts as the password (see DEPLOY-PLAN.md): every other
    path returns 404. HUB_SECRET_PATH must be a long, unguessable random
    string.
  - Letter box (v1, in-memory): the MCP tools leave_letter_for_muse and
    read_muse_replies let Claude leave letters for Muse and read her
    replies. The ask_muse tool stores its prompt as a letter in the same
    box and returns Muse's newest not-yet-returned reply, if any.
    Letters and replies live in process memory only, so they are lost
    when the server restarts.
  - Listens on 0.0.0.0:$PORT (PORT is provided by the host, e.g. Render).

Environment variables:
  PORT              listen port (default 8765)
  HUB_SECRET_PATH   secret path segment, with or without leading "/"
                    (required; the server refuses to start without it)
  ANTHROPIC_API_KEY Anthropic API key (needed by ask_claude)
  OPENAI_API_KEY    OpenAI API key (needed by ask_chatgpt)
  GOOGLE_API_KEY    Google Gemini API key (needed by ask_gemini)
  ANTHROPIC_MODEL   optional model override (default claude-sonnet-5)
  OPENAI_MODEL      optional model override (default gpt-5.1)
  GOOGLE_MODEL      optional model override (default gemini-3.5-flash)

Start:  python3 server.py
"""

import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = int(os.environ.get("PORT", "8765"))

SECRET_PATH = (os.environ.get("HUB_SECRET_PATH") or "").strip().strip("/")
MCP_PATH = f"/{SECRET_PATH}/mcp" if SECRET_PATH else None
LETTERS_PATH = f"/{SECRET_PATH}/letters/pending" if SECRET_PATH else None
REPLIES_PATH = f"/{SECRET_PATH}/replies" if SECRET_PATH else None

API_TIMEOUT = 120
FETCH_TIMEOUT = 30
MAX_BODY_BYTES = 10_000_000
FETCH_MAX_CHARS = 8000
MAX_TOKENS = 2048

MODELS = {
    "anthropic": os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5"),
    "openai": os.environ.get("OPENAI_MODEL", "gpt-5.1"),
    "google": os.environ.get("GOOGLE_MODEL", "gemini-3.5-flash"),
}

KEY_ENV = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
}

PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
DEFAULT_PROTOCOL_VERSION = "2025-03-26"

TOOLS = [
    {
        "name": "ask_claude",
        "description": (
            "Ask Claude (Anthropic API, model claude-sonnet-5) a question and "
            "return its reply text. Single-turn: no conversation history is kept."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or instruction to send to Claude."}
            },
            "required": ["prompt"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
    {
        "name": "ask_gemini",
        "description": (
            "Ask Gemini (Google Gemini API, model gemini-3.5-flash) a question and "
            "return its reply text. Single-turn. If the Gemini API is unavailable, "
            "the error is returned as text."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or instruction to send to Gemini."}
            },
            "required": ["prompt"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
    {
        "name": "ask_chatgpt",
        "description": (
            "Ask ChatGPT (OpenAI API, model gpt-5.1) a question and return its "
            "reply text. Single-turn: no conversation history is kept."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or instruction to send to ChatGPT."}
            },
            "required": ["prompt"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
    {
        "name": "fetch_url_text",
        "description": (
            "Fetch a public web page and return its readable text (HTML stripped, "
            "trimmed). Intended for reading pages such as netkeiba race pages."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "The http(s) URL to fetch."}
            },
            "required": ["url"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": True},
    },
    {
        "name": "leave_letter_for_muse",
        "description": (
            "Leave a letter (message) for Muse in her letter box. The letter "
            "is stored on this server; Muse fetches pending letters herself "
            "and posts her reply with read access via read_muse_replies. "
            "Returns a confirmation with the letter id."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The letter text to leave for Muse."}
            },
            "required": ["text"],
        },
        "annotations": {"readOnlyHint": False, "openWorldHint": False},
    },
    {
        "name": "read_muse_replies",
        "description": (
            "Read the replies Muse has posted to the letter box (all stored "
            "replies, each with its id and timestamp)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "ask_muse",
        "description": (
            "Ask Muse a question via her letter box. The prompt is stored "
            "as a letter for Muse (same store as leave_letter_for_muse); "
            "she fetches letters herself and posts her reply to the letter "
            "box. If Muse has posted a reply that this tool has not "
            "returned yet, the newest such reply is included in the "
            "result; otherwise a confirmation is returned and her reply "
            "can be picked up later via read_muse_replies or a later "
            "ask_muse call."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "The question or instruction to send to Muse."}
            },
            "required": ["prompt"],
        },
        "annotations": {"readOnlyHint": False, "openWorldHint": False},
    },
]


def log(msg):
    print(f"[mcp-hub] {msg}", file=sys.stderr, flush=True)


# --------------------------------------------------------------------------
# Direct API calls (keys come from the environment; never logged)
# --------------------------------------------------------------------------

def _post_json(url, payload, headers):
    """POST JSON and return the parsed response dict. Raises on failure."""
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, method="POST")
    req.add_header("Content-Type", "application/json")
    for k, v in headers.items():
        req.add_header(k, v)
    with urllib.request.urlopen(req, timeout=API_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _api_error_text(provider, exc):
    """Error text that never includes the API key or request headers."""
    if isinstance(exc, urllib.error.HTTPError):
        detail = f"HTTP {exc.code}"
        try:
            data = json.loads(exc.read().decode("utf-8", errors="replace"))
            msg = None
            if isinstance(data, dict):
                err = data.get("error")
                if isinstance(err, dict):
                    msg = err.get("message")
                elif isinstance(err, str):
                    msg = err
            if msg:
                detail += f": {str(msg)[:300]}"
        except Exception:
            pass
        return f"Error: {provider} API call failed ({detail})."
    return f"Error: {provider} API call failed ({type(exc).__name__}: {exc})."


def ask_anthropic(prompt):
    key = os.environ.get(KEY_ENV["anthropic"])
    if not key:
        return (f"Error: {KEY_ENV['anthropic']} is not set on the server.", True)
    try:
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": MODELS["anthropic"],
                "max_tokens": MAX_TOKENS,
                "messages": [{"role": "user", "content": prompt}],
            },
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
        )
    except Exception as e:
        return (_api_error_text("anthropic", e), True)
    parts = [
        block.get("text", "")
        for block in data.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    ]
    text = "".join(parts).strip()
    return (text or "(empty reply from Claude)", bool(not text))


def ask_openai(prompt):
    key = os.environ.get(KEY_ENV["openai"])
    if not key:
        return (f"Error: {KEY_ENV['openai']} is not set on the server.", True)
    try:
        data = _post_json(
            "https://api.openai.com/v1/chat/completions",
            {
                "model": MODELS["openai"],
                "messages": [{"role": "user", "content": prompt}],
            },
            {"Authorization": f"Bearer {key}"},
        )
    except Exception as e:
        return (_api_error_text("openai", e), True)
    text = ""
    choices = data.get("choices") or []
    if choices:
        msg = choices[0].get("message") or {}
        text = (msg.get("content") or "").strip()
    return (text or "(empty reply from ChatGPT)", bool(not text))


def ask_google(prompt):
    key = os.environ.get(KEY_ENV["google"])
    if not key:
        return (f"Error: {KEY_ENV['google']} is not set on the server.", True)
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{MODELS['google']}:generateContent"
    )
    try:
        # Key goes in a header, not the URL, so it never lands in URL logs.
        data = _post_json(
            url,
            {"contents": [{"parts": [{"text": prompt}]}]},
            {"x-goog-api-key": key},
        )
    except Exception as e:
        return (_api_error_text("google", e), True)
    text = ""
    candidates = data.get("candidates") or []
    if candidates:
        content = candidates[0].get("content") or {}
        text = "".join(
            part.get("text", "")
            for part in content.get("parts", [])
            if isinstance(part, dict)
        ).strip()
    return (text or "(empty reply from Gemini)", bool(not text))


ASKERS = {
    "anthropic": ask_anthropic,
    "openai": ask_openai,
    "google": ask_google,
}


# --------------------------------------------------------------------------
# fetch_url_text (same behaviour as the local version)
# --------------------------------------------------------------------------

class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip_depth += 1
        if tag in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data):
        if self._skip_depth == 0:
            self.parts.append(data)


def fetch_url_text(url):
    if not re.match(r"^https?://", url or ""):
        return ("Error: url must start with http:// or https://", True)
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "Mozilla/5.0 (mcp-hub fetch_url_text)",
            "Accept": "text/html, text/plain",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=FETCH_TIMEOUT) as resp:
            raw = resp.read(2_000_000)
            ctype = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        return (f"Error: HTTP {e.code} fetching {url}", True)
    except Exception as e:  # DNS, timeout, TLS, ...
        return (f"Error: could not fetch {url}: {e}", True)

    charset = "utf-8"
    m = re.search(r"charset=([\w\-]+)", ctype)
    if m:
        charset = m.group(1)
    text = None
    for enc in (charset, "utf-8", "euc-jp", "shift_jis"):
        try:
            text = raw.decode(enc)
            break
        except (UnicodeDecodeError, LookupError):
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace")

    if "html" in ctype or text.lstrip().lower().startswith("<"):
        parser = _TextExtractor()
        try:
            parser.feed(text)
        except Exception:
            pass
        text = "".join(parser.parts)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    if len(text) > FETCH_MAX_CHARS:
        text = text[:FETCH_MAX_CHARS] + "\n...[truncated]"
    return (text or "(no readable text found on page)", False)


# --------------------------------------------------------------------------
# Letter box for Muse (v1: in-memory store, lost on server restart)
# --------------------------------------------------------------------------

LETTER_LOCK = threading.Lock()
LETTERS = []  # {"id": int, "timestamp": str, "text": str, "read_by_muse": bool}
REPLIES = []  # {"id": int, "timestamp": str, "text": str}
_counters = {"letter": 0, "reply": 0}


def _now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def store_letter(text):
    with LETTER_LOCK:
        _counters["letter"] += 1
        letter = {
            "id": _counters["letter"],
            "timestamp": _now_iso(),
            "text": text,
            "read_by_muse": False,
        }
        LETTERS.append(letter)
        return dict(letter)


def fetch_pending_letters():
    """Return letters Muse has not fetched yet; fetching marks them read."""
    with LETTER_LOCK:
        pending = []
        for letter in LETTERS:
            if not letter["read_by_muse"]:
                letter["read_by_muse"] = True
                pending.append(dict(letter))
        return pending


def store_reply(text):
    with LETTER_LOCK:
        _counters["reply"] += 1
        reply = {"id": _counters["reply"], "timestamp": _now_iso(), "text": text}
        REPLIES.append(reply)
        return dict(reply)


def all_replies():
    with LETTER_LOCK:
        return [dict(reply) for reply in REPLIES]


# Highest reply id already handed back by the ask_muse tool. read_muse_replies
# does not touch this: it always returns every stored reply.
_ask_muse_seen = {"reply_id": 0}


def store_letter_and_newest_unseen_reply(text):
    """Store a letter for Muse (ask_muse) and return (letter, reply), where
    reply is the newest stored reply from Muse that ask_muse has not
    returned yet, or None. Returning a reply marks it as seen by ask_muse."""
    letter = store_letter(text)
    with LETTER_LOCK:
        newest = None
        for reply in REPLIES:
            if reply["id"] > _ask_muse_seen["reply_id"]:
                newest = reply
        if newest is not None:
            _ask_muse_seen["reply_id"] = newest["id"]
            newest = dict(newest)
        return letter, newest


def call_tool(name, args):
    args = args or {}
    if name in ("ask_claude", "ask_gemini", "ask_chatgpt"):
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return ("Error: 'prompt' (non-empty string) is required.", True)
        provider = {"ask_claude": "anthropic", "ask_gemini": "google", "ask_chatgpt": "openai"}[name]
        return ASKERS[provider](prompt)
    if name == "fetch_url_text":
        url = args.get("url")
        if not isinstance(url, str) or not url.strip():
            return ("Error: 'url' (non-empty string) is required.", True)
        return fetch_url_text(url.strip())
    if name == "leave_letter_for_muse":
        text = args.get("text")
        if not isinstance(text, str) or not text.strip():
            return ("Error: 'text' (non-empty string) is required.", True)
        letter = store_letter(text.strip())
        return (
            f"Letter stored for Muse. Letter id: {letter['id']} "
            f"(received at {letter['timestamp']}).",
            False,
        )
    if name == "ask_muse":
        prompt = args.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return ("Error: 'prompt' (non-empty string) is required.", True)
        letter, reply = store_letter_and_newest_unseen_reply(prompt.strip())
        text = (
            f"Letter stored for Muse. Letter id: {letter['id']} "
            f"(received at {letter['timestamp']})."
        )
        if reply is not None:
            text += (
                f"\n\nNewest reply from Muse:\n"
                f"[{reply['id']}] {reply['timestamp']}\n{reply['text']}"
            )
        else:
            text += (
                " Muse's reply will come back through read_muse_replies "
                "or a later ask_muse call."
            )
        return (text, False)
    if name == "read_muse_replies":
        replies = all_replies()
        if not replies:
            return ("(no replies from Muse yet)", False)
        lines = [f"[{r['id']}] {r['timestamp']}\n{r['text']}" for r in replies]
        return ("\n\n".join(lines), False)
    return (f"Error: unknown tool '{name}'.", True)


# --------------------------------------------------------------------------
# JSON-RPC / MCP handling
# --------------------------------------------------------------------------

def handle_rpc(msg):
    """Return a JSON-RPC response dict, or None for notifications."""
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    if msg_id is None:  # notification, e.g. notifications/initialized
        return None

    def result(value):
        return {"jsonrpc": "2.0", "id": msg_id, "result": value}

    def error(code, message):
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        requested = params.get("protocolVersion")
        version = requested if requested in PROTOCOL_VERSIONS else DEFAULT_PROTOCOL_VERSION
        return result(
            {
                "protocolVersion": version,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "mcp-hub", "version": "0.2.0-deploy"},
            }
        )
    if method == "ping":
        return result({})
    if method == "tools/list":
        return result({"tools": TOOLS})
    if method == "tools/call":
        name = params.get("name", "")
        started = time.time()
        text, is_error = call_tool(name, params.get("arguments"))
        log(f"tools/call {name} -> {'error' if is_error else 'ok'} in {time.time() - started:.1f}s")
        return result(
            {
                "content": [{"type": "text", "text": text}],
                "isError": is_error,
            }
        )
    return error(-32601, f"Method not found: {method}")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # never log the secret path or query
        log(f"{self.address_string()} {self.command}")

    def send_error(self, code, message=None, explain=None):
        # A protocol-level error (unknown method, garbled request line, ...)
        # can mean the request stream is out of sync. Never keep such a
        # connection alive: leftover bytes would corrupt the next request.
        self.close_connection = True
        super().send_error(code, message, explain)

    def _read_body(self):
        """Read this request's body completely and return it as bytes.

        Handles Content-Length and chunked transfer encoding. Returns
        None when the body cannot be read cleanly; in that case the
        connection is marked for closing so a desynced stream is dropped
        instead of poisoning the next request on this connection.
        """
        try:
            te = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in te:
                chunks = []
                total = 0
                while True:
                    size_line = self.rfile.readline(65536)
                    if not size_line:
                        self.close_connection = True
                        return None
                    try:
                        size = int(size_line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        self.close_connection = True
                        return None
                    if size == 0:
                        # Trailer part: read lines up to the empty line.
                        while True:
                            trailer = self.rfile.readline(65536)
                            if trailer in (b"\r\n", b"\n", b""):
                                break
                        return b"".join(chunks)
                    total += size
                    if total > MAX_BODY_BYTES:
                        self.close_connection = True
                        return None
                    data = self.rfile.read(size)
                    if len(data) != size:
                        self.close_connection = True
                        return None
                    chunks.append(data)
                    if self.rfile.read(2) != b"\r\n":
                        self.close_connection = True
                        return None
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                return b""
            try:
                length = int(length_header)
            except ValueError:
                self.close_connection = True
                return None
            if length < 0 or length > MAX_BODY_BYTES:
                self.close_connection = True
                return None
            if length == 0:
                return b""
            data = self.rfile.read(length)
            if len(data) != length:
                self.close_connection = True
                return None
            return data
        except Exception:
            self.close_connection = True
            return None

    def _drain_body(self):
        """Read and discard the request body (for routes that ignore it).

        With HTTP/1.1 keep-alive, an unread body is parsed as the start
        of the next request and corrupts it, so every route must consume
        the body even when it does not use it.
        """
        return self._read_body() is not None

    def _send_json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _not_found(self):
        self._send_json(404, {"error": "not found"})

    def do_GET(self):
        self._drain_body()
        path = self.path.split("?", 1)[0]
        if LETTERS_PATH and path.rstrip("/") == LETTERS_PATH:
            # Muse's polling endpoint: pending letters as JSON. Fetching
            # marks them as read, so each letter is delivered once.
            letters = fetch_pending_letters()
            log(f"letters/pending -> {len(letters)} letter(s) fetched")
            self._send_json(200, {"letters": letters})
            return
        self._not_found()

    def do_DELETE(self):
        self._drain_body()
        self._not_found()

    def do_PUT(self):
        self._drain_body()
        self._not_found()

    def _handle_post_reply(self):
        """Muse's reply endpoint: POST a JSON body {"text": "..."}."""
        raw = self._read_body()
        if raw is None:
            self._send_json(400, {"error": "request body could not be read"})
            return
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send_json(400, {"error": "request body must be JSON"})
            return
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str) or not text.strip():
            self._send_json(400, {"error": "'text' (non-empty string) is required"})
            return
        reply = store_reply(text.strip())
        log(f"replies -> reply id {reply['id']} posted")
        self._send_json(200, {"ok": True, "reply": reply})

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if REPLIES_PATH and path.rstrip("/") == REPLIES_PATH:
            self._handle_post_reply()
            return
        if path.rstrip("/") != MCP_PATH:
            self._drain_body()
            self._not_found()
            return
        raw = self._read_body()
        if raw is None:
            self._send_json(
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )
            return
        try:
            payload = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            self._send_json(
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
            )
            return

        messages = payload if isinstance(payload, list) else [payload]
        responses = []
        for msg in messages:
            if isinstance(msg, dict):
                resp = handle_rpc(msg)
                if resp is not None:
                    responses.append(resp)
        if not responses:
            # Notifications only: acknowledge with 202 and no body.
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_json(200, responses if isinstance(payload, list) else responses[0])


def main():
    if not SECRET_PATH:
        log("ERROR: HUB_SECRET_PATH is not set. Refusing to start: "
            "the secret path is the only access control on this server.")
        sys.exit(1)
    if len(SECRET_PATH) < 16:
        log("WARNING: HUB_SECRET_PATH is short; use a long random value.")
    for provider, env_name in KEY_ENV.items():
        state = "set" if os.environ.get(env_name) else "NOT set"
        log(f"{env_name}: {state} (used by ask via {provider})")
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    log(f"listening on http://{HOST}:{PORT} (secret path configured, value not logged)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
