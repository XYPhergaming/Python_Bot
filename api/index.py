import os
import re
import logging
from typing import Optional, Dict, List, Any

import httpx
from fastapi import FastAPI, HTTPException, Header, Depends
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration (all values come from Vercel Environment Variables)
# ---------------------------------------------------------------------------
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
WEBHOOK_SECRET = os.environ.get("WEBHOOK_SECRET", "")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "openrouter/free")

TELEGRAM_API_BASE = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"

chat_history: Dict[int, List[Dict[str, str]]] = {}
MAX_HISTORY = 6

app = FastAPI(title="Telegram OpenRouter Bot", redirect_slashes=False)
logger = logging.getLogger("uvicorn.error")

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class TelegramUser(BaseModel):
    id: int
    is_bot: bool
    first_name: Optional[str] = None
    username: Optional[str] = None

class TelegramChat(BaseModel):
    id: int
    type: str

class TelegramMessage(BaseModel):
    message_id: int
    from_user: Optional[TelegramUser] = None
    chat: TelegramChat
    date: int
    text: Optional[str] = None

class TelegramUpdate(BaseModel):
    update_id: int
    message: Optional[TelegramMessage] = None

# ---------------------------------------------------------------------------
# Webhook secret validation
# ---------------------------------------------------------------------------
async def verify_webhook_secret(
    x_telegram_bot_api_secret_token: Optional[str] = Header(
        None, alias="X-Telegram-Bot-Api-Secret-Token"
    )
):
    if not WEBHOOK_SECRET:
        return
    if x_telegram_bot_api_secret_token != WEBHOOK_SECRET:
        raise HTTPException(status_code=401, detail="Invalid secret token")

# ---------------------------------------------------------------------------
# Safe MarkdownV2 escape (never fails on None or non-str)
# ---------------------------------------------------------------------------
def escape_markdown_v2(text: Any) -> str:
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    escape_chars = r"_*[]()~`>#+-=|{}.!"
    return re.sub(f"([{re.escape(escape_chars)}])", r"\\\1", text)

# ---------------------------------------------------------------------------
# Telegram helpers
# ---------------------------------------------------------------------------
async def send_telegram_message(
    chat_id: int,
    text: Optional[str],
    parse_mode: str = "MarkdownV2",
) -> bool:
    if not isinstance(text, str) or not text:
        text = "(empty response)"
    chunks = [text[i : i + 4000] for i in range(0, len(text), 4000)]
    async with httpx.AsyncClient(timeout=10.0) as client:
        for chunk in chunks:
            payload = {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": parse_mode,
                "disable_web_page_preview": True,
            }
            try:
                resp = await client.post(
                    f"{TELEGRAM_API_BASE}/sendMessage", json=payload
                )
                if resp.status_code == 200:
                    continue
                if resp.status_code == 400 and "can't parse entities" in resp.text:
                    logger.warning("MarkdownV2 parse failed, falling back to plain text.")
                    payload.pop("parse_mode", None)
                    await client.post(
                        f"{TELEGRAM_API_BASE}/sendMessage", json=payload
                    )
                else:
                    logger.error(f"Telegram sendMessage error: {resp.text}")
            except httpx.RequestError as e:
                logger.error(f"Network error sending message: {e}")
    return True

async def send_typing_action(chat_id: int):
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            await client.post(
                f"{TELEGRAM_API_BASE}/sendChatAction",
                json={"chat_id": chat_id, "action": "typing"},
            )
    except Exception as e:
        logger.warning(f"Failed to send typing action: {e}")

# ---------------------------------------------------------------------------
# OpenRouter call
# ---------------------------------------------------------------------------
async def call_openrouter(
    messages: List[Dict[str, str]], model: str
) -> Dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://vercel.app",
        "X-Title": "Telegram Bot",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.7,
        "max_tokens": 1024,
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            resp = await client.post(OPENROUTER_URL, headers=headers, json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.TimeoutException:
            raise Exception("The AI service timed out. Please try again.")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                raise Exception("Rate limit reached. Please wait and try again.")
            elif e.response.status_code == 401:
                raise Exception("AI service authentication failed.")
            else:
                raise Exception(f"AI service error (HTTP {e.response.status_code}).")
        except httpx.RequestError:
            raise Exception("Network error connecting to the AI service.")

# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------
async def handle_start(chat_id: int, user_name: Optional[str]):
    safe_name = user_name if isinstance(user_name, str) and user_name else "friend"
    text = (
        f"Hello, *{escape_markdown_v2(safe_name)}*!\n\n"
        "I am an AI assistant powered by OpenRouter. You can:\n"
        "- Send any message to chat with me.\n"
        "- Use /clear to reset our conversation.\n"
        "- Use /model to see the active AI model.\n\n"
        "What would you like to talk about?"
    )
    await send_telegram_message(chat_id, text, parse_mode="MarkdownV2")

async def handle_clear(chat_id: int):
    chat_history.pop(chat_id, None)
    await send_telegram_message(
        chat_id,
        "*Conversation history cleared.*\nYou can start a new topic.",
        parse_mode="MarkdownV2",
    )

async def handle_model(chat_id: int):
    model_display = escape_markdown_v2(OPENROUTER_MODEL)
    text = f"*Active model:*\n`{model_display}`"
    await send_telegram_message(chat_id, text, parse_mode="MarkdownV2")

# ---------------------------------------------------------------------------
# Main message processor
# ---------------------------------------------------------------------------
async def process_message(update: TelegramUpdate):
    message = update.message
    if not message or not isinstance(message.text, str) or not message.text:
        return

    chat_id = message.chat.id
    user = message.from_user
    user_name = user.first_name if user and user.first_name else "friend"
    text = message.text.strip()

    if text.startswith("/start"):
        await handle_start(chat_id, user_name)
        return
    if text.startswith("/clear"):
        await handle_clear(chat_id)
        return
    if text.startswith("/model"):
        await handle_model(chat_id)
        return

    await send_typing_action(chat_id)

    history = chat_history.get(chat_id, [])
    if not history:
        history = [
            {
                "role": "system",
                "content": (
                    "You are a helpful, friendly, and concise AI assistant. "
                    "Reply in plain text without markdown formatting."
                ),
            }
        ]
    history.append({"role": "user", "content": text})
    if len(history) > MAX_HISTORY + 1:
        system_msg = history[0]
        recent = history[-(MAX_HISTORY):]
        history = [system_msg] + recent

    try:
        response_json = await call_openrouter(history, OPENROUTER_MODEL)

        # Defensive parsing: OpenRouter sometimes returns choices=None
        # or message.content=None. Never crash on these.
        choices = response_json.get("choices") if isinstance(response_json, dict) else None
        if not choices or not isinstance(choices, list):
            raise Exception("AI returned an empty response. Please try again.")

        first = choices[0] if isinstance(choices[0], dict) else {}
        msg_obj = first.get("message") if isinstance(first.get("message"), dict) else {}
        ai_reply = msg_obj.get("content")

        if not isinstance(ai_reply, str) or not ai_reply.strip():
            raise Exception("AI returned no text content. Please try again.")

        history.append({"role": "assistant", "content": ai_reply})
        chat_history[chat_id] = history

        escaped_reply = escape_markdown_v2(ai_reply)
        await send_telegram_message(chat_id, escaped_reply, parse_mode="MarkdownV2")

    except Exception as e:
        logger.error(f"OpenRouter error for chat {chat_id}: {e}")
        await send_telegram_message(
            chat_id,
            f"Error: {escape_markdown_v2(str(e))}",
            parse_mode="MarkdownV2",
        )

# ---------------------------------------------------------------------------
# Webhook endpoint (both paths registered to survive Vercel slash handling)
# ---------------------------------------------------------------------------
@app.post("/api/webhook")
@app.post("/api/webhook/")
async def telegram_webhook(
    update: TelegramUpdate,
    _=Depends(verify_webhook_secret),
):
    await process_message(update)
    return JSONResponse(content={"ok": True})

# Root health check
@app.get("/")
async def health():
    return {"status": "ok", "model": OPENROUTER_MODEL}
