"""Minimal Telegram Bot API client (free). Token and chat come from the environment only:
TELEGRAM_BOT_TOKEN (a bot separate from Naman's) and TELEGRAM_CHAT_ID (the owner's chat). Nothing is sent
when the token is missing; the caller gets False and the text is printed instead."""

from __future__ import annotations

import json
import os
import time

import requests

API = "https://api.telegram.org/bot{token}/{method}"
MAX_LEN = 4000


def _token() -> str | None:
    return os.environ.get("TELEGRAM_BOT_TOKEN") or None


def owner_chat() -> str | None:
    return os.environ.get("TELEGRAM_CHAT_ID") or None


def call(method: str, payload: dict, tries: int = 4) -> dict | None:
    tok = _token()
    if not tok:
        return None
    last = None
    for i in range(tries):
        try:
            r = requests.post(API.format(token=tok, method=method), json=payload, timeout=30)
            if r.status_code == 429:  # rate limited: wait as told
                time.sleep(float(r.json().get("parameters", {}).get("retry_after", 2 ** i)))
                continue
            r.raise_for_status()
            return r.json()
        except requests.RequestException as e:
            last = e
            time.sleep(2 ** i)
    print(f"[telegram] {method} failed after {tries} tries: {last}")
    return None


def send(text: str, chat_id: str | None = None, buttons: list[list[dict]] | None = None) -> bool:
    chat = chat_id or owner_chat()
    if not (_token() and chat):
        print("[telegram not configured] " + text)
        return False
    ok = True
    parts = [text[i:i + MAX_LEN] for i in range(0, len(text), MAX_LEN)] or [""]
    for j, part in enumerate(parts):
        payload = {"chat_id": chat, "text": part, "disable_web_page_preview": True}
        if buttons and j == len(parts) - 1:
            payload["reply_markup"] = {"inline_keyboard": buttons}
        ok = bool(call("sendMessage", payload)) and ok
    return ok


def updates(offset: int | None) -> list[dict]:
    r = call("getUpdates", {"offset": offset, "timeout": 0, "allowed_updates": ["message", "callback_query"]})
    return (r or {}).get("result", [])


def answer_callback(cb_id: str, text: str) -> None:
    call("answerCallbackQuery", {"callback_query_id": cb_id, "text": text[:180]})


def dumps(x) -> str:
    return json.dumps(x, default=str)
