"""The contact form on the About page.

A message is emailed to Matteo through Resend, like the live app's
(``app/app.py``), and nothing of it is kept here. Google reCAPTCHA stops
automatic spam; its script loads only when a visitor opens the form.

The keys come from the server's settings, never from this code. Without all
four of them the page offers the email address only.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, NamedTuple, Optional, Union

import requests  # type: ignore[import-untyped]
from flask import Blueprint, Response, jsonify, request

logger = logging.getLogger(__name__)

bp = Blueprint("contact", __name__)

TOPICS = (
    "General question",
    "Bug report",
    "Feature request",
    "Research / collaboration",
)
LONGEST = {"name": 80, "email": 254, "message": 5000}

RESEND_URL = "https://api.resend.com/emails"
#: Resend's shared sender delivers only to the Resend account's own address,
#: so ``contact_to`` must be that address.
SENDER = "Strideo contact <onboarding@resend.dev>"
RECAPTCHA_URL = "https://www.google.com/recaptcha/api/siteverify"

_EMAIL = re.compile(r"[^\s@<>,;]+@[^\s@<>,;]+\.[^\s@<>,;]+")


class Keys(NamedTuple):
    """The server settings the form needs, by the names they have there."""

    resend_api_key: str
    contact_to: str
    recaptcha_site_key: str
    recaptcha_secret_key: str


def keys() -> Optional[Keys]:
    """The form's keys, or None when any is missing: then there is no form."""
    found = Keys(*(os.environ.get(name, "").strip() for name in Keys._fields))
    return found if all(found) else None


@bp.post("/about/message")
def send_message() -> Union[Response, tuple[Response, int]]:
    """Check one message and pass it on."""
    request.max_content_length = 40_000
    sent = request.get_json(silent=True)
    sent = sent if isinstance(sent, dict) else {}
    configured = keys()
    if configured is None:
        return _problem("The form is not available. Use the email address.", 503)
    text = {key: _text(sent, key) for key in ("name", "email", "topic", "message")}
    problem = _wrong(text)
    if problem:
        return _problem(problem)
    if not _is_person(_text(sent, "token"), configured):
        return _problem('Tick "I\'m not a robot" and send again.')
    if not _email(text, configured):
        return _problem("The message was not sent. Use the email address.", 502)
    return jsonify()


def _problem(message: str, status: int = 400) -> tuple[Response, int]:
    return jsonify(problem=message), status


def _text(sent: dict[str, Any], key: str) -> str:
    value = sent.get(key)
    return value.strip() if isinstance(value, str) else ""


def _wrong(text: dict[str, str]) -> Optional[str]:
    """What the visitor has to correct, or None."""
    if not text["name"] or not text["message"]:
        return "Fill in your name, your email and a message."
    if not _EMAIL.fullmatch(text["email"]):
        return "Check your email address: the answer goes there."
    if text["topic"] not in TOPICS:
        return "Choose a topic."
    for key, longest in LONGEST.items():
        if len(text[key]) > longest:
            return f"Your {key} is over {longest} characters. Shorten it."
    return None


def _is_person(token: str, configured: Keys) -> bool:
    """Ask Google whether the box was really ticked."""
    if not token:
        return False
    try:
        answer = requests.post(
            RECAPTCHA_URL,
            data={"secret": configured.recaptcha_secret_key, "response": token},
            timeout=10,
        ).json()
    except (requests.RequestException, ValueError) as error:
        logger.error("reCAPTCHA gave no answer: %s", type(error).__name__)
        return False
    return isinstance(answer, dict) and answer.get("success") is True


def _email(text: dict[str, str], configured: Keys) -> bool:
    """Send it through Resend. Its reasons for a refusal go to the log only."""
    try:
        response = requests.post(
            RESEND_URL,
            json={
                "from": SENDER,
                "to": [configured.contact_to],
                "reply_to": text["email"],
                "subject": f"Strideo contact - {text['topic']}",
                "text": (
                    f"Name: {text['name']}\nEmail: {text['email']}\n"
                    f"Topic: {text['topic']}\n\n{text['message']}\n"
                ),
            },
            headers={"Authorization": f"Bearer {configured.resend_api_key}"},
            timeout=15,
        )
        answer = response.json()
    except (requests.RequestException, ValueError) as error:
        logger.error("contact message not sent: %s", type(error).__name__)
        return False
    answer = answer if isinstance(answer, dict) else {}
    if response.status_code == 200 and answer.get("id"):
        return True
    logger.error(
        "contact message refused: HTTP %s, %s",
        response.status_code,
        answer.get("message"),
    )
    return False
