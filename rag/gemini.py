"""The only file that talks to Gemini, which writes and grades the answers."""
import os
import threading
import time

import httpx2  # the HTTP library google-genai uses
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

CHAT_MODEL = "gemini-3.5-flash-lite"  # writes answers: fast
JUDGE_MODEL = "gemini-3.8-flash"  # grades answers: slower, but stronger
TIMEOUT = 90_000  # milliseconds

_client = None
_client_lock = threading.Lock()


class GeminiUnavailable(RuntimeError):
    """Gemini could not be used, even after trying again."""


class DailyLimitReached(GeminiUnavailable):
    """The free quota for today is used up, so waiting a few seconds cannot help."""


def client() -> genai.Client:
    global _client
    with _client_lock:  # two clients made at once would close each other's connection
        if _client is None:
            load_dotenv()
            key = os.getenv("GEMINI_API_KEY")
            if not key:
                raise GeminiUnavailable("No GEMINI_API_KEY found. Copy .env.example to .env and add your free key.")
            _client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=TIMEOUT))
    return _client


def _retry(call, attempts: int = 5):
    """Try again after short waits when Gemini is busy or the connection drops."""
    for attempt in range(attempts):
        try:
            return call()
        except errors.APIError as error:
            if error.code == 429 and "PerDay" in str(error):
                raise DailyLimitReached("Free daily Gemini limit reached. Try again tomorrow.") from error
            if error.code != 429 and error.code < 500:
                raise GeminiUnavailable(f"Gemini refused the request ({error.code}).") from error
            problem, cause = f"error {error.code}", error
        except httpx2.TransportError as error:
            problem, cause = "connection lost", error
        if attempt == attempts - 1:
            raise GeminiUnavailable(f"Gemini did not respond ({problem}).") from cause
        wait = 4 * 2**attempt
        print(f"  Gemini: {problem}; retrying in {wait}s", flush=True)
        time.sleep(wait)


def generate(system: str, prompt: str, model: str = CHAT_MODEL) -> str:
    response = _retry(lambda: client().models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=system),
    ))
    return response.text or ""
