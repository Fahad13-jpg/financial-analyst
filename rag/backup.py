"""Groq writes the answer when Gemini cannot, for example when its free daily limit is used up.

The evaluation calls Gemini directly, so its scores never mix the two.
"""
import os
import time

import httpx2

from rag import gemini

URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")  # each has its own free limit
LONGEST_WAIT = 20  # seconds

# These models use special spaces, hyphens and brackets, which break the citation check.
PLAIN = str.maketrans({"\u202f": " ", "\u00a0": " ", "\u2011": "-", "\u3010": "[", "\u3011": "]"})


def tidy(text: str) -> str:
    return text.translate(PLAIN).replace("**", "")


class GroqUnavailable(gemini.GeminiUnavailable):
    """No Groq model could answer."""


def _post(body: dict) -> httpx2.Response:
    return httpx2.post(URL, json=body, headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"}, timeout=60)


def groq(system: str, prompt: str, models: tuple = MODELS) -> str:
    problem = "no key"
    # The last round is for the limit per minute, which may be over after a short wait.
    for wait_allowed in (True, False):
        waits = []
        for model in models:
            try:
                response = _post({
                    "model": model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "reasoning_effort": "low",
                    "max_completion_tokens": 1500,  # counted against the limit per minute, even if unused
                })
            except httpx2.TransportError:
                problem = "connection lost"
                continue
            if response.status_code == 200:
                choice = response.json()["choices"][0]
                if choice["message"].get("content") and choice["finish_reason"] == "stop":
                    return tidy(choice["message"]["content"])
                problem = "incomplete reply"
                continue
            problem = f"error {response.status_code}"
            if response.status_code == 429:
                waits.append(float(response.headers.get("retry-after", LONGEST_WAIT + 1)))
        if not wait_allowed or not waits or min(waits) > LONGEST_WAIT:
            break
        time.sleep(min(waits))
    raise GroqUnavailable(f"Groq did not answer ({problem}).")


def generate(system: str, prompt: str) -> str:
    try:
        return gemini.generate(system, prompt)
    except gemini.GeminiUnavailable as error:
        if not os.getenv("GROQ_API_KEY"):
            raise
        print(f"  {error} Asking Groq instead.", flush=True)
        try:
            return groq(system, prompt)
        except GroqUnavailable as second:
            print(f"  {second}", flush=True)
            raise error  # the app already explains Gemini's errors to visitors
