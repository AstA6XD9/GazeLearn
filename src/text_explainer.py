"""Module d'explication du texte."""
import os
from pathlib import Path


def _load_env():
    """Charge .env a la racine du projet (GROQ_API_KEY ou GROQ_APLKEY)."""
    root = Path(__file__).resolve().parent.parent
    env_file = root / ".env"
    if not env_file.exists():
        return
    with open(env_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                key, value = key.strip(), value.strip().strip('"').strip("'")
                if key:
                    os.environ[key] = value


class TextExplainer:
    def __init__(self):
        _load_env()
        api_key = os.getenv("GROQ_API_KEY") or os.getenv("GROQ_APLKEY")
        if api_key:
            from groq import Groq
            self.client = Groq(api_key=api_key)
        else:
            self.client = None
            print("Info: GROQ_API_KEY non definie. Mettez GROQ_API_KEY=ta_cle dans le fichier .env a la racine du projet.")
        self.model = "llama-3.1-8b-instant"

    def explain(self, paragraph):
        if self.client is None:
            return "Explication desactivee. Ajoutez GROQ_API_KEY=ta_cle dans le fichier .env (voir .env.example)."
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": "Tu es un assistant qui explique des textes difficiles en termes simples et clairs."},
                {"role": "user", "content": paragraph},
            ],
        )
        return response.choices[0].message.content
