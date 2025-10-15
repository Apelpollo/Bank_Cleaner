

import ollama
from app.config import settings

def clean_text_with_ollama(text: str):
    """
    Limpia texto financiero usando Ollama.
    """
    try:
        response = ollama.generate(
            model=settings.OLLAMA_MODEL,
            prompt=f"Limpia y normaliza este texto financiero, devuelve solo el texto limpio sin explicaciones: {text}"
        )
        cleaned = response.get('response', text).strip()
        return cleaned if cleaned else text
    except Exception as e:
        print(f"⚠️ Error en Ollama: {e}")
        return text  # Devolver texto original si falla
