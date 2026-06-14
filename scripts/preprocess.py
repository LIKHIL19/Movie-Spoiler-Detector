import re


def normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_noise(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # Keep letters, numbers, spaces, and basic punctuation
    text = re.sub(r"[^a-z0-9\s.,!?']", " ", text)

    # Reduce repeated punctuation
    text = re.sub(r"[.]{2,}", ".", text)
    text = re.sub(r"[!]{2,}", "!", text)
    text = re.sub(r"[?]{2,}", "?", text)
    text = re.sub(r"[,]{2,}", ",", text)

    # Remove extra spaces again
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_text(text: str) -> str:
    text = normalize_text(text)
    text = remove_noise(text)
    return text


def word_count(text: str) -> int:
    if not isinstance(text, str):
        return 0
    return len(text.split())