"""Small Korean helpers for on-screen text."""
from __future__ import annotations


def josa(word: str, with_final: str, without_final: str) -> str:
    """Attaches the particle that goes after a final consonant, or the one for no final consonant (for example 형과, 아버지와).

    If the word ends in a character that is not a Hangul syllable (letters, digits), it is treated as having no final consonant.
    """
    ch = word[-1] if word else ""
    has_final = "가" <= ch <= "힣" and (ord(ch) - 0xAC00) % 28 != 0
    return word + (with_final if has_final else without_final)
