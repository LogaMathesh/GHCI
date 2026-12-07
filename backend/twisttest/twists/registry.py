"""Twist name to twist object. To add a twist, write the class and list it here."""
from pathlib import Path

from .base import Twist
from .controls import Casing, RenamePerson, Spacing
from .llm import DEFAULT_REPLIES, STYLES, LlmTwist
from .safe import ArabicDigits, DigitsAsWords, Typos


def build_registry(replies_path: Path = DEFAULT_REPLIES) -> dict[str, Twist]:
    """Rule-based twists, plus one `llm_<style>` twist reading `replies_path`."""
    twists = [RenamePerson(), Spacing(), Casing(), Typos(), DigitsAsWords(), ArabicDigits()]
    twists += [LlmTwist(style, replies_path) for style in STYLES]
    return {twist.name: twist for twist in twists}


REGISTRY = build_registry()
