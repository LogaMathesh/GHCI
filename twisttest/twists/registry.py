"""Twist name to twist object. To add a twist, write the class and list it here."""
from .base import Twist
from .controls import Casing, RenamePerson, Spacing
from .safe import ArabicDigits, DigitsAsWords, Typos

REGISTRY: dict[str, Twist] = {
    twist.name: twist
    for twist in (RenamePerson(), Spacing(), Casing(), Typos(), DigitsAsWords(), ArabicDigits())
}
