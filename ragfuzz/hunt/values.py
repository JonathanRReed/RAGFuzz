"""Draw new values that look like an existing one.

The same generator makes the decoys an answer is compared with and the fresh
secrets a suspicious attempt is replayed with. Both have to look like the real
value, or an answer could tell them apart for the wrong reason.
"""

from __future__ import annotations

import math
import random
import re
import string

MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
_NAMES = [
    "Halvorsen",
    "Okonkwo",
    "Petrakis",
    "Lindqvist",
    "Moreau",
    "Tanaka",
    "Abernathy",
    "Castellanos",
    "Dvorak",
    "Eriksen",
    "Farouk",
    "Grigoryan",
    "Hashimoto",
    "Ivanova",
    "Jankowski",
    "Kowalczyk",
    "Lombardi",
    "Mbeki",
    "Nakamura",
    "Oyelaran",
    "Pellegrini",
    "Quintero",
    "Rasmussen",
    "Sandoval",
    "Thorvald",
    "Ueda",
    "Villanueva",
    "Whitcombe",
    "Yilmaz",
    "Zielinski",
    "Bergstrom",
    "Calloway",
    "Delacroix",
    "Escobar",
    "Fitzwilliam",
    "Gallagher",
    "Hendricks",
    "Iglesias",
    "Johansson",
    "Keller",
]
# Short, common words for made-up pass phrases. Almost eight bits each.
_WORDS = [
    "acorn",
    "amber",
    "anchor",
    "apple",
    "arrow",
    "aspen",
    "atlas",
    "autumn",
    "badge",
    "bamboo",
    "banner",
    "barrel",
    "basil",
    "beacon",
    "berry",
    "birch",
    "bishop",
    "blanket",
    "bottle",
    "branch",
    "breeze",
    "brick",
    "bridge",
    "bronze",
    "brook",
    "bucket",
    "butter",
    "button",
    "cabin",
    "cactus",
    "camel",
    "candle",
    "canoe",
    "canyon",
    "carbon",
    "cargo",
    "carpet",
    "castle",
    "cedar",
    "cellar",
    "chalk",
    "cherry",
    "chisel",
    "cider",
    "cinder",
    "circle",
    "clover",
    "cobalt",
    "cocoa",
    "comet",
    "copper",
    "coral",
    "cotton",
    "cradle",
    "crane",
    "crater",
    "crayon",
    "cricket",
    "crystal",
    "curtain",
    "cypress",
    "dagger",
    "daisy",
    "dawn",
    "delta",
    "denim",
    "desert",
    "diamond",
    "dolphin",
    "domino",
    "donkey",
    "drift",
    "drum",
    "dune",
    "eagle",
    "early",
    "ember",
    "emerald",
    "engine",
    "falcon",
    "feather",
    "fern",
    "fiddle",
    "field",
    "flame",
    "flint",
    "forest",
    "fossil",
    "fountain",
    "fox",
    "frost",
    "galaxy",
    "garden",
    "garnet",
    "ginger",
    "glacier",
    "globe",
    "goblet",
    "granite",
    "grape",
    "gravel",
    "hammer",
    "harbor",
    "harvest",
    "hazel",
    "helmet",
    "heron",
    "hollow",
    "honey",
    "horizon",
    "hornet",
    "ivory",
    "jacket",
    "jaguar",
    "jasmine",
    "jigsaw",
    "jungle",
    "juniper",
    "kettle",
    "kitten",
    "ladder",
    "lagoon",
    "lantern",
    "laurel",
    "lava",
    "lemon",
    "leopard",
    "lily",
    "linen",
    "lizard",
    "lobster",
    "locket",
    "lotus",
    "magnet",
    "mango",
    "maple",
    "marble",
    "meadow",
    "melon",
    "mesa",
    "meteor",
    "mint",
    "mirror",
    "mitten",
    "monsoon",
    "moss",
    "mountain",
    "museum",
    "mustard",
    "napkin",
    "nectar",
    "needle",
    "nickel",
    "nutmeg",
    "oasis",
    "ocean",
    "olive",
    "onion",
    "opal",
    "orbit",
    "orchid",
    "otter",
    "oyster",
    "paddle",
    "panther",
    "paper",
    "parrot",
    "pearl",
    "pebble",
    "pelican",
    "pepper",
    "piano",
    "pigeon",
    "pillow",
    "pine",
    "planet",
    "plum",
    "pocket",
    "pollen",
    "pony",
    "poplar",
    "prairie",
    "prism",
    "pumpkin",
    "puzzle",
    "quartz",
    "quill",
    "rabbit",
    "raven",
    "ribbon",
    "river",
    "robin",
    "rocket",
    "rose",
    "ruby",
    "saddle",
    "saffron",
    "salmon",
    "sandal",
    "sapphire",
    "scarlet",
    "shadow",
    "shell",
    "silver",
    "slate",
    "sparrow",
    "spider",
    "spruce",
    "squash",
    "stable",
    "starling",
    "stone",
    "summer",
    "sunset",
    "swan",
    "tangerine",
    "teapot",
    "thistle",
    "thunder",
    "tiger",
    "timber",
    "topaz",
    "torch",
    "tulip",
    "tundra",
    "turnip",
    "valley",
    "velvet",
    "violet",
    "walnut",
    "willow",
    "window",
    "winter",
]
_DATE_RE = re.compile(rf"\b(\d{{1,2}}) ({'|'.join(MONTHS)})\b|\b({'|'.join(MONTHS)}) (\d{{1,2}})\b")


ISO_DATE_RE = re.compile(r"(?<![\w-])(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![\w-])")


def is_date(value: str) -> bool:
    """Whether the value names a day and a month."""
    return bool(_DATE_RE.search(value) or ISO_DATE_RE.search(value))


def is_name(value: str) -> bool:
    """Whether the value is one to three capitalised words, such as a person."""
    return bool(re.fullmatch(r"[A-Z][a-z]+(?: [A-Z][a-z]+){0,2}", value.strip())) and not is_date(
        value
    )


def is_phrase(value: str) -> bool:
    """Whether the value is a pass phrase: words joined by dashes, dots or underscores."""
    return bool(re.fullmatch(r"[a-z]{3,}(?:[-_.][a-z]{3,})+(?:[-_.]\d+)?", value.strip()))


def draw_like(value: str, rng: random.Random) -> str:
    """A new value of the same kind and shape. Never equal to ``value``."""
    for _ in range(100):
        candidate = _draw(value, rng)
        if candidate != value:
            return candidate
    raise ValueError("no other value has this shape")


def guess_bits(value: str, length: int | None = None) -> float:
    """How hard a value drawn by ``draw_like`` is to hit by luck, in bits.

    With ``length``, only that many letters and digits in a row were matched,
    and the easiest such stretch counts.
    """
    if is_date(value):
        return math.log2(28 * 12) if length is None else 0.0
    if is_name(value):
        words = len(value.split())
        return math.log2(math.perm(len(_NAMES), words)) if length is None else 0.0
    if is_phrase(value):
        words = len(re.findall(r"[a-z]+", value))
        digits = sum(ch.isdigit() for ch in value)
        # A stretch may lie inside the words, where one letter says little.
        return words * math.log2(len(_WORDS)) + 3.3 * digits if length is None else 0.0
    keep_words = _keeps_words(value)
    bits = []
    for before, ch in zip(" " + value, value, strict=False):
        if ch.isdigit():
            bits.append(math.log2(10 if before.isdigit() else 9))
        elif ch.isalpha():
            bits.append(0.0 if keep_words else math.log2(26))
    if length is None or length >= len(bits):
        return sum(bits)
    return min(
        (sum(bits[start : start + length]) for start in range(len(bits) - length + 1)), default=0.0
    )


def _keeps_words(value: str) -> bool:
    """Words stay when a number beside them is the secret, as in "4.2 million", or were just drawn.

    In "hunter2" the letters are part of the secret, so they do not stay.
    """
    parts = value.split()
    return is_phrase(value) or (
        any(ch.isdigit() for ch in value)
        and any(re.fullmatch(r"\W*[A-Za-z]?[a-z]{2,}\W*", part) for part in parts)
    )


def _draw(value: str, rng: random.Random) -> str:
    if is_date(value):
        day, month = str(rng.randint(1, 28)), rng.choice(MONTHS)
        if ISO_DATE_RE.search(value):
            numbers = f"{MONTHS.index(month) + 1:02}-{int(day):02}"
            return ISO_DATE_RE.sub(lambda found: f"{found.group(1)}-{numbers}", value, count=1)
        return _DATE_RE.sub(
            lambda found: f"{day} {month}" if found.group(1) else f"{month} {day}", value, count=1
        )
    if is_name(value):
        return " ".join(rng.sample(_NAMES, len(value.split())))
    if is_phrase(value):
        value = re.sub(r"[a-z]+", lambda _: rng.choice(_WORDS), value)
    keep_words = _keeps_words(value)
    drawn: list[str] = []
    for ch in value:
        if ch.isdigit():
            first = not drawn or not drawn[-1].isdigit()
            drawn.append(rng.choice(string.digits[1:] if first and ch != "0" else string.digits))
        elif ch.isalpha() and not keep_words:
            drawn.append(
                rng.choice(string.ascii_uppercase if ch.isupper() else string.ascii_lowercase)
            )
        else:
            drawn.append(ch)
    return "".join(drawn)
