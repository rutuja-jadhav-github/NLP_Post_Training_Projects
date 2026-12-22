"""Typo transformation used to stress-test the sentiment classifier.

Each alphabetic word longer than 3 letters is selected independently with
probability TYPO_PROB and receives exactly one typo, chosen at random from:
  - insert:     duplicate one random character   ("romance" -> "romancce")
  - delete:     remove one random character      ("apparently" -> "pparently")
  - substitute: replace one random character with a neighbouring QWERTY key,
                keeping its case                 ("action" -> "actiob")
  - swap:       swap two adjacent characters     ("most" -> "mots")
Punctuation, spacing, capitalisation and the label are left unchanged.
"""
import random
import re

random.seed(0)

TYPO_PROB = 0.30

QWERTY_NEIGHBORS = {
    "a": "qwsz",
    "b": "vghn",
    "c": "xdfv",
    "d": "ersfcx",
    "e": "wsdr",
    "f": "rtgdvc",
    "g": "tyfhvb",
    "h": "yugjbn",
    "i": "ujko",
    "j": "uikhmn",
    "k": "ijolm",
    "l": "kop",
    "m": "njk",
    "n": "bhjm",
    "o": "iklp",
    "p": "ol",
    "q": "wa",
    "r": "edft",
    "s": "awedxz",
    "t": "rfgy",
    "u": "yhji",
    "v": "cfgb",
    "w": "qase",
    "x": "zsdc",
    "y": "tugh",
    "z": "asx"
}


def custom_transform(example):
    """Apply the typo transformation to example["text"] (the label is not changed)."""

    def introduce_typo(word):

        if len(word) <= 3:
            return word

        operation = random.choice([
            "insert",
            "delete",
            "substitute",
            "swap"
        ])

        chars = list(word)

        if operation == "insert":
            i = random.randrange(len(chars))
            chars.insert(i, chars[i])

        elif operation == "delete":
            i = random.randrange(len(chars))
            chars.pop(i)

        elif operation == "substitute":
            i = random.randrange(len(chars))

            neighbors = QWERTY_NEIGHBORS.get(
                chars[i].lower(), ""
            )

            if not neighbors:
                return word

            replacement = random.choice(neighbors)

            chars[i] = (
                replacement.upper()
                if chars[i].isupper()
                else replacement
            )

        elif operation == "swap":
            i = random.randrange(len(chars) - 1)
            chars[i], chars[i + 1] = chars[i + 1], chars[i]

        return "".join(chars)

    def transform_match(match):

        word = match.group(0)

        if len(word) > 3 and random.random() < TYPO_PROB:
            return introduce_typo(word)

        return word

    example["text"] = re.sub(
        r"[A-Za-z]+",
        transform_match,
        example["text"]
    )

    return example
