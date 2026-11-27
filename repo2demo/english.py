"""Small helpers that turn code facts into natural spoken English (used when no LLM is available)."""
from __future__ import annotations

import posixpath
import re

IMPERATIVE_VERBS = set("""
return create build get set add run start load parse render handle compute make check convert generate read write
send fetch update delete remove initialize init register resolve validate format encode decode process execute call
apply find open close save store mark insert list wait emit merge split filter map sort wrap draw play stop show print
log connect serve extract pick choose select compile transform normalize analyze analyse scan walk collect count track
notify schedule dispatch route match compare sync upload download install configure setup prepare ensure raise throw
yield produce describe define declare turn point pull push trim clean manage provide expose implement wire bootstrap
launch spawn watch restart reload listen accept reject retry cache invoke trigger evaluate measure test verify assert
represent hold keep contain wrap mount attach detach bind unbind lookup look iterate loop stream pipe flush encode
stringify serialize deserialize escape unescape sanitize respond redirect append prepend attach clear reset copy clone
determine detect infer guess join concat await subscribe unsubscribe publish enqueue dequeue authenticate authorize
""".split())


def _verbish(word: str) -> bool:
    w = word.lower()
    return w in IMPERATIVE_VERBS or w.endswith(("ify", "ize", "ise")) or (w.endswith("ate") and len(w) > 5)
ARTICLES = {"a", "an", "the", "this", "that", "these", "those", "its", "their", "our", "your", "all", "each", "every"}


def third_person(verb: str) -> str:
    v = verb.lower()
    if v in {"be"}:
        return "is"
    if v == "have":
        return "has"
    if v.endswith(("s", "sh", "ch", "x", "z", "o")):
        return v + "es"
    if v.endswith("y") and len(v) > 1 and v[-2] not in "aeiou":
        return v[:-1] + "ies"
    return v + "s"


def describe_action(doc: str) -> str:
    """'Insert a new task and return it.' -> 'inserts a new task and returns it'."""
    doc = doc.strip().rstrip(".").strip()
    if not doc:
        return ""
    words = doc.split()
    if len(words) > 2 and words[0].lower() in {"this", "it"} and words[1].lower() in {"is", "will", "returns", "creates", "handles", "can"}:
        words = words[1:]
        return lower_first(" ".join(words))
    first = words[0].lower()
    if _verbish(first):
        words[0] = third_person(first)
        for i in range(1, len(words) - 1):
            if words[i].lower() in {"and", "then", "or"} and words[i + 1].lower() in IMPERATIVE_VERBS:
                words[i + 1] = third_person(words[i + 1])
        return " ".join(words)
    if first.endswith("s") and first[:-1] in IMPERATIVE_VERBS | {"handle", "manage", "define", "provide"} or \
            (first.endswith("es") and first[:-2] in IMPERATIVE_VERBS) or \
            (first.endswith("ies") and first[:-3] + "y" in IMPERATIVE_VERBS):
        return lower_first(doc)
    phrase = lower_first(doc)
    if first in {"a", "an", "the"}:
        return "is " + phrase
    if first in ARTICLES or not first.isalpha():
        return "provides " + phrase
    if any(w.lower().endswith("s") and not w.lower().endswith(("ss", "us", "is")) for w in words[:2]):
        return "provides " + phrase
    return f"is {article(phrase)} {phrase}"


def lower_first(s: str) -> str:
    if not s:
        return s
    w = s.split(" ", 1)[0]
    if w.isupper() and len(w) > 1:  # acronym
        return s
    if any(c.isupper() for c in w[1:]):  # CamelCase identifier
        return s
    return s[0].lower() + s[1:]


def article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def intro_sentence(name: str, tagline: str) -> str:
    """Make a natural opening line out of a tagline."""
    t = tagline.strip().rstrip(".!").strip()
    display = name
    if not t:
        return f"This is {display}."
    words = t.split()
    first = words[0].lower()
    if t.lower().startswith(name.lower()):
        return t + "."
    if first in {"a", "an", "the"}:
        return f"{display} is {lower_first(t)}."
    if first in IMPERATIVE_VERBS or first in {"point", "turn", "use", "give", "let", "help", "bring"}:
        return f"{display} lets you {lower_first(t)}."
    if re.search(r"\b(is|are|provides|lets|helps|makes)\b", t):
        return f"{display}: {t}."
    return f"{display} is {article(t)} {lower_first(t)}."


def spoken_file(path: str) -> str:
    return posixpath.basename(path)


def join_list(items: list[str], conj: str = "and") -> str:
    items = [i for i in items if i]
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + f", {conj} " + items[-1] if len(items) > 2 else f"{items[0]} {conj} {items[1]}"


def round_number(n: int) -> str:
    if n >= 1_000_000:
        return f"about {n / 1_000_000:.1f} million".replace(".0 ", " ")
    if n >= 10_000:
        return f"about {round(n / 1000):,} thousand"
    if n >= 1000:
        v = f"{n / 1000:.1f}".rstrip("0").rstrip(".")
        return f"about {v} thousand"
    return f"{n}"


def sequence(steps: list[str]) -> str:
    """'First, … Then, … Finally, …'"""
    steps = [s.strip().rstrip(".") for s in steps if s.strip()]
    if not steps:
        return ""
    if len(steps) == 1:
        return steps[0] + "."
    markers = ["First", "Then", "Next", "After that", "Then"]
    out = []
    for i, s in enumerate(steps):
        m = "Finally" if i == len(steps) - 1 else markers[min(i, len(markers) - 1)]
        out.append(f"{m}, {lower_first(s)}.")
    return " ".join(out)
