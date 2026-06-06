import re
from collections import Counter


TRANSLATION_TABLE = str.maketrans(
    {
        "％": "%",
        "．": ".",
        "。": ".",
        "／": "/",
        "＿": "_",
        "，": "",
        ",": "",
        " ": "",
        "\t": "",
        "\n": "",
        "\r": "",
    }
)

ANSWER_RE = re.compile(r"-?\d+_\d+/\d+%?|-?\d+/\d+%?|-?\d+(?:\.\d+)?%?")


def canonicalize_number(token):
    suffix = "%" if token.endswith("%") else ""
    core = token[:-1] if suffix else token
    if "/" in core:
        return core + suffix

    negative = core.startswith("-")
    body = core[1:] if negative else core
    if "." in body:
        whole, fraction = body.split(".", 1)
        whole = str(int(whole)) if whole else "0"
        fraction = fraction.rstrip("0")
        body = whole if not fraction else f"{whole}.{fraction}"
    elif body.isdigit():
        body = str(int(body))

    if negative and body != "0":
        body = f"-{body}"
    return body + suffix


def normalize_answer(text):
    if text is None:
        return ""
    cleaned = str(text).strip().translate(TRANSLATION_TABLE)
    matches = ANSWER_RE.findall(cleaned)
    if not matches:
        return cleaned
    return canonicalize_number(matches[-1])


def exact_match(prediction, answer):
    return normalize_answer(prediction) == normalize_answer(answer)


def majority_vote(predictions):
    normalized = [normalize_answer(item) for item in predictions]
    counts = Counter(normalized)
    if not counts:
        return ""
    return counts.most_common(1)[0][0]
