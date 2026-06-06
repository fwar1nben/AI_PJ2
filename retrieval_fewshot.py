import math
import re
from collections import Counter, defaultdict

from answer_utils import normalize_answer


TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|\d+(?:\.\d+)?|[a-zA-Z]+")


def tokenize(text):
    tokens = []
    for match in TOKEN_RE.finditer(str(text).lower()):
        term = match.group(0)
        if "\u4e00" <= term[0] <= "\u9fff":
            chars = list(term)
            tokens.extend(chars)
            tokens.extend(a + b for a, b in zip(chars, chars[1:]))
        else:
            tokens.append(term)
    return tokens


class BM25Retriever:
    def __init__(self, examples, text_key="question", k1=1.5, b=0.75):
        self.examples = examples
        self.text_key = text_key
        self.k1 = k1
        self.b = b
        self.doc_lens = []
        self.inverted = defaultdict(list)

        doc_freq = Counter()
        for doc_id, example in enumerate(examples):
            counts = Counter(tokenize(example[text_key]))
            doc_len = sum(counts.values())
            self.doc_lens.append(doc_len)
            for token, term_freq in counts.items():
                doc_freq[token] += 1
                self.inverted[token].append((doc_id, term_freq))

        self.doc_count = len(examples)
        self.avg_doc_len = sum(self.doc_lens) / max(1, self.doc_count)
        self.idf = {
            token: math.log(1 + (self.doc_count - freq + 0.5) / (freq + 0.5))
            for token, freq in doc_freq.items()
        }

    def score(self, query):
        scores = defaultdict(float)
        query_tokens = set(tokenize(query))
        for token in query_tokens:
            idf = self.idf.get(token)
            if idf is None:
                continue
            for doc_id, term_freq in self.inverted[token]:
                doc_len = self.doc_lens[doc_id]
                denom = term_freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
                scores[doc_id] += idf * term_freq * (self.k1 + 1) / denom
        return scores

    def retrieve(self, query, top_k=3, exclude_ids=None):
        if top_k <= 0:
            return []
        excluded = set(exclude_ids or [])
        ranked = sorted(self.score(query).items(), key=lambda item: item[1], reverse=True)
        results = []
        for doc_id, score in ranked:
            example_id = str(self.examples[doc_id].get("id", ""))
            if example_id in excluded:
                continue
            item = dict(self.examples[doc_id])
            item["_retrieval_score"] = score
            results.append(item)
            if len(results) >= top_k:
                break
        return results


def select_few_shots(row, retriever, top_k, max_question_chars=120, candidate_multiplier=5):
    if retriever is None or top_k <= 0:
        return []

    candidate_count = max(top_k, top_k * candidate_multiplier)
    candidates = retriever.retrieve(row["question"], top_k=candidate_count)
    selected = []
    for example in candidates:
        if "answer" not in example:
            continue
        if max_question_chars > 0 and len(example["question"]) > max_question_chars:
            continue
        example = dict(example)
        example["answer"] = normalize_answer(example["answer"])
        selected.append(example)
        if len(selected) >= top_k:
            break
    return selected
