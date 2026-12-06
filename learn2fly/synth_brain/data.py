"""Corpora, byte/BPE tokenizers, and 1-shot fact benchmarks for `learn2fly.synth_brain`."""

from __future__ import annotations

import json
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "synth_brain"
TINYSHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)
TINYSTORIES_URL = (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"
)


def load_tinyshakespeare() -> str:
    """Load Karpathy's TinyShakespeare corpus (~1.12 MB), downloading once into `data/synth_brain/`."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "tinyshakespeare.txt"
    if not path.exists():
        urllib.request.urlretrieve(TINYSHAKESPEARE_URL, path)
    return path.read_text(encoding="utf-8")


def load_tinystories(max_chars: int = 12_000_000) -> str:
    """Load Microsoft TinyStories validation corpus (~22 MB clean stories), cached once locally."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / "tinystories_valid.txt"
    if not path.exists():
        urllib.request.urlretrieve(TINYSTORIES_URL, path)
    txt = path.read_text(encoding="utf-8", errors="ignore")
    # Clean story separator tokens into clean double newlines
    txt = txt.replace("<|endoftext|>", "\n\n")
    return txt[:max_chars]


def load_tinystories_fresh(
    train_chars: int = 42_000_000, val_chars: int = 500_000
) -> tuple[str, str]:
    """Load strictly disjoint fresh-token `(train_text, val_text)` from TinyStories-train/valid."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tr_path = DATA_DIR / "tinystories_train_64mb.txt"
    if not tr_path.exists():
        req = urllib.request.Request(
            "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-train.txt",
            headers={"Range": "bytes=0-67108864"},
        )
        with urllib.request.urlopen(req) as resp:
            tr_path.write_bytes(resp.read())
    tr_txt = tr_path.read_text(encoding="utf-8", errors="ignore").replace("<|endoftext|>", "\n\n")
    va_txt = load_tinystories(max_chars=val_chars)
    return tr_txt[:train_chars], va_txt[:val_chars]


def load_python_corpus(max_chars: int = 1_100_000) -> str:
    """Assemble a real Python codebase corpus from `learn2fly/` for continual-learning domain shift."""
    root = Path(__file__).resolve().parents[1]
    chunks: list[str] = []
    total = 0
    for p in sorted(root.rglob("*.py")):
        if "synth_brain" in p.parts:
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        header = f"# file: {p.relative_to(root)}\n"
        piece = header + txt + "\n\n"
        chunks.append(piece)
        total += len(piece)
        if total >= max_chars:
            break
    return "".join(chunks)[:max_chars]


class ByteTokenizer:
    """Lossless UTF-8 byte tokenizer (`vocab_size = 256`, 1 token = 1 byte)."""

    vocab_size: int = 256

    def encode(self, text: str) -> np.ndarray:
        return np.frombuffer(text.encode("utf-8"), dtype=np.uint8).astype(np.int32)

    def decode(self, ids: np.ndarray | list[int]) -> str:
        arr = np.asarray(ids, dtype=np.uint8)
        return arr.tobytes().decode("utf-8", errors="replace")


class FastBPE:
    """Minimal self-contained byte-level BPE tokenizer with cached merge table."""

    def __init__(self, merges: list[tuple[int, int]], vocab_size: int) -> None:
        self.merges = merges
        self.vocab_size = vocab_size
        self._merge_rank: dict[tuple[int, int], int] = {pair: i for i, pair in enumerate(merges)}
        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(merges):
            vocab[256 + i] = vocab[a] + vocab[b]
        self._vocab = vocab

    @classmethod
    def train(cls, text: str, vocab_size: int = 1024, *, cache_name: str | None = None) -> FastBPE:
        """Train byte-level BPE merges (or load from `data/synth_brain/` cache)."""
        cache_path = DATA_DIR / f"bpe_{cache_name}_{vocab_size}.json" if cache_name else None
        if cache_path is not None and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            merges = [(int(a), int(b)) for a, b in raw["merges"]]
            return cls(merges, int(raw["vocab_size"]))

        # Train on up to 400k bytes for speed (~2-3s pure Python) using word-chunk frequencies
        sample = text[:400_000].encode("utf-8")
        # Split on spaces keeping leading space (GPT-2 style) for fast, clean merges
        chunks: list[bytes] = []
        buf = bytearray()
        for b in sample:
            if b in (32, 10) and buf:
                chunks.append(bytes(buf))
                buf = bytearray([b])
            else:
                buf.append(b)
        if buf:
            chunks.append(bytes(buf))

        word_counts: dict[tuple[int, ...], int] = Counter(tuple(c) for c in chunks)
        n_merges = max(0, vocab_size - 256)
        merges: list[tuple[int, int]] = []
        for step in range(n_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for word, freq in word_counts.items():
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq
            if not pair_counts:
                break
            best, cnt = pair_counts.most_common(1)[0]
            if cnt < 2:
                break
            new_id = 256 + step
            merges.append(best)
            a, b = best
            updated: dict[tuple[int, ...], int] = {}
            for word, freq in word_counts.items():
                if len(word) < 2:
                    updated[word] = updated.get(word, 0) + freq
                    continue
                out: list[int] = []
                i = 0
                n = len(word)
                while i < n:
                    if i + 1 < n and word[i] == a and word[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(word[i])
                        i += 1
                tw = tuple(out)
                updated[tw] = updated.get(tw, 0) + freq
            word_counts = updated

        tok = cls(merges, 256 + len(merges))
        if cache_path is not None:
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(
                json.dumps({"vocab_size": tok.vocab_size, "merges": merges}), encoding="utf-8"
            )
        return tok

    def _encode_chunk(self, chunk: bytes) -> list[int]:
        ids = list(chunk)
        rank = self._merge_rank
        while len(ids) >= 2:
            best_rank = 1 << 30
            best_pair: tuple[int, int] | None = None
            for i in range(len(ids) - 1):
                r = rank.get((ids[i], ids[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (ids[i], ids[i + 1])
            if best_pair is None:
                break
            a, b = best_pair
            new_id = 256 + best_rank
            out: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def encode(self, text: str) -> np.ndarray:
        raw = text.encode("utf-8")
        cache: dict[bytes, list[int]] = {}
        out: list[int] = []
        buf = bytearray()
        for b in raw:
            if b in (32, 10) and buf:
                k = bytes(buf)
                enc = cache.get(k)
                if enc is None:
                    enc = self._encode_chunk(k)
                    cache[k] = enc
                out.extend(enc)
                buf = bytearray([b])
            else:
                buf.append(b)
        if buf:
            k = bytes(buf)
            out.extend(cache.get(k) or self._encode_chunk(k))
        return np.asarray(out, dtype=np.int32)

    def decode(self, ids: np.ndarray | list[int]) -> str:
        return b"".join(self._vocab[int(i)] for i in ids).decode("utf-8", errors="replace")


def make_oneshot_fact_suite(
    n_facts: int = 40, distractor_chars: int = 800, seed: int = 42
) -> list[tuple[str, str, str]]:
    """Generate unseen `(study_passage, query_prompt, target_answer)` triples for 1-shot recall.

    The distractor text separates the single exposure from the query by `distractor_chars` bytes,
    exceeding a short Transformer context window while testing persistent fast-weight memory.
    """
    rng = np.random.default_rng(seed)
    names = [
        "Zorath", "Kaelen", "Vexira", "Mordai", "Lyrion", "Telsin", "Qorvax", "Syrith",
        "Braxon", "Nymira", "Drelik", "Faelor", "Calyx", "Orrin", "Prynn", "Vaelis",
        "Xylar", "Ysora", "Haldor", "Jevik", "Kovra", "Lumen", "Myrra", "Noxis",
        "Orvex", "Pylar", "Quell", "Riven", "Solen", "Tavor", "Ulric", "Vesper",
        "Wrynn", "Xanthe", "Yorik", "Zephra", "Alden", "Beryl", "Corin", "Daria",
    ]
    cities = [
        "Valmere", "Oakhaven", "Cinderfall", "Stormhold", "Frostpeak", "Sunspire", "Ironvale",
        "Mistwood", "Ashenford", "Goldcrest", "Starfall", "Deepmoor", "Thornwall", "Redcliff",
        "Brightbay", "Shadowfen", "Silverrun", "Highwatch", "Duskport", "Windreach",
    ]
    codes = [f"{int(rng.integers(1000, 9999))}" for _ in range(n_facts)]
    filler = (
        "The wind crossed the stone courtyard while the lamps flickered along the quiet road. "
        "Travelers traded news of harvest wagons, copper lanterns, and distant ships at anchor. "
    )
    pad = (filler * ((distractor_chars // len(filler)) + 2))[:distractor_chars]

    suite: list[tuple[str, str, str]] = []
    for i in range(min(n_facts, len(names))):
        nm = names[i]
        city = cities[i % len(cities)]
        code = codes[i]
        if i % 2 == 0:
            study = f"Record: agent {nm} guards vault code {code}.\n{pad}\n"
            query = f"Record: agent {nm} guards vault code "
            target = code
        else:
            study = f"Chronicle: traveler {nm} sailed to {city}.\n{pad}\n"
            query = f"Chronicle: traveler {nm} sailed to "
            target = city
        suite.append((study, query, target))
    return suite


def make_generative_curriculum(
    n_per_stage: int = 1200, seed: int = 7
) -> tuple[list[str], list[str], str, str]:
    """Generate a 4-stage progressive curriculum inspired by Jha et al. (arXiv:2612.04319).

    Returns `(ordered_stages, uniform_shuffled_chunks, stage1_eval, stage4_eval)` where
    `ordered_stages` and `uniform_shuffled_chunks` contain the EXACT same examples.
    """
    rng = np.random.default_rng(seed)
    agents = ["Alice", "Ben", "Clara", "David", "Elena", "Frank", "Grace", "Henry"]
    animals = ["cat", "dog", "fox", "owl", "bear", "wolf", "deer", "hawk"]
    verbs = ["saw", "found", "held", "moved", "watched", "carried", "opened", "closed"]
    objects = ["lantern", "scroll", "compass", "key", "chalice", "crystal", "hammer", "mirror"]
    places = ["garden", "harbor", "tower", "library", "market", "bridge", "valley", "cavern"]
    adjs = ["bright", "quiet", "ancient", "silver", "warm", "tall", "narrow", "clear"]

    def _stage1(k: int) -> list[str]:
        out: list[str] = []
        for _ in range(k):
            a = agents[int(rng.integers(len(agents)))]
            v = verbs[int(rng.integers(len(verbs)))]
            o = objects[int(rng.integers(len(objects)))]
            x = int(rng.integers(1, 9))
            out.append(f"{a} {v} the {o}. Count: {x} then {x + 1}.\n")
        return out

    def _stage2(k: int) -> list[str]:
        out: list[str] = []
        for _ in range(k):
            a = agents[int(rng.integers(len(agents)))]
            an = animals[int(rng.integers(len(animals)))]
            v = verbs[int(rng.integers(len(verbs)))]
            adj = adjs[int(rng.integers(len(adjs)))]
            o = objects[int(rng.integers(len(objects)))]
            p = places[int(rng.integers(len(places)))]
            x, y = int(rng.integers(1, 9)), int(rng.integers(1, 9))
            out.append(
                f"In the {adj} {p}, {a} and the {an} {v} the {o}. Sum: {x} + {y} = {x + y}.\n"
            )
        return out

    def _stage3(k: int) -> list[str]:
        out: list[str] = []
        for _ in range(k):
            a = agents[int(rng.integers(len(agents)))]
            b = agents[int(rng.integers(len(agents)))]
            adj = adjs[int(rng.integers(len(adjs)))]
            o = objects[int(rng.integers(len(objects)))]
            p = places[int(rng.integers(len(places)))]
            x, y = int(rng.integers(2, 9)), int(rng.integers(1, 9))
            out.append(
                f"{a} walked into the {adj} {p} with a {o}. "
                f"Because {a} brought the {o}, {b} smiled and checked: "
                f"x={x}, y={y}, so x+y={x + y} and x+y+1={x + y + 1}.\n"
            )
        return out

    def _stage4(k: int) -> list[str]:
        out: list[str] = []
        for _ in range(k):
            a = agents[int(rng.integers(len(agents)))]
            b = agents[int(rng.integers(len(agents)))]
            an = animals[int(rng.integers(len(animals)))]
            adj = adjs[int(rng.integers(len(adjs)))]
            o = objects[int(rng.integers(len(objects)))]
            p1 = places[int(rng.integers(len(places)))]
            p2 = places[int(rng.integers(len(places)))]
            x, y, z = (
                int(rng.integers(1, 8)),
                int(rng.integers(1, 8)),
                int(rng.integers(1, 5)),
            )
            out.append(
                f"Story: {a} left the {p1} with a {adj} {o} while the {an} followed. "
                f"At the {p2}, {b} asked how many coins remained after {x} + {y} + {z}. "
                f"First {x} + {y} = {x + y}; adding {z} gives {x + y + z}. "
                f"Then {a} handed the {o} to {b} at the {p2}.\n"
            )
        return out

    s1 = _stage1(n_per_stage)
    s2 = _stage2(n_per_stage)
    s3 = _stage3(n_per_stage)
    s4 = _stage4(n_per_stage)

    all_examples = [*s1, *s2, *s3, *s4]
    perm = rng.permutation(len(all_examples))
    shuffled = [all_examples[int(i)] for i in perm]
    chunk = len(s1)
    uniform_chunks = [
        "".join(shuffled[i * chunk : (i + 1) * chunk]) for i in range(4)
    ]
    ordered_stages = ["".join(s1), "".join(s2), "".join(s3), "".join(s4)]

    # Held-out evaluation sets (disjoint random draws)
    stage1_eval = "".join(_stage1(250))
    stage4_eval = "".join(_stage4(250))
    return ordered_stages, uniform_chunks, stage1_eval, stage4_eval


def make_multifact_oneshot_suite(
    n_episodes: int = 8,
    facts_per_episode: int = 5,
    distractor_chars: int = 800,
    seed: int = 99,
) -> list[tuple[str, list[tuple[str, str, str]]]]:
    """Multi-entity simultaneous 1-shot recall test (5 unseen entities + 800-char distractor).

    Returns a list of `(study_passage, [(verbatim_query, paraphrased_query, target_answer), ...])`.
    Because all 5 agents in an episode share the EXACT same trailing 19 characters
    (`" guards vault code "`), pure n-gram hashes CANNOT distinguish them—only CA3 entity-binding
    memory can bind each agent's name to their unique 4-digit code across an 800-char gap.
    """
    rng = np.random.default_rng(seed)
    names = [
        "Zorath", "Kaelen", "Vexira", "Mordai", "Lyrion", "Telsin", "Qorvax", "Syrith",
        "Braxon", "Nymira", "Drelik", "Faelor", "Calyx", "Orrin", "Prynn", "Vaelis",
        "Xylar", "Ysora", "Haldor", "Jevik", "Kovra", "Lumen", "Myrra", "Noxis",
        "Orvex", "Pylar", "Quell", "Riven", "Solen", "Tavor", "Ulric", "Vesper",
        "Wrynn", "Xanthe", "Yorik", "Zephra", "Alden", "Beryl", "Corin", "Daria",
    ]
    filler = (
        "The wind crossed the stone courtyard while lamps flickered along the quiet road. "
        "Travelers traded news of harvest wagons, copper lanterns, and ships at anchor. "
    )
    pad = (filler * ((distractor_chars // len(filler)) + 2))[:distractor_chars]

    episodes: list[tuple[str, list[tuple[str, str, str]]]] = []
    idx = 0
    for _ in range(n_episodes):
        lines: list[str] = []
        queries: list[tuple[str, str, str]] = []
        for _ in range(facts_per_episode):
            nm = names[idx % len(names)]
            idx += 1
            code = f"{int(rng.integers(1000, 9999))}"
            lines.append(f"Record: agent {nm} guards vault code {code}.\n")
            q_verb = f"Record: agent {nm} guards vault code "
            q_para = f"What code does {nm} keep? Code: code "
            queries.append((q_verb, q_para, code))
        study = "".join(lines) + pad + "\n"
        episodes.append((study, queries))
    return episodes
