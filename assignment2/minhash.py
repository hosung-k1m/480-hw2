"""MinHash signatures and locality-sensitive hashing for candidate lookup."""

import hashlib
import random
import re

SHINGLE_SIZE = 3
NUM_HASHES = 128
BAND_SIZE = 4
PRIME = (1 << 61) - 1

_rng = random.Random(0)
HASHES = [(_rng.randrange(1, PRIME), _rng.randrange(PRIME)) for _ in range(NUM_HASHES)]


def signature(text):
    """Take the minimum under each hash function over the distinct shingles."""
    words = re.findall(r"\w+", text.lower())
    shingles = {" ".join(words[i:i + SHINGLE_SIZE])
                for i in range(len(words) - SHINGLE_SIZE + 1)}
    values = [int.from_bytes(hashlib.blake2b(shingle.encode(), digest_size=8).digest(), "big") % PRIME
              for shingle in shingles]
    return tuple(min(((a * value + b) % PRIME for value in values), default=PRIME)
                 for a, b in HASHES)


def similarity(left, right):
    """Estimate Jaccard similarity using the fraction of matching entries."""
    return sum(a == b for a, b in zip(left, right)) / NUM_HASHES


class LSHIndex:
    """Find candidate IDs efficiently by grouping signature entries into bands."""

    def __init__(self):
        self.buckets = {}

    def _bands(self, value):
        for start in range(0, NUM_HASHES, BAND_SIZE):
            yield start, value[start:start + BAND_SIZE]

    def add(self, item_id, item_signature):
        for band in self._bands(item_signature):
            self.buckets.setdefault(band, set()).add(item_id)

    def candidates(self, query_signature):
        matches = set()
        for band in self._bands(query_signature):
            matches.update(self.buckets.get(band, ()))
        return matches
