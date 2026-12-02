"""
Alias and Confounding Structure Analyzer for Fractional Factorial Designs.
"""

from __future__ import annotations

import itertools
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

_SINGLE_OR_ALNUM_TOKEN_RE = re.compile(r"[A-Za-z_]+[0-9]+|[A-Za-z]")
_FULL_ALNUM_WORDS_RE = re.compile(r"^(?:[A-Za-z_]+[0-9]+|[A-Za-z])+$")


def _segment_with_vocab(text: str, vocab: Sequence[str]) -> Optional[List[str]]:
    """Segment ``text`` into exact factor tokens drawn from ``vocab`` (longest-first DP)."""
    unique_vocab = sorted({tok for tok in vocab if tok}, key=lambda t: (-len(t), t))
    if not unique_vocab:
        return None

    n = len(text)
    memo: Dict[int, Optional[List[str]]] = {}

    def _solve(pos: int) -> Optional[List[str]]:
        if pos == n:
            return []
        if pos in memo:
            return memo[pos]
        for tok in unique_vocab:
            if text.startswith(tok, pos):
                rest = _solve(pos + len(tok))
                if rest is not None:
                    result = [tok] + rest
                    memo[pos] = result
                    return result
        memo[pos] = None
        return None

    return _solve(0)


def _split_signed_word(word: str, *, allow_empty: bool = False) -> Tuple[int, str]:
    """Split an optional single leading ``+`` or ``-`` sign from a word string."""
    if not isinstance(word, str):
        raise ValueError(f"Expected string factor word, got {type(word).__name__}.")
    stripped = word.strip()
    if not stripped:
        if allow_empty:
            return 1, ""
        raise ValueError("Factor expression must not be empty.")

    sign = 1
    if stripped[0] == "-":
        sign = -1
        body = stripped[1:].strip()
    elif stripped[0] == "+":
        sign = 1
        body = stripped[1:].strip()
    else:
        body = stripped

    if not body:
        raise ValueError(f"Missing factor tokens after sign in '{word}'.")
    if body[0] in "+-":
        raise ValueError(f"Invalid repeated sign in '{word}'.")
    return sign, body


def _tokenize_factor_body(
    body: str, known_factors: Optional[Sequence[str]] = None
) -> List[str]:
    """Tokenize the unsigned factor body of a generator RHS or interaction word."""
    if not body:
        return []
    if any(ch.isspace() for ch in body):
        tokens = body.split()
        for tok in tokens:
            if not tok or tok in {"+", "-"} or tok[0] in "+-" or "=" in tok:
                raise ValueError(f"Invalid factor token '{tok}' in '{body}'.")
        return tokens

    if known_factors:
        segmented = _segment_with_vocab(body, known_factors)
        if segmented is not None:
            return segmented

    if not _FULL_ALNUM_WORDS_RE.fullmatch(body):
        raise ValueError(f"Invalid factor expression: '{body}'.")
    return _SINGLE_OR_ALNUM_TOKEN_RE.findall(body)


def _cancel_tokens(tokens: Sequence[str]) -> Tuple[str, ...]:
    """Apply modulo-2 cancellation (A * A = I) and return sorted surviving tokens."""
    counts: Dict[str, int] = {}
    for tok in tokens:
        counts[tok] = counts.get(tok, 0) + 1
    return tuple(sorted(tok for tok, cnt in counts.items() if cnt % 2 == 1))


def _format_word(sign: int, tokens: Sequence[str], *, identity_label: str = "") -> str:
    """Format a signed tuple of factor tokens into a canonical word string."""
    if not tokens:
        if sign == -1:
            return "-I"
        return identity_label
    sep = " " if any(len(tok) > 1 for tok in tokens) else ""
    body = sep.join(tokens)
    return f"-{body}" if sign == -1 else body


def _parse_word(
    word: str, known_factors: Optional[Sequence[str]] = None
) -> Tuple[int, Tuple[str, ...]]:
    """Parse a signed word (or empty/'I' identity) into ``(sign, cancelled_tokens)``."""
    sign, body = _split_signed_word(word, allow_empty=True)
    if not body:
        return sign, ()
    vocab_set = set(known_factors) if known_factors else set()
    if body == "I" and "I" not in vocab_set:
        return sign, ()
    raw_tokens = _tokenize_factor_body(body, known_factors=known_factors)
    if "I" not in vocab_set:
        raw_tokens = [tok for tok in raw_tokens if tok != "I"]
    return sign, _cancel_tokens(raw_tokens)


def parse_generator(
    gen_str: str,
    known_factors: Optional[Sequence[str]] = None,
) -> Tuple[int, str, List[str]]:
    """
    Parse a generator string like ``'E=ABCD'``, ``'D=-ABC'``, ``'E = A B C D'``,
    or ``'X4 = -X1 X2 X3'`` into ``(sign, target_factor, [source_factors])``.

    ``sign`` is ``+1`` for positive generators and ``-1`` for negative/fold-over
    generators. Raises ``ValueError`` on missing ``'='``, empty target/RHS,
    or malformed tokens.
    """
    if not isinstance(gen_str, str):
        raise ValueError(
            f"Invalid generator string: expected str, got {type(gen_str).__name__}."
        )
    parts = gen_str.split("=")
    if len(parts) != 2:
        raise ValueError(
            f"Invalid generator string: '{gen_str}'. Expected format like 'E=ABCD' or 'D=-ABC'."
        )
    target = parts[0].strip()
    rhs_raw = parts[1].strip()
    if not target:
        raise ValueError(
            f"Invalid generator string: '{gen_str}'. Target factor before '=' cannot be empty."
        )
    if any(ch.isspace() for ch in target) or target[0] in "+-":
        raise ValueError(f"Invalid target factor '{target}' in generator '{gen_str}'.")
    if not rhs_raw:
        raise ValueError(
            f"Invalid generator string: '{gen_str}'. Right-hand side after '=' cannot be empty."
        )

    sign, rhs_body = _split_signed_word(rhs_raw, allow_empty=False)
    sources = _tokenize_factor_body(rhs_body, known_factors=known_factors)
    if not sources:
        raise ValueError(
            f"Invalid generator string: '{gen_str}'. No source factors found."
        )
    return sign, target, sources


def multiply_words(
    w1: str,
    w2: str,
    known_factors: Optional[Sequence[str]] = None,
) -> str:
    """
    Multiply two (optionally signed) factor words using modulo-2 cancellation (A * A = I).

    Examples:
        multiply_words('ABCE', 'BCDF') -> 'ADEF'
        multiply_words('A', '-ABCD') -> '-BCD'
        multiply_words('A', 'A') -> ''
        multiply_words('X1 X2', 'X2 X3') -> 'X1 X3'
    """
    s1, t1 = _parse_word(w1, known_factors=known_factors)
    s2, t2 = _parse_word(w2, known_factors=known_factors)
    sign = s1 * s2
    cancelled = _cancel_tokens(list(t1) + list(t2))
    return _format_word(sign, cancelled, identity_label="")


class AliasStructure:
    """
    Computes defining relations, resolution, and confounding / alias chains for 2^(k-p) designs.
    """

    def __init__(
        self,
        generators: Sequence[str],
        factors: Optional[Sequence[str]] = None,
    ):
        """
        Args:
            generators: e.g. ['E=ABC', 'F=BCD'], ['D=-ABC'], or ['X4=-X1 X2 X3']
            factors: Optional known factor ID vocabulary (useful for unspaced multi-char IDs like 'AA', 'X1').
        """
        self.generators = list(generators)
        explicit_factors = list(factors) if factors is not None else []
        explicit_set = set(explicit_factors)

        # Pass 1: gather unambiguous factor tokens (explicit vocab, LHS targets, whitespace RHS tokens)
        pre_vocab: List[str] = list(explicit_factors)
        for gen in self.generators:
            if not isinstance(gen, str) or gen.count("=") != 1:
                parse_generator(gen, known_factors=pre_vocab or None)
            lhs, rhs = gen.split("=", 1)
            lhs_clean = lhs.strip()
            if (
                lhs_clean
                and not any(ch.isspace() for ch in lhs_clean)
                and lhs_clean[0] not in "+-"
            ):
                pre_vocab.append(lhs_clean)
            rhs_clean = rhs.strip()
            if rhs_clean and rhs_clean[0] in "+-":
                rhs_clean = rhs_clean[1:].strip()
            if any(ch.isspace() for ch in rhs_clean):
                for tok in rhs_clean.split():
                    if tok and tok[0] not in "+-" and "=" not in tok:
                        pre_vocab.append(tok)

        # Pass 2: parse every generator into signed cancelled basic words
        self.known_factors: Set[str] = set(explicit_factors)
        self._basic_words_parsed: List[Tuple[int, Tuple[str, ...]]] = []
        self.basic_words: List[str] = []

        for gen in self.generators:
            sign, target, sources = parse_generator(
                gen, known_factors=pre_vocab or None
            )
            self.known_factors.add(target)
            filtered_sources: List[str] = []
            for src in sources:
                if src == "I" and "I" not in explicit_set:
                    continue
                self.known_factors.add(src)
                filtered_sources.append(src)

            tokens = _cancel_tokens([target, *filtered_sources])
            if not tokens and sign == 1:
                # Trivial identity (I = I), e.g. A=A
                continue
            self._basic_words_parsed.append((sign, tokens))
            self.basic_words.append(_format_word(sign, tokens, identity_label="I"))

        self._defining_words = self._compute_full_defining_words()
        self.defining_relation: List[str] = [
            _format_word(sign, tokens, identity_label="I")
            for sign, tokens in self._defining_words
        ]
        self.resolution = self._compute_resolution()

    def _compute_full_defining_words(self) -> List[Tuple[int, Tuple[str, ...]]]:
        """Compute all 2^p - 1 signed words in the defining relation."""
        if not self._basic_words_parsed:
            return []

        all_words: Set[Tuple[int, Tuple[str, ...]]] = set()
        p = len(self._basic_words_parsed)
        for r in range(1, p + 1):
            for combo in itertools.combinations(self._basic_words_parsed, r):
                curr_sign, curr_tokens = combo[0]
                for next_sign, next_tokens in combo[1:]:
                    curr_sign *= next_sign
                    curr_tokens = _cancel_tokens(list(curr_tokens) + list(next_tokens))
                if not curr_tokens and curr_sign == 1:
                    continue
                all_words.add((curr_sign, curr_tokens))

        return sorted(
            all_words,
            key=lambda item: (
                len(item[1]),
                _format_word(1, item[1], identity_label="I"),
                -item[0],
            ),
        )

    def _compute_resolution(self) -> int:
        """
        Resolution is the token count of the shortest word in the defining relation.
        If no generators, resolution is treated as 8 (Full Factorial).
        """
        if not self._defining_words:
            return 8
        return min(len(tokens) for _, tokens in self._defining_words)

    def get_aliases_for_term(self, term: str, max_order: int = 3) -> List[str]:
        """
        Find all aliased terms for a given factor or interaction (e.g. 'A', 'AB', 'X1 X2').
        Intercept-aliased terms are represented as 'I' (or '-I' for negative defining words).
        """
        term_sign, term_tokens = _parse_word(
            term, known_factors=sorted(self.known_factors) or None
        )
        aliases_parsed: Set[Tuple[int, Tuple[str, ...]]] = set()

        for word_sign, word_tokens in self._defining_words:
            alias_sign = term_sign * word_sign
            alias_tokens = _cancel_tokens(list(term_tokens) + list(word_tokens))
            if alias_tokens == term_tokens and alias_sign == term_sign:
                continue
            if len(alias_tokens) <= max_order:
                aliases_parsed.add((alias_sign, alias_tokens))

        sorted_aliases = sorted(
            aliases_parsed,
            key=lambda item: (
                len(item[1]),
                _format_word(1, item[1], identity_label="I"),
                -item[0],
            ),
        )
        return [
            _format_word(sign, tokens, identity_label="I")
            for sign, tokens in sorted_aliases
        ]

    def get_all_aliases(
        self, factors: Sequence[str], max_order: int = 2
    ) -> Dict[str, List[str]]:
        """
        Map each main factor and 2-factor interaction to its alias chain.
        """
        result: Dict[str, List[str]] = {}
        for f in factors:
            aliases = self.get_aliases_for_term(f, max_order=max_order)
            if aliases:
                result[f] = aliases

        if max_order >= 2:
            for f1, f2 in itertools.combinations(factors, 2):
                pair = f"{f1} {f2}" if (len(f1) > 1 or len(f2) > 1) else f"{f1}{f2}"
                aliases = self.get_aliases_for_term(pair, max_order=max_order)
                if aliases:
                    result[pair] = aliases

        return result

    def summary(self) -> str:
        """Format a human-readable summary of the alias structure and resolution."""
        res_roman = {
            0: "0",
            1: "I",
            2: "II",
            3: "III",
            4: "IV",
            5: "V",
            6: "VI",
            7: "VII",
            8: "Full/VIII",
        }.get(self.resolution, str(self.resolution))
        lines = [
            f"Design Resolution: {self.resolution} (Res {res_roman})",
            f"Defining Relation: I = {' = '.join(self.defining_relation) if self.defining_relation else 'None'}",
        ]
        if self.resolution < 3:
            lines.append(
                "⚠️ WARNING: Resolution < III design — Main effects are confounded with the intercept or with other main effects."
            )
        elif self.resolution == 3:
            lines.append(
                "⚠️ WARNING: Resolution III design — Main effects are confounded with 2-factor interactions."
            )
        elif self.resolution == 4:
            lines.append(
                "ℹ️ Resolution IV design — Main effects are unaliased with 2-factor interactions, but 2-factor interactions are aliased with each other."
            )
        elif self.resolution >= 5:
            lines.append(
                "✅ Resolution V+ design — Main effects and 2-factor interactions are unaliased with each other."
            )
        return "\n".join(lines)
