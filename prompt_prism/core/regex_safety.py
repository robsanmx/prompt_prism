"""Zero-dependency AST ReDoS safety analyzer with optional ``google-re2`` backend."""

from __future__ import annotations

import functools
import re
from typing import Any, FrozenSet, Optional, Set, Tuple, Union

try:
    import re._parser as _re_parser  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - Python < 3.11 fallback
    import sre_parse as _re_parser  # type: ignore[no-redef]

try:
    import re2 as _re2  # type: ignore[import-not-found]
except ImportError:
    _re2 = None

DEFAULT_MAX_REGEX_LENGTH: int = 512
DEFAULT_MAX_REGEX_INPUT_LENGTH: int = 16_384
DEFAULT_MAX_REGEX_REPEAT: int = 1000

_ANY_CHAR = "ANY"
_NON_ASCII = "NON_ASCII"
_ASCII_ALL: FrozenSet[int] = frozenset(range(128))
_ASCII_DIGITS: FrozenSet[int] = frozenset(range(ord("0"), ord("9") + 1))
_ASCII_WORD: FrozenSet[int] = frozenset(
    list(range(ord("0"), ord("9") + 1))
    + list(range(ord("A"), ord("Z") + 1))
    + list(range(ord("a"), ord("z") + 1))
    + [ord("_")]
)
_ASCII_SPACE: FrozenSet[int] = frozenset(ord(ch) for ch in " \t\n\r\f\v")

_REPEAT_OPS = tuple(
    op
    for op in (
        getattr(_re_parser, "MAX_REPEAT", None),
        getattr(_re_parser, "MIN_REPEAT", None),
        getattr(_re_parser, "POSSESSIVE_REPEAT", None),
    )
    if op is not None
)
_GROUPREF_OPS = tuple(
    op
    for op in (
        getattr(_re_parser, "GROUPREF", None),
        getattr(_re_parser, "GROUPREF_IGNORE", None),
        getattr(_re_parser, "GROUPREF_LOC_IGNORE", None),
        getattr(_re_parser, "GROUPREF_UNI_IGNORE", None),
        getattr(_re_parser, "GROUPREF_EXISTS", None),
    )
    if op is not None
)
_LOOKAROUND_OPS = tuple(
    op
    for op in (
        getattr(_re_parser, "ASSERT", None),
        getattr(_re_parser, "ASSERT_NOT", None),
    )
    if op is not None
)
_ATOMIC_GROUP_OP = getattr(_re_parser, "ATOMIC_GROUP", None)

FirstCharSet = Union[str, Set[Union[int, str]]]


def _fold_case(chars: Set[Union[int, str]], ignorecase: bool) -> Set[Union[int, str]]:
    if not ignorecase:
        return chars
    folded: Set[Union[int, str]] = set(chars)
    for item in list(chars):
        if isinstance(item, int):
            if 65 <= item <= 90:
                folded.add(item + 32)
            elif 97 <= item <= 122:
                folded.add(item - 32)
    return folded


def _category_chars(cat: Any) -> FirstCharSet:
    cat_name = str(cat)
    if cat_name.endswith("CATEGORY_DIGIT"):
        return set(_ASCII_DIGITS) | {_NON_ASCII}
    if cat_name.endswith("CATEGORY_NOT_DIGIT"):
        return set(_ASCII_ALL - _ASCII_DIGITS) | {_NON_ASCII}
    if cat_name.endswith("CATEGORY_WORD"):
        return set(_ASCII_WORD) | {_NON_ASCII}
    if cat_name.endswith("CATEGORY_NOT_WORD"):
        return set(_ASCII_ALL - _ASCII_WORD) | {_NON_ASCII}
    if cat_name.endswith("CATEGORY_SPACE"):
        return set(_ASCII_SPACE) | {_NON_ASCII}
    if cat_name.endswith("CATEGORY_NOT_SPACE"):
        return set(_ASCII_ALL - _ASCII_SPACE) | {_NON_ASCII}
    return _ANY_CHAR


def _in_chars(items: Any, ignorecase: bool) -> FirstCharSet:
    negated = False
    chars: Set[Union[int, str]] = set()
    for op, av in items:
        if op == _re_parser.NEGATE:
            negated = True
        elif op == _re_parser.LITERAL:
            if av < 128:
                chars.add(int(av))
            else:
                chars.add(_NON_ASCII)
        elif op == _re_parser.RANGE:
            lo, hi = int(av[0]), int(av[1])
            if lo < 128:
                chars.update(range(lo, min(hi, 127) + 1))
            if hi >= 128:
                chars.add(_NON_ASCII)
        elif op == _re_parser.CATEGORY:
            cat_set = _category_chars(av)
            if cat_set == _ANY_CHAR:
                return _ANY_CHAR
            assert isinstance(cat_set, set)
            chars.update(cat_set)
        else:
            return _ANY_CHAR

    chars = _fold_case(chars, ignorecase)
    if negated:
        ascii_present = {c for c in chars if isinstance(c, int)}
        return set(_ASCII_ALL - ascii_present) | {_NON_ASCII}
    return chars


def _is_nullable(subpattern: Any) -> bool:
    """Return True if ``subpattern`` can match the empty string."""
    for op, av in subpattern:
        if op == _re_parser.AT or op in _LOOKAROUND_OPS:
            continue
        if op in _REPEAT_OPS:
            min_count, _max_count, inner = av
            if min_count == 0 or _is_nullable(inner):
                continue
            return False
        if op == _re_parser.SUBPATTERN:
            inner = av[3]
            if _is_nullable(inner):
                continue
            return False
        if _ATOMIC_GROUP_OP is not None and op == _ATOMIC_GROUP_OP:
            if _is_nullable(av):
                continue
            return False
        if op == _re_parser.BRANCH:
            _, branches = av
            if any(_is_nullable(branch) for branch in branches):
                continue
            return False
        return False
    return True


def _union_first(a: FirstCharSet, b: FirstCharSet) -> FirstCharSet:
    if a == _ANY_CHAR or b == _ANY_CHAR:
        return _ANY_CHAR
    assert isinstance(a, set) and isinstance(b, set)
    return a | b


def _sets_overlap(a: FirstCharSet, b: FirstCharSet) -> bool:
    if a == _ANY_CHAR or b == _ANY_CHAR:
        return True
    assert isinstance(a, set) and isinstance(b, set)
    return bool(a & b)


def _first_chars(subpattern: Any, ignorecase: bool) -> FirstCharSet:
    """Compute an over-approximation of the possible leading characters of ``subpattern``."""
    acc: FirstCharSet = set()
    for op, av in subpattern:
        if op == _re_parser.AT or op in _LOOKAROUND_OPS:
            continue
        if op == _re_parser.LITERAL:
            item_set: FirstCharSet = (
                _fold_case({int(av)}, ignorecase) if av < 128 else {_NON_ASCII}
            )
            return _union_first(acc, item_set)
        if op == _re_parser.NOT_LITERAL:
            if av < 128:
                excluded = _fold_case({int(av)}, ignorecase)
                ascii_excl = {c for c in excluded if isinstance(c, int)}
                item_set = set(_ASCII_ALL - ascii_excl) | {_NON_ASCII}
            else:
                item_set = _ANY_CHAR
            return _union_first(acc, item_set)
        if op == _re_parser.ANY:
            return _ANY_CHAR
        if op == _re_parser.IN:
            return _union_first(acc, _in_chars(av, ignorecase))
        if op == _re_parser.SUBPATTERN:
            _gid, add_flags, del_flags, inner = av
            sub_ic = (ignorecase or bool(add_flags & re.IGNORECASE)) and not bool(
                del_flags & re.IGNORECASE
            )
            acc = _union_first(acc, _first_chars(inner, sub_ic))
            if not _is_nullable(inner):
                return acc
            continue
        if _ATOMIC_GROUP_OP is not None and op == _ATOMIC_GROUP_OP:
            acc = _union_first(acc, _first_chars(av, ignorecase))
            if not _is_nullable(av):
                return acc
            continue
        if op in _REPEAT_OPS:
            min_count, _max_count, inner = av
            acc = _union_first(acc, _first_chars(inner, ignorecase))
            if min_count > 0 and not _is_nullable(inner):
                return acc
            continue
        if op == _re_parser.BRANCH:
            _, branches = av
            for branch in branches:
                acc = _union_first(acc, _first_chars(branch, ignorecase))
            if not any(_is_nullable(branch) for branch in branches):
                return acc
            continue
        return _ANY_CHAR
    return acc


def _inspect_ast(
    subpattern: Any,
    *,
    repeat_depth: int,
    max_repeat: int,
    fixed_multiplier: int,
    ignorecase: bool,
) -> Optional[str]:
    """Walk parsed regex AST and return a rejection reason string, or ``None`` if safe."""
    maxrepeat_const = _re_parser.MAXREPEAT

    for op, av in subpattern:
        if op in _GROUPREF_OPS:
            return "backreferences are disallowed (potential exponential backtracking)"

        if op in _LOOKAROUND_OPS:
            if repeat_depth > 0:
                return "lookaround inside repeated group is disallowed"
            _, inner = av
            err = _inspect_ast(
                inner,
                repeat_depth=repeat_depth,
                max_repeat=max_repeat,
                fixed_multiplier=fixed_multiplier,
                ignorecase=ignorecase,
            )
            if err is not None:
                return err
            continue

        if op == _re_parser.SUBPATTERN:
            _gid, add_flags, del_flags, inner = av
            sub_ic = (ignorecase or bool(add_flags & re.IGNORECASE)) and not bool(
                del_flags & re.IGNORECASE
            )
            err = _inspect_ast(
                inner,
                repeat_depth=repeat_depth,
                max_repeat=max_repeat,
                fixed_multiplier=fixed_multiplier,
                ignorecase=sub_ic,
            )
            if err is not None:
                return err
            continue

        if _ATOMIC_GROUP_OP is not None and op == _ATOMIC_GROUP_OP:
            err = _inspect_ast(
                av,
                repeat_depth=repeat_depth,
                max_repeat=max_repeat,
                fixed_multiplier=fixed_multiplier,
                ignorecase=ignorecase,
            )
            if err is not None:
                return err
            continue

        if op == _re_parser.BRANCH:
            _, branches = av
            if repeat_depth > 0:
                seen_first_sets: list[FirstCharSet] = []
                for branch in branches:
                    if _is_nullable(branch):
                        return "nullable alternation branch inside repeat (ReDoS risk)"
                    first_set = _first_chars(branch, ignorecase)
                    for prev_set in seen_first_sets:
                        if _sets_overlap(prev_set, first_set):
                            return (
                                "overlapping alternation inside repeat "
                                "(catastrophic backtracking risk)"
                            )
                    seen_first_sets.append(first_set)
            for branch in branches:
                err = _inspect_ast(
                    branch,
                    repeat_depth=repeat_depth,
                    max_repeat=max_repeat,
                    fixed_multiplier=fixed_multiplier,
                    ignorecase=ignorecase,
                )
                if err is not None:
                    return err
            continue

        if op in _REPEAT_OPS:
            min_count, max_count, inner = av
            if min_count > max_repeat:
                return f"bounded repeat min={min_count} exceeds max_repeat={max_repeat}"
            if max_count != maxrepeat_const and max_count > max_repeat:
                return f"bounded repeat max={max_count} exceeds max_repeat={max_repeat}"

            is_fixed = max_count != maxrepeat_const and min_count == max_count
            effective_mult = fixed_multiplier
            if is_fixed and max_count > 1:
                effective_mult = fixed_multiplier * max_count
                if effective_mult > max_repeat:
                    return (
                        f"nested fixed repeat expansion ({effective_mult}) "
                        f"exceeds max_repeat={max_repeat}"
                    )

            if max_count == maxrepeat_const or max_count > 1:
                if repeat_depth > 0 and not is_fixed:
                    return "nested quantifier detected (catastrophic backtracking risk)"
                if _is_nullable(inner) and not is_fixed:
                    return "nullable expression inside repeat (ReDoS risk)"

            next_depth = (
                repeat_depth + 1
                if (max_count == maxrepeat_const or max_count > 1)
                else repeat_depth
            )
            err = _inspect_ast(
                inner,
                repeat_depth=next_depth,
                max_repeat=max_repeat,
                fixed_multiplier=effective_mult,
                ignorecase=ignorecase,
            )
            if err is not None:
                return err
            continue

    return None


def is_safe_regex(
    pattern: Any,
    *,
    flags: int = 0,
    max_length: int = DEFAULT_MAX_REGEX_LENGTH,
    sample_input: Optional[str] = None,
    max_input_length: int = DEFAULT_MAX_REGEX_INPUT_LENGTH,
    max_repeat: int = DEFAULT_MAX_REGEX_REPEAT,
) -> Tuple[bool, str]:
    """Validate regex length, AST ReDoS safety, optional input cap, and compilation."""
    if not isinstance(pattern, str) or not pattern:
        return False, "empty regex pattern"
    if len(pattern) > max_length:
        return False, f"regex exceeds max_length={max_length}"
    if sample_input is not None and len(sample_input) > max_input_length:
        return False, f"regex input exceeds max_input_length={max_input_length}"
    try:
        parsed = _re_parser.parse(pattern, flags)
    except re.error as exc:
        return False, f"regex compile error: {exc}"

    reason = _inspect_ast(
        parsed,
        repeat_depth=0,
        max_repeat=max_repeat,
        fixed_multiplier=1,
        ignorecase=bool(flags & re.IGNORECASE),
    )
    if reason is not None:
        return False, reason

    try:
        re.compile(pattern, flags)
    except re.error as exc:
        return False, f"regex compile error: {exc}"
    return True, ""


def _compile_with_optional_re2(pattern: str, flags: int) -> Any:
    if _re2 is not None:
        try:
            options_cls = getattr(_re2, "Options", None)
            if options_cls is not None and flags:
                opts = options_cls()
                if flags & re.IGNORECASE:
                    opts.case_sensitive = False
                if flags & re.DOTALL:
                    opts.dot_nl = True
                if flags & re.MULTILINE:
                    opts.one_line = False
                supported_mask = re.IGNORECASE | re.DOTALL | re.MULTILINE | re.UNICODE
                if (flags & ~supported_mask) == 0:
                    return _re2.compile(pattern, options=opts)
            elif flags == 0:
                return _re2.compile(pattern)
        except Exception:
            pass
    return re.compile(pattern, flags)


@functools.lru_cache(maxsize=512)
def _compile_safe_cached(
    pattern: str,
    flags: int,
    max_length: int,
    max_repeat: int,
) -> Any:
    if not pattern:
        raise ValueError("Unsafe or invalid regex pattern '': empty regex pattern")
    if len(pattern) > max_length:
        raise ValueError(
            f"Unsafe or invalid regex pattern {pattern!r}: "
            f"regex exceeds max_length={max_length}"
        )
    # Parse first so genuine regex syntax errors raise `re.error` (stdlib contract),
    # while ReDoS AST rejections raise `ValueError`.
    parsed = _re_parser.parse(pattern, flags)
    reason = _inspect_ast(
        parsed,
        repeat_depth=0,
        max_repeat=max_repeat,
        fixed_multiplier=1,
        ignorecase=bool(flags & re.IGNORECASE),
    )
    if reason is not None:
        raise ValueError(f"Unsafe or invalid regex pattern {pattern!r}: {reason}")
    return _compile_with_optional_re2(pattern, flags)


def compile_safe_regex(
    pattern: str,
    flags: int = 0,
    *,
    max_length: int = DEFAULT_MAX_REGEX_LENGTH,
    max_repeat: int = DEFAULT_MAX_REGEX_REPEAT,
) -> Any:
    """Validate a regex against ReDoS AST rules and compile with ``re2`` (if installed) or ``re``."""
    if not isinstance(pattern, str):
        raise ValueError(
            f"Regex pattern must be a non-empty string, got {type(pattern).__name__}."
        )
    return _compile_safe_cached(pattern, int(flags), int(max_length), int(max_repeat))


def safe_regex_search(
    pattern: Union[str, re.Pattern[str], Any],
    text: str,
    *,
    flags: int = 0,
    max_length: int = DEFAULT_MAX_REGEX_LENGTH,
    max_input_length: int = DEFAULT_MAX_REGEX_INPUT_LENGTH,
    max_repeat: int = DEFAULT_MAX_REGEX_REPEAT,
) -> Optional[Any]:
    """Execute ``search(text)`` after enforcing ReDoS AST safety and ``max_input_length``."""
    haystack = "" if text is None else str(text)
    if len(haystack) > max_input_length:
        raise ValueError(f"regex input exceeds max_input_length={max_input_length}")

    if isinstance(pattern, str):
        compiled = compile_safe_regex(
            pattern,
            flags=flags,
            max_length=max_length,
            max_repeat=max_repeat,
        )
    else:
        raw_pat = getattr(pattern, "pattern", None)
        raw_flags = getattr(pattern, "flags", 0)
        if isinstance(raw_pat, str):
            ok, reason = is_safe_regex(
                raw_pat,
                flags=int(raw_flags) if isinstance(raw_flags, int) else 0,
                max_length=max_length,
                max_repeat=max_repeat,
            )
            if not ok:
                raise ValueError(
                    f"Unsafe or invalid regex pattern {raw_pat!r}: {reason}"
                )
        compiled = pattern

    return compiled.search(haystack)


__all__ = [
    "DEFAULT_MAX_REGEX_INPUT_LENGTH",
    "DEFAULT_MAX_REGEX_LENGTH",
    "DEFAULT_MAX_REGEX_REPEAT",
    "compile_safe_regex",
    "is_safe_regex",
    "safe_regex_search",
]
