"""Runtime checks that survive ``python -O``.

Copied from the negative-space-programming skill and cut to the three helpers this project uses.

Why not ``assert``: ``python -O`` removes every ``assert`` statement, condition and message
included. Checks that encode contracts must not disappear when someone flips an interpreter flag.

Use for programmer errors (a state your own code should have made impossible). For operating
errors (bad user input, missing file, network failure) raise a specific exception instead.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

__all__ = ["CheckFailed", "bounded", "expect", "require"]


class CheckFailed(AssertionError):
    """A contract was violated. Subclasses AssertionError so ``pytest.raises(AssertionError)`` works."""


def require(condition: object, message: str = "") -> None:
    """Fail unless ``condition`` is truthy.

    Keep one predicate per call: ``require(a); require(b)`` reports which half failed.
    This does not narrow types; use ``expect`` for an optional value.
    """
    if not condition:
        raise CheckFailed(message or "requirement failed")


def expect[T](value: T | None, message: str = "") -> T:
    """Return ``value`` if it is not ``None``; fail otherwise.

    The return type has ``None`` removed, so the type checker stops reporting optional access downstream.
    """
    if value is None:
        raise CheckFailed(message or "expected a value, got None")
    return value


def bounded[T](iterable: Iterable[T], limit: int, name: str = "loop") -> Iterator[T]:
    """Yield from ``iterable``, failing if it produces more than ``limit`` items.

    Wraps any loop whose length you did not compute yourself, so an unbounded producer becomes a crash
    instead of a hang. A limit below 1 fails here, at the call, not at the first ``next()``.
    """
    require(limit >= 1, f"{name}: bound must be at least 1, got {limit}")
    return _bounded_items(iterable, limit, name)


def _bounded_items[T](iterable: Iterable[T], limit: int, name: str) -> Iterator[T]:
    for count, item in enumerate(iterable, start=1):
        if count > limit:
            raise CheckFailed(f"{name} exceeded its bound of {limit} iterations")
        yield item
