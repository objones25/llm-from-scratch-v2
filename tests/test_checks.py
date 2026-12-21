import itertools

import pytest

from packedlm.checks import CheckFailed, bounded, expect, require


def test_require_returns_none_when_condition_holds():
    assert require(1 < 2) is None


def test_require_raises_check_failed_with_the_given_message():
    with pytest.raises(CheckFailed, match=r"^ordering broken$"):
        require(2 < 1, "ordering broken")


def test_require_uses_a_default_message_when_none_is_given():
    with pytest.raises(CheckFailed, match=r"^requirement failed$"):
        require(False)


@pytest.mark.parametrize("falsy", [0, "", [], None])
def test_require_rejects_falsy_values(falsy):
    with pytest.raises(CheckFailed, match=r"^requirement failed$"):
        require(falsy)


def test_check_failed_is_an_assertion_error():
    assert issubclass(CheckFailed, AssertionError)


def test_expect_returns_the_value_unchanged():
    value = {"id": "a1"}
    assert expect(value, "missing") is value


def test_expect_keeps_falsy_values_that_are_not_none():
    assert expect(0, "missing") == 0


def test_expect_raises_on_none_with_the_given_message():
    with pytest.raises(CheckFailed, match=r"^item has no sha256$"):
        expect(None, "item has no sha256")


def test_expect_uses_a_default_message_on_none():
    with pytest.raises(CheckFailed, match=r"^expected a value, got None$"):
        expect(None)


def test_bounded_yields_every_item_when_within_the_limit():
    assert list(bounded(range(3), 5)) == [0, 1, 2]


def test_bounded_allows_exactly_limit_items():
    assert list(bounded(range(3), 3)) == [0, 1, 2]


def test_bounded_fails_when_the_iterable_exceeds_the_limit():
    with pytest.raises(CheckFailed, match=r"^retries exceeded its bound of 3 iterations$"):
        list(bounded(range(10), 3, name="retries"))


def test_bounded_stops_an_endless_producer():
    with pytest.raises(CheckFailed, match=r"^loop exceeded its bound of 4 iterations$"):
        list(bounded(itertools.count(), 4))


@pytest.mark.parametrize("limit", [0, -1])
def test_bounded_rejects_a_limit_below_one(limit):
    with pytest.raises(CheckFailed, match=r"^loop: bound must be at least 1, got"):
        list(bounded(range(3), limit))


@pytest.mark.parametrize("limit", [0, -1])
def test_bounded_rejects_a_limit_below_one_before_any_item_is_requested(limit):
    with pytest.raises(CheckFailed, match=r"^loop: bound must be at least 1, got"):
        bounded(range(3), limit)
