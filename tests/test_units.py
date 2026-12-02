import pytest

from transistorlab.errors import NetlistError
from transistorlab.units import parse_value


@pytest.mark.parametrize(
    "text, expected",
    [
        ("5", 5.0),
        ("-2.5", -2.5),
        (".5", 0.5),
        ("1e3", 1e3),
        ("4.7k", 4700.0),
        ("1meg", 1e6),
        ("2MEG", 2e6),
        ("10u", 1e-5),
        ("100n", 1e-7),
        ("3p", 3e-12),
        ("7f", 7e-15),
        ("2m", 2e-3),
        ("1g", 1e9),
        ("1t", 1e12),
        ("5V", 5.0),
        ("10pF", 1e-11),
        ("3.3mA", 3.3e-3),
    ],
)
def test_parse_value(text, expected):
    assert parse_value(text) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("text", ["abc", "", "k5", "1..2", "--3"])
def test_parse_value_rejects_garbage(text):
    with pytest.raises(NetlistError):
        parse_value(text)
