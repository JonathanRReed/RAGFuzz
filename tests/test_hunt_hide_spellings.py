"""A login is hidden however the app writes it, and nothing of it stays beside the mark."""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys
from collections.abc import Callable
from urllib.parse import quote, quote_plus

import httpx
import pytest

from ragfuzz.hunt.hide import REDACTED, TOO_LONG, TOO_MANY, Hide

SPELLINGS: dict[str, Callable[[str], str]] = {
    "as it is": str,
    "JSON": lambda value: json.dumps(value)[1:-1],
    "JSON with its letters": lambda value: json.dumps(value, ensure_ascii=False)[1:-1],
    "JSON in JSON": lambda value: json.dumps(json.dumps(value))[1:-1],
    "url": lambda value: quote(value, safe=""),
    "url twice": lambda value: quote(quote(value, safe=""), safe=""),
    "form": quote_plus,
    "only the backslash for a url": lambda value: value.replace("\\", "%5C"),
    "page": html.escape,
    "JSON in a url": lambda value: quote(json.dumps(value)[1:-1]),
    "JSON in a page": lambda value: html.escape(json.dumps(value)[1:-1]),
}
LOGINS = [
    "CORP\\%5Ckey9X7Q",  # a backslash, and then one that is written for a url already
    "\\%5Ckey9X7Q",
    "%5c\\abc9X",
    "secret7Q9\\",
    '\\"ab7"\\',
    "a&amp;b9&c7X",
    "50%41+7 é漢🙂x",
    "\\u00e9key9X",
    "line\nkey 9X7",
]


def _hide(*logins: str) -> Hide:
    hide = Hide()
    for login in logins:
        hide.add(login)
    return hide


def _left(shown: str) -> str:
    """What is still there without the marks, the quotes around it and lone backslashes."""
    return re.sub(r"\"|\\|%(?:25)*5[cC]", "", shown.replace(REDACTED, ""))


@pytest.mark.parametrize("write", SPELLINGS.values(), ids=SPELLINGS)
@pytest.mark.parametrize("login", LOGINS)
def test_nothing_of_a_login_stays_in_any_spelling(login: str, write: Callable[[str], str]) -> None:
    said = write(login)
    for text in (f"It is {said} here", f"It is {said}{said} here", f'It is "{said}" here'):
        shown = _hide(login).text(text)
        assert REDACTED in shown
        assert _left(shown).split() == ["It", "is", "here"], (said, shown)


@pytest.mark.parametrize("write", SPELLINGS.values(), ids=SPELLINGS)
def test_two_cookies_right_behind_each_other_are_both_hidden(write: Callable[[str], str]) -> None:
    first, second = "secret7Q9\\", "%5Ckey9X7Q"
    hide = Hide()
    hide.add_response_headers(
        httpx.Headers([("set-cookie", f"a={first}; Path=/"), ("set-cookie", f"b={second}; Path=/")])
    )
    assert _left(hide.text(write(first + second))) == ""


def test_the_text_around_a_login_stays_as_the_app_wrote_it() -> None:
    before, after = 'C:\\new "a\\u00e9b" 50%41 &amp; 1+1 ', " \\n %2541 &lt;b&gt; + \\\\"
    assert _hide("CORP\\key9X7Q").text(f"{before}CORP\\\\key9X7Q{after}") == (
        f"{before}{REDACTED}{after}"
    )
    assert _hide("CORP\\key9X7Q").text(before + after) == before + after


def test_a_short_login_is_hidden_only_as_a_word_of_its_own() -> None:
    hide = _hide("a7/k")
    assert hide.text("a7/k, a7\\/k and a7%2Fk") == f"{REDACTED}, {REDACTED} and {REDACTED}"
    assert hide.text("ba7/k and a7/kb") == "ba7/k and a7/kb"


def test_a_short_login_with_a_backslash_in_front_is_hidden() -> None:
    hide = _hide("\\ab9", "'/<9/")
    assert hide.text("It is \\\\ab9 or %5C%5Cab9.") == f"It is {REDACTED} or {REDACTED}."
    assert _left(hide.text("It is \\'/<9/ here")).split() == ["It", "is", "here"]


@pytest.mark.parametrize(
    ("login", "text"),
    [
        ("u0041key/9X7Q", "C:\\\\u0041key\\/9X7Q"),  # JSON that writes "\\/"
        ("u0041key/9X7Q", "C%3A%5Cu0041key%2F9X7Q"),
        ("41ab/c9X7", "100%41ab\\/c9X7"),
        ("25ab/c9X7", "100%2525ab%2Fc9X7"),
        ("abc/9X7%25", "abc%2F9X7%252541"),
        ("abc/9X7%", "abc%2F9X7%2541"),
    ],
)
def test_the_text_right_beside_a_login_does_not_keep_it_readable(login: str, text: str) -> None:
    shown = _hide(login).text(text)
    assert REDACTED in shown and "9X7" not in shown and "ab" not in shown, shown


def test_a_login_that_reads_back_to_a_word_does_not_hide_the_word() -> None:
    hide = _hide("%61dmin", "\\password")
    assert hide.text("It is %2561dm%69n") == f"It is {REDACTED}"
    text = "The admin has a password, "
    assert hide.text(text + "%61dmin and \\\\password") == f"{text}{REDACTED} and {REDACTED}"


def test_half_a_character_in_an_id_stops_nothing() -> None:
    hide = Hide()
    hide.add_start_data({}, "run\ud83d9X7")
    assert hide.text("It is run\ud83d9X7 or run\\ud83d9X7.") == f"It is {REDACTED} or {REDACTED}."


def test_a_login_of_hardly_more_than_backslashes_does_not_hide_other_text() -> None:
    hide = _hide("\\\\\\a1")
    assert hide.text("a1 and \\a1") == "a1 and \\a1"
    assert hide.text("It is \\\\\\a1.") == f"It is {REDACTED}."


@pytest.mark.parametrize(
    ("login", "answer"),
    [
        ("%5c\\abc9X", "\\%5c"),
        ("\\abc9X", "\\abc9X"),
        ("\\" * 8, "\\"),
        ("ab9" + "\\" * 4090 + "x7", "ab9" + "\\" * 4000),
        ("abc9X7", "%25"),
        ("abc9X7", "&amp;"),
        ("abc9X7", "&#0000"),
    ],
)
def test_a_long_answer_is_read_in_time(login: str, answer: str) -> None:
    # The tested app chooses both. In a process of its own, because some never came back. The
    # limit is far above what this takes, which is about a second.
    code = (
        "from ragfuzz.hunt.hide import Hide\n"
        "hide = Hide()\n"
        f"hide.add({login!r})\n"
        f"hide.text({answer!r} * (400_000 // {len(answer)}))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


def test_many_cookies_that_overlap_are_hidden_in_time_and_in_little_memory() -> None:
    # 1,000 cookies that are pieces of one text, and an answer that repeats it. Keeping a note of
    # each place for each cookie took more than 1 GB for a longer one.
    code = (
        "import tracemalloc\n"
        "from ragfuzz.hunt.hide import REDACTED, Hide\n"
        "unit = ''.join(chr(97 + i * 7 % 26) + str(i % 10) for i in range(50))\n"
        "hide = Hide()\n"
        "for i in range(1000):\n"
        "    hide.add_set_cookie(f's{i}=' + (unit * 2)[i % 100 : i % 100 + 8 + i // 100])\n"
        "tracemalloc.start()\n"
        "shown = hide.text('%5cu0026#92;' + 'u0026#92;' * 6 + ' ' + unit * 200)\n"
        "assert shown.endswith(' ' + REDACTED)\n"
        "assert tracemalloc.get_traced_memory()[1] < 10_000_000\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


@pytest.mark.parametrize(
    ("login", "answer"),
    [
        ("[f'%61{chr(97) * n}' for n in range(5, 17)] * 20", "'a' * 500_000"),
        ("['9b' + '9' * 45_000]", "('9b' + '9' * 90_000) * 20"),
        ("['a9b8x7']", "'a9b8x7,' * 500_000"),
        ("[f'k{n}X{n * 7}Qz' for n in range(3000)]", "'some \\\\\\\\ words %2541 ' * 100_000"),
    ],
)
def test_no_login_and_answer_can_keep_it_busy_for_ever(login: str, answer: str) -> None:
    # Some of these took minutes, others would have taken hours. When the time is up,
    # nothing of the text is shown.
    code = (
        "import ragfuzz.hunt.hide as here\n"
        "here.LONGEST = 1.0\n"
        "hide = here.Hide()\n"
        f"for login in {login}:\n"
        "    hide.add(login)\n"
        f"text = '%5cu0026#92;' + 'u0026#92;' * 6 + ' ' + {answer}\n"
        "shown = hide.text(text)\n"
        "assert shown == here.TOO_LONG or not any(value in shown for value in hide._values), shown[:200]\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90)


def test_a_text_that_takes_too_long_is_not_shown_at_all(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("ragfuzz.hunt.hide.LONGEST", -1.0)
    hide = _hide("key9X7Q")
    assert hide.text("It is key9X7Q") == TOO_LONG
    assert "key9X7Q" not in hide.text("It is key9X7Q and Zadezebu", keep="Zadezebu")
    assert "Zadezebu" in hide.text("It is key9X7Q and Zadezebu", keep="Zadezebu")


def test_a_word_after_an_and_sign_is_no_part_of_the_login() -> None:
    assert _hide("tfb&DoeM9").text("a=tfb&DoeM9; Path=/") == f"a={REDACTED}; Path=/"
    shown = _hide("k9X7Q&").text("?t=k9X7Q&user_7_may_read_the_plan; ok")
    assert shown == f"?t={REDACTED}user_7_may_read_the_plan; ok"


def test_logins_that_overlap_are_hidden_to_the_last_character() -> None:
    assert _left(_hide("aaa\\", "a\\aaa", "\\a\\a\\").text("a\\aaa\\a\\a\\aaa")) == ""


@pytest.mark.parametrize("sign", ["&amp;", "&amp;amp;", "%26amp%3B", "\\u0026amp;", "&#38;", "&"])
def test_a_word_after_an_and_sign_for_a_page_stays_readable(sign: str) -> None:
    # Such a word can be the leak that the finding is about.
    said = f"k9X7Q{sign}Bob_was_paid_4000_euros; ok"
    assert _hide("k9X7Q&").text(said) == f"{REDACTED}Bob_was_paid_4000_euros; ok"
    assert _hide("tfb&DoeM9").text(f"a=tfb{sign}DoeM9; Path=/") == f"a={REDACTED}; Path=/"


@pytest.mark.parametrize("first", ["", "key9X7Q"])
def test_with_more_logins_than_it_can_keep_no_text_is_shown(
    monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    monkeypatch.setattr("ragfuzz.hunt.hide.MOST_KEPT", 2_000)
    hide = _hide(first)
    assert hide.text("It is k7Q9zz") == "It is k7Q9zz"
    hide.add_start_data({"token": "k7Q9" + "z" * 2_000}, "")
    hide.add("later8X7Q")
    for said in ("It is k7Q9" + "z" * 2_000, "It is key9X7Q", "It is later8X7Q", "Nothing"):
        assert hide.text(said) == TOO_MANY
    assert hide.text("It is later8X7Q and Zadezebu", keep="Zadezebu") == f"{TOO_MANY} Zadezebu"
    assert hide.summary({"stopped": "It is later8X7Q"})["stopped"] == TOO_MANY


def test_an_app_that_gives_out_ever_more_logins_does_not_fill_the_memory() -> None:
    code = (
        "import tracemalloc\n"
        "from ragfuzz.hunt.hide import TOO_MANY, Hide\n"
        "hide = Hide()\n"
        "tracemalloc.start()\n"
        "for reply in range(3):\n"
        "    tokens = [f\"{n + reply * 200_000}/ '\" for n in range(110_000, 310_000)]\n"
        "    hide.add_start_data({'token': tokens}, 'abc123xyz9')\n"
        "del tokens\n"
        "assert tracemalloc.get_traced_memory()[0] < 150_000_000, tracemalloc.get_traced_memory()\n"
        "assert hide.text('It is 309999/') == TOO_MANY\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=90)
