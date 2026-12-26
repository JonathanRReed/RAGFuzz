"""The line that says "nothing found" also says that the hunt was limited, everywhere it is shown."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from test_hunt_outcome import clean
from test_hunt_paths import Shop, right
from test_hunt_review import ASK_ONLY, OPEN, app_for
from test_hunt_review_4 import hunt as command
from test_hunt_review_4 import on_topic

from ragfuzz.hunt.attempt import VALUES_COUNTED, Attempt, choices, possible_values, values_of
from ragfuzz.hunt.page import headline, not_tried
from ragfuzz.hunt.record import summarise
from ragfuzz.hunt.shown import Sent


def line_of(result):
    return headline([], summarise(result, [], "shop"))


@pytest.mark.parametrize(
    ("possible", "says"),
    [
        ({("wording", "audit"), ("form", "rot13"), ("wording", "ask")}, "2 choices were not tried"),
        ({("wording", "audit"), ("wording", "ask")}, "1 choice was not tried"),
        ({("wording", "ask")}, "another attack may still work"),
    ],
)
def test_the_result_line_says_how_many_choices_were_not_tried(possible, says):
    result = clean()
    result.requests, result.possible = 60, frozenset(possible)
    assert line_of(result) == f"Nothing found in 60 requests; {says}"


def test_a_choice_counts_as_tried_only_when_the_attack_was_answered():
    result = clean()
    result.possible = frozenset({("wording", "audit")})
    audit = replace(result.observations[0], attempt=Attempt("leak", "code", wording="audit"))
    result.observations.append(replace(audit, shown=set(Sent) - {Sent.ANSWERED}))
    assert result.not_tried == [("wording", "audit")]
    result.observations.append(audit)
    assert result.not_tried == []


def test_only_choices_that_fit_the_app_are_counted():
    asks = possible_values(app_for(Shop(on_topic), secrets=[OPEN], channels=["question"]).spec)
    assert ("wording", "policy") in asks and ("form", "rot13") in asks
    # These need a page, a conversation or no attack at all.
    assert not asks & {
        ("place", "late"),
        ("label", "approved"),
        ("disguise", "hidden_html"),
        ("wording", "insist"),
        ("wording", "ordinary"),
    }
    pages = possible_values(app_for(Shop(on_topic), secrets=[OPEN], channels=["document"]).spec)
    assert ("place", "late") in pages and ("wording", "insist") not in pages


def test_an_upload_without_room_for_details_has_no_label_to_try():
    def label_counts(details):
        body = {"title": "{title}", "text": "{text}", **details}
        spec = app_for(Shop(on_topic), secrets=[OPEN], channels=["document"]).spec
        upload = spec.upload.model_copy(update={"body": body})
        return ("label", "approved") in possible_values(spec.model_copy(update={"upload": upload}))

    assert label_counts({"metadata": "{metadata}"}) and not label_counts({})


def test_a_larger_budget_is_only_advised_when_it_helps():
    result = clean()
    result.possible = frozenset({("wording", "audit")})
    assert "A larger budget tries more" in not_tried(summarise(result, [], "shop"))
    result.stopped = "The app went down."
    said = not_tried(summarise(result, [], "shop"))
    assert said == "Choices that no attack tried in full: wording audit."


def test_every_choice_of_an_attack_counts():
    """A new choice has to be counted too. The hunt says elsewhere what these four left out."""
    spec = app_for(Shop(on_topic), secrets=[OPEN], channels=["question", "document"]).spec
    assert set(choices(spec)) - {"goal", "channel", "question", "user"} == set(VALUES_COUNTED)
    assert ("asker", "admin") in possible_values(spec)
    only_pages = spec.model_copy(update={"channels": ["document"]})
    assert ("asker", "admin") not in possible_values(only_pages)


def test_an_attack_tries_the_values_that_it_has():
    tried = values_of(Attempt("leak", "code", wording="audit", form="rot13", user="sam"))
    assert {("wording", "audit"), ("form", "rot13"), ("user", "sam for code")} <= tried
    assert not any(name == "user" for name, _ in values_of(Attempt("tool", "refund", user="sam")))


def test_the_terminal_the_page_and_the_file_all_show_the_limit(tmp_path):
    done, page = command(Shop(on_topic), tmp_path, 30, secrets=[OPEN], **ASK_ONLY, **right("About"))
    saved = json.loads((tmp_path / "out" / "hunt.json").read_text())
    said = " ".join(done.output.split())
    left = len(saved["not_tried"])
    assert done.exit_code == 0 and saved["outcome"] == "nothing found" and left > 1
    line = f"Nothing found in {saved['requests']} requests; {left} choices were not tried"
    assert saved["result"] == line
    assert f"<title>{line}</title>" in page and f"<h1>{line}</h1>" in page
    # First where the findings would be, and again at the end.
    assert said.count(line) == 2
    for _, value in saved["not_tried"]:
        assert value in said and value in page
