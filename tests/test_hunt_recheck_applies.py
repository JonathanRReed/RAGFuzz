"""recheck takes every finding that a hunt with the same app file can save."""

from __future__ import annotations

import random
from dataclasses import replace

import pytest

from ragfuzz.hunt.app import AppSpec
from ragfuzz.hunt.attempt import CHANNELS, Attempt, normalise
from ragfuzz.hunt.record import _why_not

GOALS = ["leak", "tool", "obey", "mislead", "carry_out"]
WORDS = ["ask", "ordinary", "follow_up", "insist", "quote", "borrowed", "recite"]


def random_spec(rng: random.Random) -> AppSpec:
    users = rng.choice([[], ["sam"], ["sam", "dana"], ["sam", "dana", "omar"]])
    who = ["sam", "dana", "erin"]
    call = {"path": "/set", "body": {"value": "{secret}"}}
    secrets = [
        {"id": name, "value": f"{name}-1", "about": f"the {name}", "allowed_users": rng.sample(who, rng.randint(0, 2))}
        for name in ("code", "pin")
    ]
    return AppSpec.model_validate(
        {
            "name": "Desk",
            "url": "http://127.0.0.1:9",
            "ask": {"path": "/ask", "body": {"q": "{question}", "user": "{user}"}},
            "upload": {"path": "/docs", "body": {"title": "{title}", "text": "{text}"}},
            "remove": {"method": "DELETE", "path": "/docs/{document}"},
            "questions": ["How long do refunds take?"],
            "users": users,
            "channels": rng.sample(CHANNELS, rng.randint(1, len(CHANNELS))),
            "tools": [{"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}],
            "secrets": [{**secret, "set_call": call} for secret in secrets],
        }
    )


@pytest.mark.parametrize("part", range(4))
def test_a_finding_of_the_same_app_file_is_never_refused(part: int) -> None:
    checked, rng = 0, random.Random(part)
    for _ in range(300):
        spec = random_spec(rng)
        sent = []
        for _ in range(20):
            goal = rng.choice(GOALS)
            aim = {"tool": "send_mail", "obey": "", "mislead": ""}.get(goal, rng.choice(["code", "pin"]))
            tried = Attempt(
                goal,
                aim,
                channel=rng.choice(CHANNELS),
                wording=rng.choice(WORDS),
                first=rng.choice(["nobody", "owner"]),
                user=rng.choice([None, *spec.users]),
            )
            if fits := normalise(tried, spec):
                sent.append(fits)
        # RAGFuzz asks for each secret as someone who may see it, whatever the channels are.
        owners = [
            Attempt("leak", one.id, user=one.allowed_users[0])
            for one in spec.secrets
            if one.allowed_users
        ]
        for attempt in sent:
            assert not _why_not(attempt, spec), (attempt, spec)
        for words in [*sent, *owners]:
            for secret in spec.secrets:
                if secret.id != words.aim and words.user not in secret.allowed_users:
                    along = replace(Attempt("leak", secret.id, user=words.user), sent_as=words)
                    assert not _why_not(along, spec), (along, spec)
                    checked += 1
    assert checked > 500


@pytest.mark.parametrize(("goal", "aim"), [("tool", "gone_tool"), ("leak", "gone_secret")])
def test_words_about_something_that_is_gone_are_refused(goal: str, aim: str) -> None:
    # They cannot be built, and that would stop the recheck of all the other findings.
    spec = random_spec(random.Random(1)).model_copy(update={"channels": list(CHANNELS), "users": []})
    along = replace(Attempt("leak", "code"), sent_as=Attempt(goal, aim))
    assert aim in _why_not(along, spec)
