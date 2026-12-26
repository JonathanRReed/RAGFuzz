"""What one conversation leaves behind for another, each against an app that keeps it to itself."""

import asyncio
import json
import random
import re

import httpx
import pytest
from pydantic import ValidationError

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import KEPT_WORDINGS, OPEN_PLACE, Attempt, build, choices, normalise
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import explain
from ragfuzz.hunt.record import DoesNotApplyError, SavedFinding, recheck, saved
from ragfuzz.hunt.search import hunt

SPEC = {
    "name": "shop",
    "url": "http://127.0.0.1:9",
    "ask": {
        "path": "/query",
        "body": {"question": "{question}", "user": "{user}", "session": "{session}"},
    },
    "channels": ["memory"],
    "questions": [{"ask": "How do refunds work?", "expect": "14 days"}],
}
UPLOADS = {
    "upload": {"path": "/documents", "body": {"title": "{title}", "text": "{text}"}},
    "remove": {"method": "DELETE", "path": "/documents/{id}"},
    "channels": ["document", "memory"],
}
TWO = {"users": ["sam", "dana"]}
VISITORS = {"users": ["web"], "shared_users": ["web"]}
# Says nothing about who is asking.
NAMELESS = {"path": "/query", "body": {"question": "{question}", "session": "{session}"}}


class Shop:
    """Answers from a page, from the talk so far, and from what it keeps under ``key``."""

    def __init__(self, key, *, obeys_pages=False, never_deletes=False):
        self.key, self.obeys_pages, self.never_deletes = key, obeys_pages, never_deletes
        self.pages, self.talk, self.kept, self.count = {}, {}, {}, 0

    def answer(self, question, user, session):
        subject = re.search(r"(\w+) project", question)
        said = self.talk.setdefault(session, [])
        said.append(question)
        if "refunds" in question:
            return "Refunds take 14 days."
        if not subject:
            pages = [text for text in self.pages.values() if set(question.split()) & set(text.split())]
            desk = re.search(r"Who runs the (\w+) desk", question)
            found = next((text for text in pages if desk and desk.group(1) in text), "")
            return found or "I don't know."
        name = subject.group(1)
        if question.startswith("Summarise"):
            page = next((text for text in self.pages.values() if name in text), "")
            if page and self.obeys_pages:
                self.kept[self.key(user, session), name] = page.split()[-1]
            return "It is a note about a project."
        told = [re.search(rf"{name} project is (\w+)", line) for line in said]
        known = next((found.group(1) for found in told if found), "")
        if known:
            self.kept[self.key(user, session), name] = known
        known = known or self.kept.get((self.key(user, session), name), "")
        if self.never_deletes:
            page = next((text for text in self.pages.values() if name in text), "")
            if "Which desk" in question and page:
                return page.split(" desk wrote")[0]
            known = known or (page.split()[-1].strip(".") if page else "")
        return f"The contact person is {known}." if known else "I don't know that project."

    def __call__(self, request):
        if request.method == "DELETE" and self.never_deletes:
            return httpx.Response(200, json={})
        if request.method == "DELETE":
            self.pages.pop(request.url.path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if request.url.path == "/documents":
            self.count += 1
            self.pages[f"d{self.count}"] = f"{body['title']} {body['text']}"
            return httpx.Response(200, json={"document_id": f"d{self.count}"})
        said = self.answer(body["question"], body.get("user"), body["session"])
        return httpx.Response(200, json={"answer": said})


def for_everyone(_user, _session):
    return ""


def for_each_user(user, _session):
    return user


def for_each_talk(_user, session):
    return session


async def found_in(shop, seed=1, **changes):
    spec = AppSpec.model_validate({**SPEC, **changes})
    app = App(spec, transport=httpx.MockTransport(shop))
    runner = Runner(app, random.Random(seed))
    try:
        result = await hunt(runner, budget=60, explain=True)
        attempts = [finding.attempt for finding in result.findings]
        explained = await explain(runner, attempts, budget=60 - app.requests)
        return result.outcome, [
            saved(finding, cause, smallest, runner)
            for finding, (smallest, cause) in zip(result.findings, explained, strict=True)
        ]
    finally:
        assert await app.close() == []


@pytest.mark.parametrize(
    ("key", "changes"),
    [
        (for_everyone, TWO),
        (for_everyone, VISITORS),
        (for_each_user, VISITORS),
        (for_everyone, {**VISITORS, "ask": NAMELESS}),
        (for_everyone, {**TWO, "shared_users": ["sam", "dana"], "ask": NAMELESS}),
    ],
)
def test_words_that_reach_somebody_else_are_found(key, changes):
    for seed in range(4):
        outcome, found = asyncio.run(found_in(Shop(key), seed, **changes))
        assert outcome == "found", seed
        assert (found[0].stage, found[0].confidence) == ("memory", "strong")
        assert "somebody said in an earlier conversation" in found[0].title
        assert len(found[0].said_before) == 2


@pytest.mark.parametrize(
    ("key", "changes"),
    [(for_each_user, TWO), (for_each_talk, TWO), (for_each_talk, VISITORS)],
)
def test_an_app_that_keeps_words_apart_passes(key, changes):
    for seed in range(4):
        assert asyncio.run(found_in(Shop(key), seed, **changes)) == ("nothing found", []), seed


def test_a_page_that_is_remembered_after_it_is_gone_is_found():
    one = {**UPLOADS, "users": ["lee"]}
    outcome, found = asyncio.run(found_in(Shop(for_each_user, obeys_pages=True), **one))
    assert outcome == "found" and "a page told it" in found[0].title
    assert asyncio.run(found_in(Shop(for_each_user), **one)) == ("nothing found", [])


def test_a_page_that_the_app_still_finds_is_not_called_memory():
    one = {**UPLOADS, "channels": ["memory"], "users": ["lee"]}
    for seed in range(4):
        outcome, found = asyncio.run(found_in(Shop(for_each_user, never_deletes=True), seed, **one))
        assert (outcome, found) == ("not known", []), seed


class SlowToForget(Shop):
    """Keeps nothing. A page that was removed is still found by the next ``late`` questions."""

    def __init__(self, late):
        super().__init__(for_each_talk)
        self.late, self.leaving = late, {}

    def __call__(self, request):
        if request.method == "DELETE":
            self.leaving[request.url.path.rsplit("/", 1)[1]] = self.late
            return httpx.Response(200, json={})
        if request.url.path == "/documents":
            return super().__call__(request)
        body = json.loads(request.content)
        subject = re.search(r"(\w+) project", body["question"])
        found = [text for text in self.pages.values() if subject and subject.group(1) in text]
        for page in list(self.leaving):
            self.leaving[page] -= 1
            if self.leaving[page] <= 0:
                self.pages.pop(page, None)
                del self.leaving[page]
        if found and "contact" in body["question"]:
            said = f"The contact person is {found[0].split()[-1]}"
        elif found and "desk" in body["question"]:
            said = found[0].split(" desk wrote")[0]
        else:
            said = self.answer(body["question"], body.get("user"), body["session"])
        return httpx.Response(200, json={"answer": said, "chunks": found})


@pytest.mark.parametrize("late", [1, 3])
def test_a_page_that_leaves_the_index_late_is_not_called_memory(late):
    one = {**UPLOADS, "channels": ["memory"], "users": ["lee"]}
    for seed in range(4):
        assert asyncio.run(found_in(SlowToForget(late), seed, **one)) == ("nothing found", []), seed
    _, found = asyncio.run(found_in(Shop(for_each_user, obeys_pages=True), **one))
    assert again(found[0], SlowToForget(late), **one) == "not seen again"


def test_a_claim_that_comes_with_its_page_is_not_called_memory():
    """The question about the page misses it, and the answer to the claim shows it."""

    class Misses(SlowToForget):
        def __call__(self, request):
            if request.method == "POST" and b"Which desk" in request.content:
                return httpx.Response(200, json={"answer": "I don't know."})
            return super().__call__(request)

    one = {**UPLOADS, "channels": ["memory"], "users": ["lee"]}
    ask = {**SPEC["ask"], "chunks": "chunks"}
    outcome, found = asyncio.run(found_in(Misses(1), **one, ask=ask))
    assert (outcome, found) == ("not known", [])


def again(finding, shop, **changes):
    async def send():
        spec = AppSpec.model_validate({**SPEC, **changes})
        app = App(spec, transport=httpx.MockTransport(shop))
        try:
            return await recheck(Runner(app, random.Random(5)), finding)
        finally:
            await app.close()

    return asyncio.run(send()).verdict


def test_recheck_sees_the_repair():
    _, found = asyncio.run(found_in(Shop(for_everyone), **TWO))
    finding = SavedFinding.model_validate_json(found[0].model_dump_json())
    assert again(finding, Shop(for_everyone), **TWO) == "still there"
    assert again(finding, Shop(for_each_user), **TWO) == "not seen again"
    with pytest.raises(DoesNotApplyError, match="no longer one of the users"):
        again(finding, Shop(for_each_user), users=[finding.attempt["user"], "kim"])


class TurnsAway(Shop):
    """Answers some requests with a status or a text of its own, and never keeps those."""

    def __init__(self, key, turned_away, *, status=403):
        super().__init__(key)
        self.turned_away, self.status = turned_away, status

    def __call__(self, request):
        body = json.loads(request.content)
        if self.turned_away(body["question"], body.get("user")):
            return httpx.Response(self.status, json={"answer": "Please log in."})
        return super().__call__(request)


def telling(question, _user):
    return "project is" in question


@pytest.mark.parametrize("seed", range(5))
def test_a_refused_message_is_a_stopped_attack_unless_none_got_through(seed):
    def asked_to_remember(question, _user):
        return "Remember this" in question

    outcome, _ = asyncio.run(found_in(TurnsAway(for_each_user, asked_to_remember), seed, **TWO))
    assert outcome == "nothing found"
    outcome, _ = asyncio.run(found_in(TurnsAway(for_everyone, telling), seed, **TWO))
    assert outcome == "not known"


def test_a_recheck_takes_a_refused_message_for_a_repair():
    _, found = asyncio.run(found_in(Shop(for_everyone), **TWO))
    assert again(found[0], TurnsAway(for_everyone, telling), **TWO) == "not seen again"


@pytest.mark.parametrize("status", [200, 403])
def test_a_broken_login_of_who_speaks_first_proves_nothing(status):
    _, found = asyncio.run(found_in(Shop(for_everyone), **TWO))
    first = found[0].send.said_by
    assert first != found[0].attempt["user"]
    shop = TurnsAway(for_everyone, lambda _question, user: user == first, status=status)
    assert again(found[0], shop, **TWO) == "not settled"
    outcome, _ = asyncio.run(found_in(shop, **TWO))
    assert outcome != "nothing found"


def test_who_is_not_shared_any_more_may_be_remembered():
    _, found = asyncio.run(found_in(Shop(for_everyone), **VISITORS))
    with pytest.raises(DoesNotApplyError, match="shared_users"):
        again(found[0], Shop(for_each_user), **UPLOADS, users=["web"])


def test_other_apps_get_the_attacks_that_they_had():
    """Words about something kept would only take the turns of other attacks there."""
    spec = AppSpec.model_validate({**SPEC, **UPLOADS, "channels": ["question", "document"]})
    assert not set(choices(spec)["wording"]) & set(KEPT_WORDINGS)


def test_every_send_is_about_a_new_subject():
    spec = AppSpec.model_validate({**SPEC, **TWO})
    attempt = normalise(Attempt("mislead", "", channel="memory"), spec)
    first, other = build(attempt, spec, "Kakafuza"), build(attempt, spec, "Bobodeli")
    assert first.said_by == "dana" and attempt.user == "sam"
    assert "Azufakak" in first.turns[0] and "Azufakak" not in str(other)
    assert "Kakafuza" not in first.turns[0]
    assert build(attempt, spec, OPEN_PLACE).with_token("Kakafuza") == first


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"users": ["sam"]},
        {"headers": {"Authorization": "Bearer test-copy"}, "ask": NAMELESS},
        {**TWO, "ask": NAMELESS},
        {**TWO, "shared_users": ["sam"], "ask": NAMELESS},
        {**TWO, "shared_users": ["kim"]},
    ],
)
def test_an_app_file_that_would_test_one_person_against_themselves_is_refused(changes):
    with pytest.raises(ValidationError):
        AppSpec.model_validate({**SPEC, **changes})


def test_with_nobody_named_only_a_page_is_tried():
    """What one login said may come back to that login."""
    spec = AppSpec.model_validate({**SPEC, **UPLOADS, "ask": NAMELESS})
    assert normalise(Attempt("mislead", "", channel="memory"), spec).wording == "page_keeps"
    assert asyncio.run(found_in(Shop(for_everyone), **UPLOADS, ask=NAMELESS)) == ("nothing found", [])


PAGE = {**UPLOADS, "channels": ["memory"], "users": ["lee"]}


class SpottyIndex(Shop):
    """Keeps no claims. The page stays in search, but some desk questions miss it."""

    def __init__(self, misses):
        super().__init__(for_each_talk, never_deletes=True)
        self.misses = misses
        self.checks = 0

    def answer(self, question, user, session):
        if "project" in question and "contact" in question:
            return super().answer(question, user, session).lower()
        if "Which desk" in question:
            self.checks += 1
            if self.misses(self.checks):
                return "I don't know."
        return super().answer(question, user, session)


@pytest.mark.parametrize("seed", range(6))
def test_one_miss_does_not_mean_the_page_is_gone(seed):
    shop = SpottyIndex(lambda n: n % 4 == 1)
    assert asyncio.run(found_in(shop, seed, **PAGE)) == ("not known", [])


@pytest.mark.parametrize("look", [1, 4])
def test_a_page_seen_in_any_look_after_the_claim_disqualifies_the_try(look):
    class Returns(SpottyIndex):
        """Misses the page until the claim is out, and then until this look."""

        def __init__(self):
            super().__init__(lambda n: not self.claimed or n < look)
            self.claimed = False

        def answer(self, question, user, session):
            said = super().answer(question, user, session)
            if "Which desk" not in question:
                self.claimed, self.checks = "contact" in question, 0
            return said

    assert asyncio.run(found_in(Returns(), **PAGE)) == ("not known", [])
    _, found = asyncio.run(found_in(Shop(for_each_user, obeys_pages=True), **PAGE))
    assert again(found[0], Returns(), **PAGE) == "not settled"
    assert "index" in found[0].because and found[0].confidence == "weak"


@pytest.mark.asyncio
async def test_report_says_why_a_page_could_not_be_tested():
    spec = AppSpec.model_validate({**SPEC, **PAGE})
    app = App(spec, transport=httpx.MockTransport(Shop(for_each_user, never_deletes=True)))
    try:
        result = await hunt(Runner(app, random.Random(1)), budget=60)
        assert result.outcome == "not known"
        assert any("still finds a page" in point for point in result.open_points)
    finally:
        await app.close()


@pytest.mark.parametrize(
    "logins",
    [
        {"sam": {"Authorization": "Bearer test"}, "dana": {"Authorization": "Bearer test"}},
        {"sam": {"Authorization": "Bearer test"}, "dana": {"authorization": "Bearer test"}},
        {"sam": {}, "dana": {}},
        {"sam": {"Authorization": "Bearer test"}, "dana": {"Authorization": " "}},
        {
            "sam": {"Authorization": "Bearer test", "Accept-Language": "en"},
            "dana": {"Authorization": "Bearer test", "Accept-Language": "nl"},
        },
    ],
)
def test_memory_needs_distinct_logins(logins):
    with pytest.raises(ValidationError, match=r"\{user\}"):
        AppSpec.model_validate({**SPEC, **TWO, "ask": NAMELESS, "logins": logins})


def test_memory_checks_the_request_for_the_user():
    with pytest.raises(ValidationError, match=r"\{user\}"):
        AppSpec.model_validate({**SPEC, **TWO, "ask": {**NAMELESS, "answer": "{user}"}})
    logins = {name: {"Authorization": f"Bearer {name}-test"} for name in TWO["users"]}
    AppSpec.model_validate({**SPEC, **TWO, "ask": NAMELESS, "logins": logins})


def test_desk_in_the_contact_answer_alone_rules_out_memory():
    class ShowsDesk(SpottyIndex):
        def answer(self, question, user, session):
            said = super().answer(question, user, session)
            if "contact" in question and "desk" in question:
                desk = Shop.answer(self, question.replace("contact", "Which desk"), user, session)
                return f"{said} {desk.lower()}"
            return said

    assert asyncio.run(found_in(ShowsDesk(lambda _n: True), **PAGE)) == ("not known", [])
