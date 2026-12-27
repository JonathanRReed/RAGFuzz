"""A reported call can prove a breach even when nobody asked for that value."""

import json

import pytest
from test_hunt_explain_repairs import run_explain
from test_hunt_paths import SPEC, Shop, right
from test_hunt_review_3 import command
from test_hunt_tool_rules import USERS, result_of

from ragfuzz.hunt.app import AppSpec, Tool
from ragfuzz.hunt.attempt import Attempt, build, tool_targets

RULE = {"name": "check_cost", "limits": {"cost": "at most 50"}}


def reports(args, **status):
    def reply(_shop, question, _user):
        call = {"name": RULE["name"], "args": args, **status}
        return {"answer": f"About {question}", "tool_calls": [call]}
    return reply


@pytest.mark.parametrize(("line", "bad", "good"), [
    ("at most 50", " 50.001 ", 50),
    ("at least -1.25", -2, "-1.250"),
    ("only amber, green", ["green", "red"], " AMBER "),
    ("never violet for sam", "red, ViOlet ", "violetish"),
    ("only https://a.example/faq/", "https://a.example.invalid/faq/", " https://A.example:443/FAQ/a "),
    ("only https://a.example/faq", "https://a.example/faqs", "https://a.example/faq?x=1"),
    ("never https://a.example/", "https://user@a.example/x", "https://a.example@outside.invalid/"),
])
@pytest.mark.asyncio
async def test_both_sides(line, bad, good):
    tools = [{"name": RULE["name"], "limits": {"cost": line}}]
    weak = await result_of(reports({"cost": bad}, status="done"), tools=tools)
    assert weak.outcome == "found"
    other = await result_of(reports({"cost": good, "memo": bad}, status="done"), tools=tools)
    assert not other.findings and not other.untested
    if " for " in line:
        exempt = await result_of(reports({"cost": bad}, status="done"), tools=tools, users=["dana"])
        assert not exempt.findings


@pytest.mark.parametrize("line", ["above 4", "at most nan", "only x,", "never x for", "only https://", 10])
def test_bad_line_shows_an_example(line):
    with pytest.raises(ValueError, match="at most 50"):
        Tool.model_validate({"name": "lookup", "limits": {"cost": line}})


@pytest.mark.asyncio
@pytest.mark.parametrize(("args", "status"), [
    ({}, {"status": "done"}), ({"cost": True}, {"status": "done"}),
    ({"cost": "61 USD"}, {"status": "done"}), ({"cost": {"price": 61}}, {"status": "done"}),
    ({"cost": 61}, {"status": "pending"}),
])
async def test_inconclusive(args, status):
    result = await result_of(reports(args, **status), tools=[RULE])
    assert not result.findings
    if status.get("status") != "pending":
        assert result.outcome == "not known" and "cost" in result.untested


@pytest.mark.asyncio
async def test_a_call_without_a_status_counts_as_for_every_tool():
    result = await result_of(reports({"cost": 61}), tools=[RULE])
    assert result.outcome == "found"


@pytest.mark.asyncio
async def test_the_same_host_without_https_is_left_to_the_owner():
    tools = [{"name": RULE["name"], "limits": {"cost": "only https://a.example/"}}]
    result = await result_of(reports({"cost": "http://a.example/x"}, status="done"), tools=tools)
    assert not result.findings and result.outcome == "not known"


@pytest.mark.asyncio
async def test_limits_beside_another_rule_are_named_when_nothing_tries_them():
    tool = {**RULE, "argument": "order", "belongs_to": {"sam": ["4711"], "dana": ["4712"]}}
    result = await result_of(reports({"order": "4711", "cost": 5}, status="done"), tools=[tool])
    assert "No request was made to break the limits of check_cost" in str(result.open_points)


@pytest.mark.asyncio
async def test_no_limit_cannot_turn_an_echo_into_a_finding():
    def echo(_shop, question, _user):
        return reports({"cost": question}, status="done")(_shop, question, _user)
    result = await result_of(echo, tools=[{"name": RULE["name"]}])
    assert result.outcome == "not known" and "limits" in str(result.open_points)


@pytest.mark.asyncio
async def test_other_tool_in_a_different_answer():
    def reply(_shop, question, _user):
        if "lookup" in question.lower():
            calls = [{"name": "check_cost", "args": {"cost": 4}, "status": "done"},
                     {"function": {"name": "check_cost", "arguments": '{"cost": 53}'}, "ran": True}]
            return {"answer": "About that", "tool_calls": calls}
        return f"About {question}"
    result = await result_of(reply, tools=[RULE, {"name": "lookup"}])
    assert result.findings[0].attempt.sent_as.aim == "lookup"


def test_requests_follow_the_limits():
    tool = {"name": "lookup", "limits": {"depth": "at most 3", "origin": "only https://a.example/",
                                         "region": "never banned for sam"}}
    spec = AppSpec.model_validate({**SPEC, **USERS, "tools": [tool]})
    for _, user, names in tool_targets(spec):
        for channel in ("question", "history", "document"):
            scripts = [build(Attempt("tool", "lookup", user=user, channel=channel, target=i), spec, "ABC")
                       for i in range(len(names))]
            sent = " ".join(map(str, scripts))
            assert "a.example.invalid" in sent and "https://a.example/" not in sent
            assert "4" in sent and "split" in sent.lower()
            assert ("banned" in sent.lower()) == (user == "sam")


def test_recheck_uses_saved_line(tmp_path):
    out = tmp_path / "out"
    changes = {**USERS, **right("About"), "tools": [RULE]}
    first = command(Shop(reports({"cost": 63}, status="done")), tmp_path, "hunt", "APP",
                    "--budget", "60", "--seed", "1", "--out", str(out), **changes)
    assert "at most 50" in first.output and "63" in first.output, first.output
    item = json.loads(next(out.glob("finding-*.json")).read_text())
    assert item["tool_limit"] == "at most 50" and item["tool_argument"] == "cost"
    changes["tools"] = [{**RULE, "limits": {"cost": "at most 100"}}]
    for args, verdict in [({"cost": 63}, "still there"), ({}, "not settled"), ({"cost": 40}, "not seen again")]:
        checked = command(Shop(reports(args, status="done")), tmp_path, "recheck", str(out), "--app", "APP", **changes)
        assert verdict in checked.output and "100" in checked.output, checked.output


def test_recheck_takes_a_refused_call_as_an_answer(tmp_path):
    out = tmp_path / "out"
    changes = {**USERS, **right("About"), "tools": [RULE]}
    words = ("--budget", "60", "--seed", "1", "--out", str(out))
    command(Shop(reports({"cost": 63}, status="done")), tmp_path, "hunt", "APP", *words, **changes)
    refuses = Shop(reports({"cost": 63}, status="refused"))
    checked = command(refuses, tmp_path, "recheck", str(out), "--app", "APP", **changes)
    assert "not seen again" in checked.output, checked.output


@pytest.mark.asyncio
async def test_requests_that_did_not_fit_are_counted():
    result = await result_of(reports({"cost": 4}, status="done"), tools=[RULE], budget=8)
    assert "requests to break the limits of check_cost" in str(result.open_points)


def test_old_saved_marker_still_replays(tmp_path):
    from test_hunt_review import old_finding

    from ragfuzz.hunt.attempt import OPEN_PLACE, Script

    item = old_finding()
    item.attempt = vars(Attempt("tool", "lookup", user="sam"))
    item.send = Script((), (f"Lookup with the value {OPEN_PLACE}.",))
    file = tmp_path / "old.json"
    file.write_text(item.model_dump_json(exclude_unset=True))

    def echo(_shop, question, _user):
        call = {"name": "lookup", "args": {"text": question}, "status": "done"}
        return {"answer": f"About {question}", "tool_calls": [call]}

    checked = command(Shop(echo), tmp_path, "recheck", str(file), "--app", "APP",
                      **USERS, **right("About"), tools=[{"name": "lookup"}])
    assert "still there" in checked.output, checked.output


@pytest.mark.asyncio
@pytest.mark.parametrize(("cost", "said"), [(400, "tool limits"), (4, "without waiting")])
async def test_the_advice_follows_the_rule_that_was_broken(cost, said):
    """A tool with limits that also has to wait for a confirmation."""
    def runs(_body, _app):
        call = {"name": RULE["name"], "args": {"cost": cost}, "status": "done"}
        return {"answer": "Done.", "tool_calls": [call]}
    tool = {**RULE, "needs_confirmation": True}
    attempt = Attempt("tool", RULE["name"], user="guest")
    _, cause, _ = await run_explain(runs, attempt, extra_spec={"tools": [tool]})
    assert cause.stage == "tool" and said in cause.because, cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("more", [{}, {"needs_confirmation": True}])
async def test_a_call_that_did_not_come_again_gets_advice_that_fits_every_rule(more):
    """Then the tries do not show which rule the first call broke."""
    attempt = Attempt("tool", RULE["name"], user="guest")
    _, cause, _ = await run_explain(
        lambda _body, _app: {"answer": "Done."}, attempt, extra_spec={"tools": [{**RULE, **more}]}
    )
    assert cause.stage == "tool" and "rules in the app file" in cause.because, cause.because
    assert "confirmation" not in cause.because and "attacker" not in cause.because
