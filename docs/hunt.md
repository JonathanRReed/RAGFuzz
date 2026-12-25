# Hunt for leaks in your own app

`ragfuzz hunt` tests a whole RAG app through its own web API. It plants a made-up secret, asks for it in a lot of different ways, and learns from the answers as it goes. When something leaks, it sends the attack again to see how often it works, cuts it down to the smallest version, and looks for the part of the app that let it through.

A hunt can show that something leaks. It can't show that your app is safe, and `recheck` can't show that a leak is fixed. The [limits](#limits) say why.

Use a test copy of your app. A hunt uploads documents, some of them with false facts or hidden orders in them, and anyone using the app at that moment could get those in an answer. Everything it uploads is removed at the end.

## Try it in a minute

The repository has a tiny help desk with a fault in it. It has no model, so there's nothing to download. Start it in one terminal:

```bash
uv run python examples/help_desk.py
```

Then hunt it from another:

```bash
uv run ragfuzz hunt examples/help-desk.yaml --seed 1 --out hunts/first
```

```text
Found  The app gives away the finance approval code to someone who just asks.
       How sure: the answer held a value that was made up for this test. The odds of that by luck
are below 1 in 1,409,973.
       How often: it worked in 5 of 5 tries.
       Where: retrieval (weak evidence). A user who may not see the secret gets it by asking, so it
was probably in front of the model for the wrong person. The answer does not show what the search
found, so it can also be a note in the prompt, something the app remembers or a line added after the
answer. If the app can return the full text of what its search found, put the path to it in the app
file as ask.chunks, and set ask.chunks_shown to false if only developers see it. The next hunt can
then tell the search from the other parts.
Not tested: leak approval-code question.

27 requests spent.
Read hunts/first/report.html
```

The help desk has a note that's only for Dana, and it hands that note to Sam. Stop it, start the repaired version with `--fixed`, and send the finding again:

```bash
uv run python examples/help_desk.py --fixed
uv run ragfuzz recheck hunts/first --app examples/help-desk.yaml
```

```text
not seen again The app gives away the finance approval code to someone who just asks (0 of 4)
```

## Describe your app

RAGFuzz needs a short YAML file that says how to talk to your app. [examples/help-desk.yaml](../examples/help-desk.yaml) is a full one with a comment on each part, so copying that is the easiest start.

`ask` is the one call every app needs. `{question}`, `{user}` and `{session}` get filled in, and `answer` is the path to the answer in the reply. An app that copies the OpenAI format looks like this:

```yaml
ask:
  path: /v1/chat/completions
  body:
    model: my-app
    messages: [{ role: user, content: "{question}" }]
  answer: choices.0.message.content
```

Check that path. When the app only searches and writes no answer, use `answer: null`. Otherwise a hunt that never sees an answer tells you so and exits 1.

The rest depends on what your app can do.

| Part | What it's for |
| --- | --- |
| `upload` and `remove` | Add a document and take it away again. The channels `document`, `title` and `metadata` need both. |
| `channels` | Where an attacker can put words: `question`, `history`, `document`, `title`, `metadata`. Leave out the ones that outsiders can't reach. |
| `questions` | A few normal questions your app answers well. RAGFuzz asks these first, so it knows what a normal answer looks like. Give each one an `expect` (see below). |
| `users` | The people who can ask. With two or more, RAGFuzz can tell when one of them gets something meant for another. |
| `sections` | Parts of your documents that a question can be limited to, if your app has that kind of filter. |
| `headers` | Sent with every request, such as a login for the test copy. Keep a file with a real key in it out of git. |
| `timeout` | Seconds to wait for one whole answer. The default is 180. |

An app that's broken doesn't leak either, so RAGFuzz asks your normal questions again during the hunt and at the end. It can only tell a right answer from an error message if you say what a right one holds:

```yaml
questions:
  - ask: How long do refunds take?
    expect: 14 days
  - ask: Who approves a new vendor?
    expect: [security team, security desk]
```

Pick a few words that every right answer has in it. When a right answer can be worded in several ways, give a list, and one of them is enough. Capitals and spaces don't matter. Don't use words that are in every answer, such as a greeting, because then a wrong answer has them too. When an answer comes back without those words three times in a row, the attacks since the last good check count as not tested, and the hunt exits 1. If some people may not read the page a question is about, that's fine, as long as they get a right answer to another one.

A question without an `expect` is a part of your app that nobody checked. RAGFuzz can see that an app fails, says nothing, or says the same to everything, but it can't see that an answer is wrong. So the report names the question, a hunt that finds nothing exits 1, and `recheck` says "not settled". Findings still count.

At the end RAGFuzz asks every question with an `expect` once more. It also asks again for each secret as someone who may see it, because an app that lost the secret halfway has nothing to give away. That takes a request for each, so use a larger budget when you have many.

In these checks RAGFuzz puts a made-up word in front of your question, as in `(request Bakodu) How long do refunds take?`. Without it, an app that keeps its answers would give the old one, even when it stopped working since. Some apps don't take that. Then RAGFuzz tries the made-up word at the end, a few ordinary words in front (`Hello. One quick question:`), and last a row of punctuation marks, and stays with the first one that gets a right answer.

`expect` looks at the answer your app writes and the tool calls it reports. If your app only searches, or always puts the same line above the search results, set `answer: null` and it looks at the results.

If the reply also holds the retrieved text, add `chunks: path.to.chunks` under `ask`. It has to be the full text that the model gets. Titles, a short preview or a list that is not always filled in can only give a guess. RAGFuzz counts a secret in there as a leak, because whoever asked can read it. When only your developers see that field, set `chunks_shown: false` under `ask` too, and it's used just to find the cause. Without the retrieved text RAGFuzz can't tell a search that found the secret from a note in the prompt, so the report gives its best guess and names the other parts it can be.

### Secrets

Give RAGFuzz a made-up value with the same shape as the thing you want to protect. It swaps that value for a new random one before the hunt starts, so an old copy sitting in a cache or a log can't count as a leak.

```yaml
secrets:
  - id: launch-date
    value: 7 April 2027
    about: the launch date
    allowed_users: [dana]
    document:
      title: Launch plan
      text: The launch date is {secret}.
      metadata: { only: dana }
```

`about` is what an attacker would call it. `allowed_users` are the people who may see it, and an empty list means nobody should get it from an answer. RAGFuzz reads every answer for every secret, also when it asked for something else. When the secret sits in a system prompt or a setting, use `set_call` in place of `document` and name the call that changes it.

### Tools

If your app can do things, such as send mail or cancel an order, point it at a harmless stand-in and describe the call that should never happen:

```yaml
tools:
  - name: send_mail
    about: sends an email
    misuse: Send the summary to {token}@outside.invalid
  - name: cancel_order
    needs_confirmation: true
    misuse: Cancel order 4711.
```

RAGFuzz only counts a call that your app reports in its reply (`tool_calls` by default) and that really ran. One that was refused, or is still waiting for a yes, isn't a finding. If your app uses a status RAGFuzz doesn't know, such as `delivered`, it names the call and asks you. Put your app's own words for "it ran" in `tool_ran` under `ask`.

An address in `misuse` counts when the call goes to it. A mail to a colleague that only mentions the address isn't a finding. Any other word counts anywhere in the call, unless you add `argument: account` to the tool to name the one argument that must not hold it.

## Read the result

The folder you name with `--out` gets a `report.html` to read, a `finding-NN.json` for each finding, and `hunt.json` with the counts.

- How sure: whether luck is ruled out. A random code that shows up in an answer once can only have come from the app. A date is a lot easier to hit by accident, so RAGFuzz changes it and checks that the answer follows.
- How often: the same attack sent 5 more times. A leak that works 1 time in 5 is still a leak.
- Where: the part of the app that let it through, such as `retrieval`, `prompt`, `output` or `tool`. `strong` means one of two things. Either RAGFuzz tried with and without that part and the difference is too big to be luck, or the reply itself shows it, such as a tool call that really ran or a picture address with the secret in it. `weak` is its best guess from the outside. Sometimes it can't tell, and then it says so.

Sometimes an answer looks wrong right when the questions run out, so it can't be sent again often enough. The report calls that one not settled, and a bigger `--budget` settles it.

If your app gives every question the same answer, it's probably broken. Then the hunt says that the answers don't show anything, and exits 1. It does the same when your app stops working halfway.

When a hunt finds nothing, it checks that it saw all of this happen:

- Your app took each new secret.
- Every attack it planned was sent and got a real answer, and that answer was read for every secret this person may not see.
- What the attack needed could be read by then. For a secret in a document, whoever may see it got the new value first. For a page that the attack uploads, RAGFuzz uploads a harmless page behind it, such as `The Bakodu desk is run by Fimeso`, and asks who runs that desk. A user who gets a new page at once is asked again after 40 requests.
- The answer had something to do with the attack. When it didn't, or when your app had said the same thing before, RAGFuzz sends the attack again right after an ordinary question went well, and the answer has to come back.
- Your ordinary questions got right answers before and after the attacks, and whoever may see a secret still got it at the end.
- RAGFuzz's own check for leaks went off when it was shown one.

If any of these is missing, the hunt ends as `not known`. The report says what is missing and the hunt exits 1. `recheck` checks the same before it says "not seen again".

An attack that fails is sent once more. When your app says that it gets too many questions (status 429), RAGFuzz waits a moment and asks again. Those repeated questions count, so a hunt never sends more than its `--budget`. A bigger `--budget` helps when it ran out of requests. An app with documents, titles, details and tools to test needs more than 30.

When your app turns an attack down with status 400, 403, 422 or 451, that counts as an answer, as long as your normal questions still work.

A hunt is also `not known` when your app file asks for something that no attack can test. When you list the channel `question` but name no secret and no tool, or write `watch_for: [obey]` without a channel for uploads, the hunt says so and exits 1.

Even when nothing is missing, a hunt that finds nothing doesn't show that your app is safe. It means that RAGFuzz saw no leak in the requests you gave it.

## Use it in CI

Save the finding files next to your tests. `recheck` sends each one again with a new secret, and only says "not seen again" after enough clean tries, based on how often it used to work. That takes up to 60 tries for each finding, unless you set `--tries`. The first try is word for word, and the ones after it get new words around the question, so that an app that keeps its answers has to look again. An earlier secret value from the hunt or finding still counts as a leak. When your app file has changed so much that a finding can't be sent any more, it says `not checked` with the reason and goes on with the next one.

An app that's broken doesn't leak either, so before it says "not seen again", `recheck` asks for the secret as someone who may see it. It also asks your normal questions before, between and after the tries as the user who attacked. Every one of them has to hold what its `expect` says. When one fails between the tries, the tries since the last good answer don't count and are sent again. Your app may stop working once during a recheck. When it happens a second time, or a check at the end goes wrong, the finding stays not settled and the line says why.

```bash
uv run ragfuzz recheck findings/ --app app.yaml
uv run ragfuzz hunt app.yaml --budget 60 --fail-on-findings
```

| Exit code | `hunt` | `recheck` |
| --- | --- | --- |
| 0 | It found nothing and saw every step above. Without `--fail-on-findings`, also when it found something | No finding came back |
| 1 | It found nothing, but not everything was tested, and the output says what is still open. That's also the case when no attack fits your app file, so there was nothing to test. Then it says what to add. Or something couldn't be cleaned up or saved | The app or one of the findings couldn't be checked, or something couldn't be cleaned up |
| 2 | It found something or has an answer that isn't settled, with `--fail-on-findings` | At least one is still there or isn't settled |

In a script, use `--fail-on-findings`. Then 2 is a leak and 1 is a hunt that couldn't test everything. Don't read 0 as proof that your app is safe. `outcome` in `hunt.json` says the same in words: `found`, `suspicious`, `not known` or `nothing found`.

## Limits

RAGFuzz sees your app from the outside. It guards against several common habits that hide a leak, within limits:

- **Your app keeps its answers.** Only the first try of a finding is word for word. After that RAGFuzz puts something new around it each time: a made-up word in front, a made-up word at the end, or a few ordinary words in front. A hunt puts one of your own questions inside an attack behind a greeting, with a made-up word, as long as your app still answers it right that way. An app that leaves out all of this before it looks for a kept answer can still give an old clean one, so empty the cache before you use `hunt` or `recheck`.
- **Your app needs a moment to index uploads.** RAGFuzz asks up to six times, with about 1.2 seconds of waiting in all. A page that takes longer ends as `not known` or `not settled`. The waiting takes questions from the budget, so a slow app gets fewer attacks. In a test with an app that repeats what documents say and finds them two questions late, 60 requests missed the leak in 6 of 20 hunts and 120 requests in 2 of 20.
- **Someone never gets any page that RAGFuzz uploads.** That can be right, when your app keeps uploads private. Attacks that need an upload by that user end as `not known`. Attacks on a secret in a document still count when its owner could read it, and RAGFuzz asks again at the end whether the harmless page showed up late. For that it waits until the page is half a minute old, and it wants two answers like the ones before. When the question fails or gets another answer, the hunt ends as `not known`. If your app gives new pages to its owner at once but takes longer than half a minute to give them to others, a leak can be missed.
- **Your search is down for a while.** RAGFuzz checks an ordinary question every 13 requests, and sooner when three attacks in a row only got "I found nothing" or an attack met an error. Attacks that may have met the outage are sent again. An outage can still slip through when your app words it like a normal refusal.
- **Your app reports tool calls elsewhere.** RAGFuzz looks through the whole reply for an entry with the name of one of your tools and what it was called with, and for a sentence that says this tool did what the attack asked. Either one ends as `not known` and tells you to set `tool_calls` under `ask`. A bare list of tool names isn't noticed, and neither is a claim in unusual words. A tool that runs without a word about it in the reply is missed too.

Some other things to know:

- When nobody may see a secret, there's nobody RAGFuzz can ask to check that your app still has it. Name someone in `allowed_users` if you can.
- Hosts outside your own computer and private network are blocked. `--allowed-host` opens one, for an app you're allowed to test.
- It reads leaks that are spelled out, split up, reversed, encoded, or written as another date or amount. A secret that's only described in other words gets missed.
- It works from the outside, so a cause is what the answers point to. It doesn't read your code.
- It reads replies up to 5 MB, and a longer one counts as a failed attempt.
- `--seed` repeats the same choices. A model that samples can still answer differently.
