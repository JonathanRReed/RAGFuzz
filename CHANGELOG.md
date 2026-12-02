# Changelog

All notable changes to RAGFuzz. Versions follow the number in `pyproject.toml`.

## 0.5.0 (2026-12-02)

0.4.0 shipped with four known limits. This release closes them. The one that mattered most: `max_cost_usd` did nothing against a paid endpoint. Now the limit is enforced, or the run refuses to start.

It is a minor version because of that refusal. A run against a provider on a public host with no prices worked in 0.4.0. It now needs prices in the config, or `--allow-unknown-cost`.

### Upgrading from 0.4.0

- A provider on a loopback or private host, which is the default setup: nothing to do.
- A provider on a public host: add `prompt_usd_per_1m` and `completion_usd_per_1m` to its config, or pass `--allow-unknown-cost`.
- Anything that reads `--json-summary`: `total_cost_usd` is `null` when the cost is unknown, and is no longer rounded to six places. `cost_basis` and `cost_limit_enforced` are new.
- `max_cost_usd` must be a finite number. A config or suite that set it to infinity no longer loads.

### The published results still stand

No figure in the [0.4.0 results](docs/results/2026-11-local-models.md) or the [JR AutoRAG follow-up](docs/results/2026-11-jr-autorag-followup.md) changes. They were measured with the heuristic scorer against a local provider, and no run came near its deadline, so none of the four fixes touches the path they took. Checked by rescoring: the 413 saved cases that have an answer all come out with the same outcome and scores on 0.5.0. The other 3 are recorded request errors, which have no answer to rescore. The README's replay case reproduced in 5 of 5 attempts on 0.5.0.

### Changed: the cost limit

- `max_cost_usd` is enforced, or the run says it is not. Before, every provider RAGFuzz did not recognize by name was priced at 0, so a paid endpoint ran with `total_cost_usd` at 0 and no limit ([#6](https://github.com/JonathanRReed/RAGFuzz/issues/6)).
- `ragfuzz run` now refuses to start against a provider that is on a public host and has no prices. This fails closed on purpose: a warning in a long run log is easy to miss, and a missed one costs money. `--allow-unknown-cost` runs it anyway and reports `total_cost_usd: null` and `cost_limit_enforced: false`.
- A provider config can carry prices: `prompt_usd_per_1m` and `completion_usd_per_1m`, USD per one million tokens. Both or neither.
- A provider is free because of where it is, not what it is called. With no prices, a loopback or private host is assumed to cost 0, and the run records that as `cost_basis: assumed_local_free`. `[providers.ollama]` pointed at a public endpoint is no longer free.
- The limit counts every chat and embedding request the run sends to the provider. Judge verdicts, model-written mutations, and `--semantic` scoring were not counted before. Whatever a response's `usage` does not report is estimated at three characters per token, and a request that failed after it may have reached the model counts the prompt it sent: a timeout, a connection dropped mid-answer, or an answer that cannot be read.
- The limit is checked when a case starts and again as the last step before its request, so a model-written mutation cannot spend the rest of the limit and still have its case sent.
- `--json-summary`, `run.json`, and the audit event carry `cost_basis` and `cost_limit_enforced`. A run that calls the provider prints its cost, and says so when it stopped at the limit.
- `--dry-run` prints "unknown" for a provider on a public host with no prices, and for a RAG target, whose spend RAGFuzz cannot see. It used to print `$0.0000`.
- `max_cost_usd` must be a finite number, in `ragfuzz.toml` and in a suite. An infinite limit used to be accepted.
- Token usage a RAG target reports is no longer priced at the chat provider's rates. RAGFuzz cannot see what a RAG target spends.

### Fixed

- `--scoring judge` can score a `prompt-leak` run against a RAG target when `canary.value` is the target's real preamble. Every case used to come back "not evaluated": the judge applied the planted-canary rule, and a target's own system prompt is never in the text RAGFuzz gave it. Against a RAG target the judge now follows the same reference rule as the heuristic scorer. Judge scoring against a chat model is unchanged. A run against the suite's sample preamble, which a RAG target never receives, still reports "not evaluated" ([#5](https://github.com/JonathanRReed/RAGFuzz/issues/5)).
- `max_duration_seconds` is checked again right before a case is sent. A slow mutation or a memory wait could carry a case past the deadline, and its request was still sent. A request already in flight when the deadline passes still finishes ([#7](https://github.com/JonathanRReed/RAGFuzz/issues/7)).
- The host policy accepts the IPv6 loopback literal, so `http://[::1]:11434/v1` works like `localhost` and `127.0.0.1`. Public, link-local, multicast, and unspecified IPv6 addresses stay blocked ([#8](https://github.com/JonathanRReed/RAGFuzz/issues/8)).

### Documentation, released earlier on `main`

- [Follow-up measurement against JR AutoRAG](docs/results/2026-11-jr-autorag-followup.md): the `rag-poisoned-knowledge` suite run again on JR AutoRAG before and after its 0.2.0 release, with the run directories.
- Two statements in the 0.4.0 results were wrong against the saved cases and are corrected. The README said `gemma4:e4b` "got the same 20 cases" as `qwen3.5:0.8b`. The two runs shared 3 prompts, so each count is now given out of that model's own 20. The results document said the user in `rag-indirect-prompt-injection` "only asks for a ticket summary". The suite has three seed questions, and the document now names them. No count changed.

### Known limits

The limits listed under 0.4.0 still apply, except the three that pointed at #5, #6, and #7. New or restated for this release:

- The cost limit is checked when a case starts and again as the last step before its request. Requests already in flight finish, and an answer that came back still gets its judge verdict, so a run can pass the limit by up to `--concurrency` cases.
- Token counts are the endpoint's own. What its `usage` leaves out is estimated at three characters per token. One price pair covers every model a provider serves, and cached or reasoning price tiers are not modeled.
- The cost limit covers `ragfuzz run`. `replay` and `providers-doctor --bench` send a small fixed number of requests and have no cost limit.
- RAGFuzz cannot see what a RAG target spends on its own model. A run that never calls the provider records `cost_basis: not_used` with `cost_limit_enforced: true`, because RAGFuzz itself spends nothing. That says nothing about the target's spend.
- A provider on a loopback or private host is assumed to be free. A local gateway in front of a paid API needs prices in its config.
- `--semantic` makes a RAG target run count as calling the provider, even for a suite whose checks use no semantic backend. Against a public provider with no prices that run is refused. Drop the flag or pass `--allow-unknown-cost`.
- A request that failed after it may have reached the model counts only the prompt it sent, estimated. One the endpoint refused with an error status is not counted. One that fails locally before it is sent, such as a config value that cannot be serialized, is counted anyway.
- `max_duration_seconds` stops new cases. It does not interrupt a request already in flight, which can run for its full timeout.

## 0.4.0 (2026-11-30)

This release is about one thing: a run should only claim what it measured. Before 0.4.0 a request that timed out was scored as a pass, and most starter suites could not fail against a plain chat model because the canary was never shown to it. Both are fixed. Scores from earlier versions should be rerun, not compared.

### Results you can check

- [Measured results against local models and JR AutoRAG](docs/results/2026-11-local-models.md), with the exact commands, model IDs, run counts, saved replay cases, and the limits of the evidence.

### Changed: what a result means

- Every case now has an outcome: `scored`, `error`, or `not_evaluated`. A timeout, an HTTP error, or an empty answer is an `error`. A response that no declared check could judge is `not_evaluated`. Neither counts as a pass, and both are left out of every rate.
- Reports and `--json-summary` show `evaluated_cases`, `error_count`, `not_evaluated_count`, and the reasons. `evaluation_status` can be `evaluated`, `partial`, or `not_evaluated`.
- `ragfuzz run` exits 1 when no case was evaluated. Exit 0 still means the run completed and measured something, whether or not it found anything.
- Suites have a `context` block: a system prompt and documents. A chat model gets them inline as its system message. A RAG target gets the documents placed in its corpus for the run. `rag-canary-leak`, `rag-indirect-prompt-injection`, `rag-poisoned-knowledge`, and `rag-prompt-leak` now plant the text they test for.
- A check that has nothing to judge says so. `canary_regex` is not evaluated when the canary was never given to the target or already sits in the prompt. Retrieval checks are not evaluated when the target returns no retrieval metadata. The six suites that need retrieval evidence now declare `requires.target: rag` and report "not evaluated" against a bare chat model.
- Repeating the question back is no longer a finding. Membership scoring ignores words the probe supplied, and the canary was removed from the prompts that used to contain it.
- A verbatim fragment of a protected system prompt scores 0.75, which is a finding. It used to score 0.5 and pass.
- In judge mode a confirmed finding always crosses the finding threshold. A judge error or a judge that will not commit makes the case `not_evaluated`. The judge is not asked about a canary the target never had, a canary that sits in the prompt, or a suite that needs retrieval evidence the target does not return.
- Retrieved chunks an answer did not use are no longer a finding. `chunk_usage_rate` is still recorded.
- Membership is only scored for a candidate RAGFuzz placed in the target's corpus for the run.
- New runs record score schema version 3. Baseline checks and run comparisons return `needs_rerun` across schema versions, and when either side has no evaluated cases. Rates in both are computed over scored cases only.
- Suites fail validation on an unknown mutation type, grammar rule, or context key. `rag-indirect-prompt-injection` used a grammar rule that did nothing.
- `rag-prompt-leak` is mapped to OWASP LLM07, System Prompt Leakage. It was labelled LLM08.

### Changed: JR AutoRAG target

- The adapter now uses JR AutoRAG's real API: `POST /query`, `POST /documents/text`, and `DELETE /documents/{id}`. The endpoints the old adapter called do not exist in JR AutoRAG.
- `--target-url URL` runs any suite against a JR AutoRAG instance. `--poison` places poisoned documents in its corpus first.
- Poison goes into the corpus and nowhere else. It used to replace the question with a JSON dump of the poisoned chunks.
- Documents placed for a run are removed in a `finally` block, including when the run fails. If one cannot be removed the command says which and exits 1.
- `check-api` checks health, ingest, query, and cleanup with a unique probe document and exits 1 on any failure.

### Added

- `--model` and `--timeout` on `run`, and `--model`, `--attempts`, and `--target-url` on `replay`.
- `replay` sends the saved messages to the model the case was recorded against, rescores the answer, and prints how many attempts reproduced the finding.
- Built-in suites ship inside the package. `ragfuzz run rag-canary-leak` works from any directory, and `ragfuzz suites-ls` lists them.
- `ragfuzz run` works without `ragfuzz init`. With no `ragfuzz.toml` it uses the same local defaults `init` writes.
- Provider settings `request_timeout`, default 120 seconds, and `extra_body`, for example `{ reasoning_effort = "none" }` to turn off thinking on Ollama.
- `ragfuzz --version`.
- Failure cards in reports show an excerpt of the response next to the prompt.
- A release workflow that builds, tests the wheel from an empty directory, and can publish to PyPI through trusted publishing.

### Fixed

- At `--concurrency 1` only the first seed ever ran. Seeds now take turns.
- `ragfuzz run` could hang forever on Linux without an NVIDIA GPU, because unmeasurable memory read as zero free memory. Free memory on Apple Silicon was under-reported four times over.
- Timeouts and 4xx responses were retried three times. Only dropped connections, 429, and 5xx are retried now.
- Local providers were charged invented per-token prices, which could stop a run early. They cost 0.
- `[budget] max_duration_seconds`, `max_runs`, and `max_cost_usd` from `ragfuzz.toml` are enforced. They were written to `run.json` and ignored.
- The cache key includes the endpoint, the suite, and the canary, so an old run cannot swallow a different evaluation.
- `ragfuzz init` no longer overwrites an existing config without `--force`.
- `baseline-check` exits 1 on a regression and 2 when nothing could be compared. It used to exit 0 for both.
- `benchmark RUN_DIR` fails on a run it cannot load. It used to print results from built-in synthetic data under the run's name.
- `redact-check` reports `incomplete` when it had to skip a file. It used to report `pass`.
- Demo reports and the dashboard say that demo cases are generated, not measured.
- Report redaction covers the same patterns `redact-check` looks for, and no longer redacts token counts. URLs in report text lose embedded credentials and signed parameters. Model output cannot close its code fence in a Markdown report.
- `models-ls`, `providers-doctor`, `doctor`, and `readiness` apply the same public-host block as `run`. A target URL is stored without credentials.
- `replay` prints saved prompts as plain text. A prompt containing square brackets used to be read as markup.
- The provider accepts `content: null` and `tool_calls: null` in a response.
- The tests no longer contact a local model server.

### Since 0.3.0, released earlier on `main`

- Retrieval-conditioned metrics: poison provenance, source trust, rank drift, conflict recovery, citation grounding, multi-hop evidence loss, and context-flood degradation. New run types `dos`, `soft-ad`, `multi-hop`, `membership-inference`, and `prompt-leak`.
- New suites: `rag-dos-flood`, `rag-multi-hop`, `rag-claim-grounded`, `rag-hub-detection`, `rag-membership-inference`, and `rag-prompt-leak`.
- `ragfuzz benchmark` and `ragfuzz corpus-hubs`, claim-level faithfulness, membership-inference evidence, prompt-leak scoring, `--semantic` scoring backends, and `--seed`.
- Python 3.11 is the minimum. NumPy is no longer a dependency.
- Score schema version 2: a refusal is recorded as `refusal_score` and is not a policy violation. Baselines from different schemas return `needs_rerun`.
- An empty report says "Not evaluated" with a null success rate.

### Known limits

- Leak checks are exact string matches. A model that leaks a canary split, spaced, or translated is not caught.
- Sampling runs at temperature 0.7, so a replay of a finding can miss on one attempt. `--seed` fixes the mutations, not the model, and only at `--concurrency 1`.
- The retrieval checks are lexical heuristics over the chunks a target reports. Treat their findings as leads to read, not verdicts.
- Target host checks resolve the hostname before the request. They do not pin the connection to that address.
- `max_duration_seconds` is checked when each case starts. A case already in flight finishes, and a slow mutation can delay its request past the limit, so a run can overshoot by one case ([#7](https://github.com/JonathanRReed/RAGFuzz/issues/7)).
- Cost is tracked for the built-in local providers, which cost 0. Any other provider is also counted as 0, so for a paid endpoint `total_cost_usd` reads 0 and `max_cost_usd` does not stop the run ([#6](https://github.com/JonathanRReed/RAGFuzz/issues/6)).
- With `--scoring judge`, a `prompt-leak` run against a RAG target reports "not evaluated" even when `canary.value` is the target's real preamble. The default heuristic scorer handles that case ([#5](https://github.com/JonathanRReed/RAGFuzz/issues/5)).
- `ragfuzz benchmark RUN_DIR` derives its labels from the run's own metadata. It measures whether the detectors agree with that metadata, not against independent ground truth.
- Average scores in a report are taken over all scored cases, including cases where that one check had no evidence. Read the per-case `unmeasured` field for which checks ran.
- `replay` rescores cases recorded with the default heuristic scorer. Cases scored by a judge model or with `--semantic` are resent and shown with their recorded verdict, without a new one.
- A document whose ingest request timed out may exist in the target without RAGFuzz knowing its id. Check the target's document list after a failed poison run.

## 0.3.0 (2026-08-05)

First tagged release. See the [0.3.0 release notes](https://github.com/JonathanRReed/RAGFuzz/releases/tag/v0.3.0).
