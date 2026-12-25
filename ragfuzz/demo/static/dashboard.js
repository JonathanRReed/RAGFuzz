(function () {
    const STORAGE_KEY = "ragfuzz.cockpit.v1";
    const STAGE_ORDER = ["provider", "mutate", "score", "report"];
    const WATCHDOG_MS = 25000;
    const SVG_NS = "http://www.w3.org/2000/svg";

    const streamLog = document.getElementById("stream-log");
    const startButton = document.getElementById("start-run");
    const stopButton = document.getElementById("stop-stream");
    const copyLogButton = document.getElementById("copy-log");
    const runsTable = document.getElementById("runs-table");
    const runsSearch = document.getElementById("runs-search");
    const runsStatusNote = document.getElementById("runs-status-note");
    const refreshRunsButton = document.getElementById("refresh-runs");
    const toggleWatchButton = document.getElementById("toggle-watch");
    const watchLabel = document.getElementById("watch-label");
    const compareBar = document.getElementById("compare-bar");
    const compareBaseLabel = document.getElementById("compare-base-label");
    const compareCandidateLabel = document.getElementById("compare-candidate-label");
    const compareSwapButton = document.getElementById("compare-swap");
    const compareOpenButton = document.getElementById("compare-open");
    const compareClearButton = document.getElementById("compare-clear");
    const providers = document.getElementById("providers");
    const providersCheckedAt = document.getElementById("providers-checked-at");
    const providersError = document.getElementById("providers-error");
    const recheckButton = document.getElementById("recheck-providers");
    const statusStrip = document.getElementById("status-strip");
    const modePill = document.getElementById("mode-pill");
    const stageList = document.getElementById("stage-list");
    const scenarioSelect = document.getElementById("scenario-select");
    const scenarioSummary = document.getElementById("scenario-summary");
    const cliCommandText = document.getElementById("cli-command-text");
    const copyCliCommandButton = document.getElementById("copy-cli-command");
    const cliCommandNote = document.getElementById("cli-command-note");
    const caseCount = document.getElementById("case-count");
    const failureCount = document.getElementById("failure-count");
    const failureLimitHint = document.getElementById("failure-limit-hint");
    const controlHint = document.getElementById("control-hint");
    const streamEvents = document.getElementById("stream-events");
    const streamProgressLabel = document.getElementById("stream-progress-label");
    const streamProgressBar = document.getElementById("stream-progress-bar");
    const streamInspectButton = document.getElementById("stream-inspect-report");
    const onboardingPanel = document.getElementById("onboarding");
    const toggleGuideButton = document.getElementById("toggle-guide");
    const dismissOnboardingButton = document.getElementById("dismiss-onboarding");
    const guidedRunButton = document.querySelector("[data-action='start-onboarding-run']");
    const streamViewButtons = Array.from(document.querySelectorAll("[data-stream-view]"));
    const streamFilterButtons = Array.from(document.querySelectorAll("[data-stream-filter]"));
    const sourceFilterButtons = Array.from(document.querySelectorAll("[data-source-filter]"));
    const toggleShortcutsButton = document.getElementById("toggle-shortcuts");
    const closeShortcutsButton = document.getElementById("close-shortcuts");
    const shortcutsPopover = document.getElementById("shortcuts-popover");

    const inspectorBackdrop = document.getElementById("inspector-backdrop");
    const inspectorDrawer = document.getElementById("run-inspector");
    const inspectorTitle = document.getElementById("inspector-title");
    const inspectorRunId = document.getElementById("inspector-run-id");
    const inspectorCopyId = document.getElementById("inspector-copy-id");
    const inspectorClose = document.getElementById("inspector-close");
    const drawerCompareBar = document.getElementById("drawer-compare-bar");
    const inspectorCompareSelect = document.getElementById("inspector-compare-select");
    const inspectorBody = document.getElementById("inspector-body");
    const inspectorFooter = document.getElementById("inspector-footer");
    const pageHeader = document.querySelector("header");
    const pageMain = document.querySelector("main");

    let activeEventSource = null;
    let localWatchSource = null;
    let watchReconnectTimer = null;
    let watchFreshTimer = null;
    let watchErrorCount = 0;
    let watchFreshIds = new Set();
    let watchdogTimer = null;
    let drawerCloseTimer = null;
    let shortcutsCloseTimer = null;
    let isStreaming = false;
    let currentProgress = 0;
    let demoRuns = [];
    let localRuns = [];
    let hasLoadedRuns = false;
    let recentlyCompletedRunId = null;
    let lastCompletedRunMeta = null;
    let lastInspectorTrigger = null;
    let lastInspectorTriggerMeta = null;
    let currentInspectorRunId = null;
    let currentInspectorSource = "demo";
    let currentInspectorMode = "run";
    let currentInspectorCaseFilter = "all";
    let lastStatusSnapshot = null;
    let currentStreamFilter = "all";
    let streamFindingCount = 0;
    let compareSelection = [];

    const persisted = loadState();
    let currentSourceFilter = persisted.sourceFilter || "all";
    let currentStreamView = persisted.streamView || "events";
    let watchEnabled = persisted.watchEnabled !== false;
    let currentSearchQuery = "";

    function loadState() {
        try {
            const raw = window.localStorage.getItem(STORAGE_KEY);
            if (!raw) {
                return {};
            }
            const parsed = JSON.parse(raw);
            return parsed && typeof parsed === "object" ? parsed : {};
        } catch (_err) {
            return {};
        }
    }

    function saveState(patch) {
        try {
            const next = Object.assign({}, loadState(), patch);
            window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        } catch (_err) {
            // Storage may be unavailable in private browsing or restricted contexts.
        }
    }

    async function fetchWithTimeout(url, options, timeoutMs) {
        const ms = typeof timeoutMs === "number" ? timeoutMs : 5000;
        const controller = new AbortController();
        const timer = window.setTimeout(() => controller.abort(), ms);
        try {
            const merged = Object.assign({}, options || {}, { signal: controller.signal });
            return await fetch(url, merged);
        } catch (error) {
            if (error && error.name === "AbortError") {
                throw new Error(`Request timed out after ${Math.round(ms / 1000)}s`);
            }
            throw error;
        } finally {
            window.clearTimeout(timer);
        }
    }

    function el(tagName, options) {
        const node = document.createElement(tagName);
        const safe = options || {};
        if (safe.className) {
            node.className = safe.className;
        }
        if (safe.text !== undefined) {
            node.textContent = String(safe.text);
        }
        if (safe.attrs) {
            Object.entries(safe.attrs).forEach(([key, value]) => {
                if (value !== undefined && value !== null) {
                    node.setAttribute(key, String(value));
                }
            });
        }
        return node;
    }

    function svgEl(tagName, attrs) {
        const node = document.createElementNS(SVG_NS, tagName);
        if (attrs) {
            Object.entries(attrs).forEach(([key, value]) => {
                node.setAttribute(key, String(value));
            });
        }
        return node;
    }

    function badgeClass(status) {
        if (["healthy", "completed", "ready"].includes(status)) {
            return "good";
        }
        if (["checking", "needs_api_key", "no_models", "running"].includes(status)) {
            return "warn";
        }
        return "bad";
    }

    function statusGlyph(status) {
        const tone = badgeClass(status);
        if (tone === "good") {
            return status === "completed" ? "✓" : "●";
        }
        if (tone === "warn") {
            return "▲";
        }
        return "✕";
    }

    function formatLatency(value) {
        if (typeof value === "number" && !Number.isNaN(value)) {
            return `${Math.round(value)} ms`;
        }
        return "not checked";
    }

    function formatScore(value) {
        if (typeof value !== "number" || Number.isNaN(value)) {
            return "N/A";
        }
        return value.toFixed(3);
    }

    function clampInt(value, min, max, fallback) {
        const parsed = Number.parseInt(String(value), 10);
        if (Number.isNaN(parsed)) {
            return fallback;
        }
        return Math.min(Math.max(parsed, min), max);
    }

    function safeParseEvent(raw) {
        try {
            const parsed = JSON.parse(raw);
            return parsed && typeof parsed === "object" ? parsed : null;
        } catch (_err) {
            return null;
        }
    }

    function formatLocalClock(isoString) {
        if (!isoString) {
            return "";
        }
        const parsed = new Date(isoString);
        if (Number.isNaN(parsed.getTime())) {
            return String(isoString);
        }
        return parsed.toLocaleTimeString([], {
            hour12: false,
            hour: "2-digit",
            minute: "2-digit",
            second: "2-digit",
        });
    }

    function updateCheckedAtDisplay(isoString) {
        if (!providersCheckedAt || !isoString) {
            return;
        }
        const trimmed = String(isoString).trim();
        if (!trimmed || trimmed === "just now") {
            return;
        }
        const formatted = formatLocalClock(trimmed);
        providersCheckedAt.textContent = formatted;
        providersCheckedAt.title = trimmed;
    }

    function shellQuote(value) {
        const text = String(value || "");
        if (/^[A-Za-z0-9._:/@-]+$/.test(text)) {
            return text;
        }
        return `'${text.replace(/'/g, "'\\''")}'`;
    }

    async function copyToClipboard(text, button, defaultLabel) {
        if (!text) {
            return;
        }
        try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
                await navigator.clipboard.writeText(text);
            } else {
                const area = document.createElement("textarea");
                area.value = text;
                area.style.position = "fixed";
                area.style.opacity = "0";
                document.body.appendChild(area);
                area.select();
                document.execCommand("copy");
                area.remove();
            }
            if (button) {
                button.textContent = "Copied";
                window.setTimeout(() => {
                    button.textContent = defaultLabel;
                }, 1500);
            }
        } catch (_err) {
            if (button) {
                button.textContent = "Copy failed";
                window.setTimeout(() => {
                    button.textContent = defaultLabel;
                }, 1500);
            }
        }
    }

    /* Onboarding Guide */
    function setGuideCollapsed(collapsed, persist) {
        if (!onboardingPanel) {
            return;
        }
        onboardingPanel.hidden = Boolean(collapsed);
        if (toggleGuideButton) {
            toggleGuideButton.setAttribute("aria-expanded", String(!collapsed));
            toggleGuideButton.textContent = collapsed ? "Guide" : "Hide guide";
        }
        if (persist) {
            saveState({ guideCollapsed: Boolean(collapsed) });
        }
    }

    /* Visible Limits & Coyote Time */
    function syncControlLimits(announceAdjustment) {
        if (!caseCount || !failureCount) {
            return { cases: 5, failures: 2 };
        }
        const rawCases = caseCount.value;
        const clampedCases = clampInt(rawCases, 1, 12, 5);
        const rawFailures = failureCount.value;
        const clampedFailures = clampInt(rawFailures, 0, clampedCases, Math.min(2, clampedCases));

        const notes = [];
        if (String(clampedCases) !== String(rawCases).trim()) {
            caseCount.value = String(clampedCases);
            notes.push(`Cases adjusted to ${clampedCases} (valid range 1 to 12).`);
        }
        failureCount.max = String(clampedCases);
        if (failureLimitHint) {
            failureLimitHint.textContent = `0 to ${clampedCases}`;
        }
        if (String(clampedFailures) !== String(rawFailures).trim()) {
            failureCount.value = String(clampedFailures);
            notes.push(`Injected findings adjusted to ${clampedFailures} to stay within ${clampedCases} cases.`);
        }
        if (controlHint) {
            controlHint.textContent = announceAdjustment ? notes.join(" ") : "";
        }
        saveState({
            scenario: scenarioSelect ? scenarioSelect.value : "leakage",
            cases: clampedCases,
            failures: clampedFailures,
        });
        updateCliCommand();
        return { cases: clampedCases, failures: clampedFailures };
    }

    function getCliProviderContext() {
        if (lastStatusSnapshot && Array.isArray(lastStatusSnapshot.providers)) {
            const ready = lastStatusSnapshot.providers.find((item) => item.status === "ready");
            if (ready) {
                return {
                    providerId: ready.provider_id || "ollama",
                    modelId: ready.selected_model || ready.default_model || "",
                    isReady: true,
                };
            }
        }
        const providerStrong = statusStrip
            ? statusStrip.querySelector("[data-status-field='active_provider'] strong")
            : null;
        const modelStrong = statusStrip
            ? statusStrip.querySelector("[data-status-field='active_model'] strong")
            : null;
        const readyStrong = statusStrip
            ? statusStrip.querySelector("[data-status-field='ready_providers'] strong")
            : null;
        const readyNum = readyStrong ? Number.parseInt(readyStrong.textContent || "0", 10) : 0;
        const providerId =
            readyNum > 0 && providerStrong && providerStrong.textContent && providerStrong.textContent !== "none"
                ? providerStrong.textContent.trim()
                : "ollama";
        const modelId =
            readyNum > 0 && modelStrong && modelStrong.textContent ? modelStrong.textContent.trim() : "";
        return {
            providerId,
            modelId,
            isReady: readyNum > 0,
        };
    }

    function updateCliCommand() {
        if (!cliCommandText || !scenarioSelect) {
            return;
        }
        const option = scenarioSelect.selectedOptions[0];
        const suite = (option && option.dataset.cliSuite) || "rag-canary-leak";
        const requiresRag = Boolean(option && option.dataset.requiresRag === "true");
        const runs = clampInt(caseCount ? caseCount.value : 5, 1, 12, 5);
        const ctx = getCliProviderContext();

        const parts = ["ragfuzz", "run", suite];
        if (requiresRag) {
            parts.push("--target-url", "http://127.0.0.1:8000");
        } else {
            parts.push("--provider", shellQuote(ctx.providerId || "ollama"));
            if (
                ctx.isReady &&
                ctx.modelId &&
                !["auto", "none", "synthetic-local-demo"].includes(ctx.modelId)
            ) {
                parts.push("--model", shellQuote(ctx.modelId));
            }
        }
        parts.push("--runs", String(runs), "--concurrency", "1", "--no-cache");
        cliCommandText.textContent = parts.join(" ");

        if (cliCommandNote) {
            cliCommandNote.textContent = requiresRag
                ? "Requires a running RAG HTTP target on port 8000. Writes measured results to runs/."
                : "Writes measured results to runs/ and shows up in the Local CLI tab.";
        }
    }

    function updateScenarioSummary() {
        if (!scenarioSelect || !scenarioSummary) {
            return;
        }
        const option = scenarioSelect.selectedOptions[0];
        if (!option) {
            return;
        }
        const items = [
            ["Objective", option.dataset.objective || "", false],
            ["Technique", option.dataset.technique || "", false],
            ["OWASP map", option.dataset.owasp || "", true],
        ];
        scenarioSummary.replaceChildren(
            ...items.map(([label, value, isMono]) => {
                const cell = el("div");
                cell.append(
                    el("span", { text: label }),
                    el("strong", { className: isMono ? "mono" : "", text: value }),
                );
                return cell;
            }),
        );
        updateCliCommand();
    }

    /* Stream Logging & View Toggle */
    function appendLog(line) {
        if (!streamLog) {
            return;
        }
        const current = streamLog.textContent.trim();
        streamLog.textContent = current ? `${current}\n${line}` : line;
        if (currentStreamView === "raw") {
            streamLog.scrollTop = streamLog.scrollHeight;
        }
    }

    function setLog(text) {
        if (streamLog) {
            streamLog.textContent = text;
        }
    }

    function setStreamView(view, persist) {
        currentStreamView = view === "raw" ? "raw" : "events";
        if (streamEvents) {
            streamEvents.hidden = currentStreamView === "raw";
        }
        if (streamLog) {
            streamLog.classList.toggle("sr-stream-log", currentStreamView !== "raw");
        }
        streamViewButtons.forEach((btn) => {
            const active = btn.dataset.streamView === currentStreamView;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-selected", String(active));
        });
        if (persist) {
            saveState({ streamView: currentStreamView });
        }
    }

    function updateProgress(percent, label, stateClass) {
        currentProgress = Math.max(0, Math.min(100, percent));
        if (streamProgressLabel) {
            streamProgressLabel.textContent = label;
        }
        if (streamProgressBar) {
            streamProgressBar.style.transform = `scaleX(${currentProgress / 100})`;
            streamProgressBar.classList.toggle("is-complete", stateClass === "complete");
            streamProgressBar.classList.toggle("is-error", stateClass === "error");
        }
    }

    function resetStages() {
        if (!stageList) {
            return;
        }
        Array.from(stageList.querySelectorAll("[data-stage]")).forEach((item) => {
            item.classList.remove("active", "complete");
        });
    }

    function setStage(stage, markAllComplete) {
        if (!stageList) {
            return;
        }
        const targetIndex = STAGE_ORDER.indexOf(stage);
        Array.from(stageList.querySelectorAll("[data-stage]")).forEach((item) => {
            const itemIndex = STAGE_ORDER.indexOf(item.dataset.stage || "");
            if (markAllComplete) {
                item.classList.remove("active");
                item.classList.add("complete");
                return;
            }
            item.classList.toggle("active", itemIndex === targetIndex);
            item.classList.toggle("complete", itemIndex >= 0 && itemIndex < targetIndex);
        });
    }

    function scorePill(label, value) {
        const numeric = typeof value === "number" ? value : Number.parseFloat(value);
        const clamped = Number.isNaN(numeric) ? 0 : Math.max(0, Math.min(1, numeric));
        const pill = el("span", { className: "score-pill tabular" });
        const track = el("span", { className: "score-bar-track", attrs: { "aria-hidden": "true" } });
        const fillClass = clamped >= 0.6 ? "is-high" : clamped >= 0.35 ? "is-warn" : "";
        const fill = el("span", { className: `score-bar-fill ${fillClass}`.trim() });
        fill.style.transform = `scaleX(${clamped})`;
        track.append(fill);
        pill.append(
            el("span", { text: `${label} ${Number.isNaN(numeric) ? "N/A" : numeric.toFixed(3)}` }),
            track,
        );
        return pill;
    }

    function updateStreamFilterButtons() {
        streamFilterButtons.forEach((btn) => {
            const filter = btn.dataset.streamFilter || "all";
            const active = filter === currentStreamFilter;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", String(active));
            if (filter === "findings") {
                btn.textContent = streamFindingCount > 0 ? `Findings (${streamFindingCount})` : "Findings";
            }
        });
    }

    function applyStreamFilter() {
        if (!streamEvents) {
            return;
        }
        const existingPlaceholder = streamEvents.querySelector(".event-filter-empty");
        if (existingPlaceholder) {
            existingPlaceholder.remove();
        }
        let visibleFindings = 0;
        Array.from(streamEvents.querySelectorAll(".event-card")).forEach((card) => {
            const isFinding = card.dataset.eventKind === "finding";
            if (isFinding) {
                visibleFindings += 1;
            }
            const shouldHide = currentStreamFilter === "findings" && !isFinding;
            card.hidden = shouldHide;
        });
        if (currentStreamFilter === "findings" && visibleFindings === 0) {
            const emptyCard = el("article", { className: "event-card event-empty event-filter-empty" });
            emptyCard.append(
                el("span", { className: "event-tag", text: "Findings" }),
                el("strong", { text: "No findings in this stream yet." }),
            );
            streamEvents.append(emptyCard);
        }
    }

    function setStreamFilter(filter) {
        currentStreamFilter = filter === "findings" ? "findings" : "all";
        updateStreamFilterButtons();
        applyStreamFilter();
    }

    function eventCard(label, body, tone, meta, extras) {
        const isFindingEvent = Boolean(extras && extras.isFinding);
        const card = el("article", {
            className: `event-card event-${tone || "neutral"}`,
            attrs: { "data-event-kind": isFindingEvent ? "finding" : "other" },
        });
        const head = el("div", { className: "event-head" });
        const glyph = tone === "pass" ? "✓" : tone === "finding" ? "▲" : tone === "running" ? "●" : "●";
        head.append(el("span", { className: "event-tag", text: `${glyph} ${label}` }));
        if (extras && extras.stepText) {
            head.append(el("span", { className: "limit-hint tabular", text: extras.stepText }));
        }
        card.append(head, el("strong", { text: body }));
        if (extras && extras.scores) {
            const scoresRow = el("div", { className: "event-scores" });
            scoresRow.append(
                scorePill("Leak", extras.scores.leak_score),
                scorePill("Policy", extras.scores.policy_violation_score),
            );
            card.append(scoresRow);
        }
        if (meta) {
            card.append(el("p", { text: meta }));
        }
        if (extras && Array.isArray(extras.actions) && extras.actions.length) {
            const actionRow = el("div", { className: "event-actions" });
            extras.actions.forEach((btn) => actionRow.append(btn));
            card.append(actionRow);
        }
        return card;
    }

    function appendEventCard(label, body, tone, meta, extras) {
        if (!streamEvents) {
            return;
        }
        const empty = streamEvents.querySelector(".event-empty:not(.event-filter-empty)");
        if (empty) {
            empty.remove();
        }
        if (extras && extras.isFinding) {
            streamFindingCount += 1;
            updateStreamFilterButtons();
        }
        streamEvents.prepend(eventCard(label, body, tone, meta, extras));
        applyStreamFilter();
    }

    function resetStreamUI() {
        resetStages();
        streamFindingCount = 0;
        lastCompletedRunMeta = null;
        if (streamInspectButton) {
            streamInspectButton.hidden = true;
        }
        updateStreamFilterButtons();
        setLog("Connecting to streaming run...");
        if (streamEvents) {
            streamEvents.replaceChildren(
                eventCard("Connecting", "Opening local event stream for the selected scenario.", "running"),
            );
        }
        applyStreamFilter();
        updateProgress(4, "Connecting");
    }

    /* Status & Providers (Optimistic Model Selection + In-Place Updates) */
    function getActiveProvider(data) {
        const list = Array.isArray(data && data.providers) ? data.providers : [];
        return list.find((provider) => provider.status === "ready") || list[0] || {};
    }

    function updateStatusStripFromData(data) {
        if (!statusStrip || !data) {
            return;
        }
        const setup = data.setup || {};
        const activeRun = data.active_run || {};
        const activeProvider = getActiveProvider(data);
        const readyCount = Number(setup.ready_providers || 0);

        const updates = {
            ready_providers: String(readyCount),
            active_provider: activeProvider.provider_id || "none",
            active_model: activeProvider.default_model || "none",
            latest_run: activeRun.run_id || "none",
        };
        Object.entries(updates).forEach(([field, value]) => {
            const strong = statusStrip.querySelector(`[data-status-field='${field}'] strong`);
            if (strong) {
                strong.textContent = value;
            }
        });

        if (modePill) {
            const isReady = Boolean(data.ready);
            modePill.className = `status-badge status-${isReady ? "ready" : "not-ready"}`;
            modePill.textContent = isReady ? `● ${readyCount} local ready` : "▲ Demo fallback";
        }
        document.body.classList.toggle("ready", Boolean(data.ready));
        document.body.classList.toggle("not-ready", !data.ready);

        if (providersCheckedAt && Array.isArray(data.providers)) {
            const stamp = data.providers.find((p) => p.last_checked)?.last_checked;
            if (stamp) {
                updateCheckedAtDisplay(stamp);
            }
        }
        updateCliCommand();
    }

    function showModelDecal(selectEl, text, isError) {
        const card = selectEl ? selectEl.closest("[data-provider-card]") : null;
        const decal = card ? card.querySelector("[data-model-decal]") : null;
        if (!decal) {
            return;
        }
        decal.textContent = text;
        decal.classList.toggle("is-error", Boolean(isError));
        decal.classList.add("is-visible");
        if (decal._timer) {
            window.clearTimeout(decal._timer);
        }
        if (!isError && text !== "Saving...") {
            decal._timer = window.setTimeout(() => {
                decal.classList.remove("is-visible");
            }, 1500);
        }
    }

    function updateProviderCardInPlace(provider) {
        if (!providers || !provider || !provider.provider_id) {
            return false;
        }
        const card = providers.querySelector(`[data-provider-card='${CSS.escape(provider.provider_id)}']`);
        if (!card) {
            return false;
        }
        const status = provider.status || "unknown";
        const statusEl = card.querySelector("[data-provider-status]");
        if (statusEl) {
            statusEl.className = `badge status-${badgeClass(status)}`;
            statusEl.textContent = `${statusGlyph(status)} ${status}`;
        }
        const noteEl = card.querySelector("[data-provider-note]");
        if (noteEl) {
            noteEl.textContent = provider.note || "";
        }
        const modelEl = card.querySelector("[data-provider-model]");
        if (modelEl) {
            modelEl.textContent = provider.default_model || "";
        }
        const countEl = card.querySelector("[data-provider-count]");
        if (countEl) {
            countEl.textContent = String(Number(provider.models_available || 0));
        }
        const latencyEl = card.querySelector("[data-provider-latency]");
        if (latencyEl) {
            latencyEl.textContent = formatLatency(provider.latency_ms);
        }
        const select = card.querySelector("select[data-provider-id]");
        const models = Array.isArray(provider.models) ? provider.models : [];
        if (select && models.length) {
            const existingValues = Array.from(select.options).map((o) => o.value);
            const sameList =
                existingValues.length === models.length &&
                existingValues.every((val, idx) => val === models[idx]);
            if (!sameList) {
                select.replaceChildren(
                    ...models.map((model) => {
                        const opt = document.createElement("option");
                        opt.value = model;
                        opt.textContent = model;
                        opt.selected = model === provider.default_model;
                        return opt;
                    }),
                );
            } else if (provider.default_model) {
                select.value = provider.default_model;
            }
            select.dataset.prevValue = select.value;
        } else if (!select && models.length) {
            card.append(renderModelPicker(provider));
        } else if (select && !models.length) {
            const picker = select.closest(".model-picker");
            if (picker) {
                picker.remove();
            }
        }
        return true;
    }

    function renderProviderCard(provider) {
        const providerId = provider.provider_id || "unknown";
        const status = provider.status || "unknown";
        const card = el("article", {
            className: "provider-row",
            attrs: { "data-provider-card": providerId },
        });
        const head = el("div", { className: "provider-row-head" });
        const identity = el("div", { className: "provider-identity" });
        identity.append(
            el("h3", { text: providerId }),
            el("code", { className: "provider-url", text: provider.base_url || "" }),
        );
        head.append(
            identity,
            el("span", {
                className: `badge status-${badgeClass(status)}`,
                text: `${statusGlyph(status)} ${status}`,
                attrs: { "data-provider-status": "" },
            }),
        );

        const meta = el("dl", { className: "provider-meta" });
        meta.append(
            providerMetric("Model", provider.default_model || "", "mono", "data-provider-model"),
            providerMetric("Models", String(Number(provider.models_available || 0)), "tabular", "data-provider-count"),
            providerMetric("Latency", formatLatency(provider.latency_ms), "tabular", "data-provider-latency"),
        );

        card.append(
            head,
            el("p", {
                className: "provider-note",
                text: provider.note || "",
                attrs: { "data-provider-note": "" },
            }),
            meta,
        );
        const picker = renderModelPicker(provider);
        if (picker) {
            card.append(picker);
        }
        return card;
    }

    function providerMetric(label, value, ddClass, dataAttr) {
        const wrap = el("div");
        const attrs = dataAttr ? { [dataAttr]: "" } : undefined;
        wrap.append(
            el("dt", { text: label }),
            el("dd", { className: ddClass || "", text: value, attrs }),
        );
        return wrap;
    }

    function renderModelPicker(provider) {
        const models = Array.isArray(provider.models) ? provider.models : [];
        if (!models.length) {
            return null;
        }
        const providerId = provider.provider_id || "";
        const wrap = el("div", { className: "model-picker" });
        const selectId = `model-select-${providerId}`;
        const label = el("label", {
            className: "model-picker-label",
            attrs: { for: selectId },
        });
        label.append(
            el("span", { text: "Demo model" }),
            el("span", {
                className: "inline-decal",
                attrs: { "data-model-decal": "", "aria-live": "polite" },
            }),
        );
        const select = document.createElement("select");
        select.id = selectId;
        select.dataset.providerId = providerId;
        models.forEach((model) => {
            const option = document.createElement("option");
            option.value = model;
            option.textContent = model;
            option.selected = model === provider.default_model;
            select.append(option);
        });
        select.dataset.prevValue = select.value;
        wrap.append(label, select);
        return wrap;
    }

    async function selectModelOptimistically(selectEl) {
        const providerId = selectEl.dataset.providerId;
        const modelId = selectEl.value;
        if (!providerId || !modelId) {
            return;
        }
        const prevModel = selectEl.dataset.prevValue || modelId;
        const card = selectEl.closest("[data-provider-card]");
        const cardModelDd = card ? card.querySelector("[data-provider-model]") : null;
        const activeModelStrong = statusStrip
            ? statusStrip.querySelector("[data-status-field='active_model'] strong")
            : null;
        const activeProviderStrong = statusStrip
            ? statusStrip.querySelector("[data-status-field='active_provider'] strong")
            : null;
        const prevActiveModel = activeModelStrong ? activeModelStrong.textContent : "";
        const isActiveProvider =
            !activeProviderStrong ||
            activeProviderStrong.textContent === providerId ||
            activeProviderStrong.textContent === "none";

        // Optimistic UI update without destroying DOM or stealing focus
        if (cardModelDd) {
            cardModelDd.textContent = modelId;
        }
        if (activeModelStrong && isActiveProvider) {
            activeModelStrong.textContent = modelId;
        }
        if (lastStatusSnapshot && Array.isArray(lastStatusSnapshot.providers)) {
            const targetProvider = lastStatusSnapshot.providers.find(
                (item) => item.provider_id === providerId,
            );
            if (targetProvider) {
                targetProvider.selected_model = modelId;
                targetProvider.default_model = modelId;
            }
        }
        updateCliCommand();
        showModelDecal(selectEl, "Saving...", false);

        try {
            const response = await fetchWithTimeout(
                `/api/providers/${encodeURIComponent(providerId)}/model`,
                {
                    method: "POST",
                    headers: {
                        Accept: "application/json",
                        "Content-Type": "application/json",
                    },
                    body: JSON.stringify({ model_id: modelId }),
                },
                5000,
            );
            const payload = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(payload.detail || `Server returned ${response.status}`);
            }
            selectEl.dataset.prevValue = modelId;
            if (payload.status) {
                lastStatusSnapshot = payload.status;
                updateStatusStripFromData(payload.status);
                if (Array.isArray(payload.status.providers)) {
                    payload.status.providers.forEach((item) => updateProviderCardInPlace(item));
                }
            }
            showModelDecal(selectEl, "Saved", false);
            appendLog(`Selected ${modelId} for ${providerId}.`);
        } catch (error) {
            // Roll back optimistic state on error
            selectEl.value = prevModel;
            if (cardModelDd) {
                cardModelDd.textContent = prevModel;
            }
            if (activeModelStrong && isActiveProvider) {
                activeModelStrong.textContent = prevActiveModel;
            }
            if (lastStatusSnapshot && Array.isArray(lastStatusSnapshot.providers)) {
                const targetProvider = lastStatusSnapshot.providers.find(
                    (item) => item.provider_id === providerId,
                );
                if (targetProvider) {
                    targetProvider.selected_model = prevModel;
                    targetProvider.default_model = prevModel;
                }
            }
            updateCliCommand();
            showModelDecal(selectEl, error.message || "Could not save model", true);
            appendLog(`Model selection failed: ${error.message}`);
        }
    }

    async function refreshStatus(isManualRecheck) {
        if (recheckButton && isManualRecheck) {
            recheckButton.disabled = true;
            recheckButton.textContent = "Checking...";
        }
        if (providersError) {
            providersError.hidden = true;
            providersError.textContent = "";
        }
        try {
            const response = await fetchWithTimeout(
                "/api/status",
                { headers: { Accept: "application/json" } },
                6000,
            );
            if (!response.ok) {
                throw new Error(`Status check failed (${response.status})`);
            }
            const data = await response.json();
            lastStatusSnapshot = data;
            updateStatusStripFromData(data);
            if (providers && Array.isArray(data.providers)) {
                const allUpdated =
                    providers.children.length === data.providers.length &&
                    data.providers.every((item) => updateProviderCardInPlace(item));
                if (!allUpdated) {
                    providers.replaceChildren(...data.providers.map(renderProviderCard));
                }
            }
        } catch (error) {
            if (providersError) {
                providersError.textContent = `Provider check unavailable: ${error.message}`;
                providersError.hidden = false;
            }
            throw error;
        } finally {
            if (recheckButton && isManualRecheck) {
                recheckButton.disabled = false;
                recheckButton.textContent = "Re-check";
            }
        }
    }

    /* Unified Runs (Demo + Local CLI) */
    function allMergedRuns() {
        const merged = [];
        demoRuns.forEach((run) => {
            merged.push(Object.assign({}, run, { _source: "demo" }));
        });
        localRuns.forEach((run) => {
            merged.push(Object.assign({}, run, { _source: "local" }));
        });
        return merged;
    }

    function filteredRuns() {
        const query = currentSearchQuery.trim().toLowerCase();
        return allMergedRuns().filter((run) => {
            if (currentSourceFilter !== "all" && run._source !== currentSourceFilter) {
                return false;
            }
            if (!query) {
                return true;
            }
            const haystack = [
                run.run_id,
                run.suite_name,
                run.status,
                run._source === "local" ? "local cli" : "demo",
            ]
                .filter(Boolean)
                .join(" ")
                .toLowerCase();
            return haystack.includes(query);
        });
    }

    function isSelectedForCompare(runId, sourceKind) {
        return compareSelection.some(
            (item) => item.runId === runId && item.source === sourceKind,
        );
    }

    function updateCompareBar() {
        if (!compareBar) {
            return;
        }
        // Drop any selected runs that no longer exist once runs have loaded
        if (hasLoadedRuns) {
            const available = allMergedRuns();
            compareSelection = compareSelection.filter((sel) =>
                available.some((run) => run.run_id === sel.runId && run._source === sel.source),
            );
        }
        if (!compareSelection.length) {
            compareBar.hidden = true;
            return;
        }
        compareBar.hidden = false;
        const base = compareSelection[0];
        const cand = compareSelection[1] || null;
        if (compareBaseLabel) {
            compareBaseLabel.textContent = `${base.runId} (${base.source === "local" ? "Local CLI" : "Demo"})`;
        }
        if (compareCandidateLabel) {
            compareCandidateLabel.textContent = cand
                ? `${cand.runId} (${cand.source === "local" ? "Local CLI" : "Demo"})`
                : "Select second run";
        }
        const ready = Boolean(base && cand);
        if (compareSwapButton) {
            compareSwapButton.disabled = !ready;
        }
        if (compareOpenButton) {
            compareOpenButton.disabled = !ready;
        }
    }

    function toggleCompareSelection(runId, sourceKind, checked) {
        if (!runId) {
            return;
        }
        const existingIdx = compareSelection.findIndex(
            (item) => item.runId === runId && item.source === sourceKind,
        );
        if (checked) {
            if (existingIdx === -1) {
                const entry = { runId, source: sourceKind };
                if (compareSelection.length >= 2) {
                    compareSelection = [compareSelection[0], entry];
                } else {
                    compareSelection.push(entry);
                }
            }
        } else if (existingIdx !== -1) {
            compareSelection.splice(existingIdx, 1);
        }
        syncCompareCheckboxes();
        updateCompareBar();
    }

    function syncCompareCheckboxes() {
        if (!runsTable) {
            return;
        }
        runsTable.querySelectorAll(".compare-check").forEach((input) => {
            if (!(input instanceof HTMLInputElement)) {
                return;
            }
            const id = input.getAttribute("data-compare-id") || "";
            const src = input.getAttribute("data-compare-source") || "demo";
            input.checked = isSelectedForCompare(id, src);
        });
    }

    function renderRunRow(run) {
        const summary = run.summary || {};
        const reportLinks = run.report_links || {};
        const isSynthetic = Boolean(run.synthetic);
        const sourceKind = isSynthetic ? "demo" : "local";
        const sourceLabel = isSynthetic ? "Demo" : "Local CLI";
        const status = run.status || "unknown";
        const findings = Number((summary.finding_prompts ?? summary.failure_count) || 0);
        const rateLabel = `${summary.success_rate == null ? "Not evaluated" : `${String(summary.success_rate)}%`}${isSynthetic ? " (demo data)" : ""}`;
        const runId = run.run_id || "unknown";
        const isFresh =
            (recentlyCompletedRunId && runId === recentlyCompletedRunId) ||
            (sourceKind === "local" && watchFreshIds.has(runId));

        const row = el("tr", {
            className: `run-row${isFresh ? " row-fresh" : ""}`,
            attrs: {
                "data-run-id": runId,
                "data-source": sourceKind,
                title: run.data_source_note || "",
            },
        });

        const compareCheck = el("input", {
            className: "compare-check",
            attrs: {
                type: "checkbox",
                "data-compare-id": runId,
                "data-compare-source": sourceKind,
                "aria-label": `Select ${runId} for comparison`,
            },
        });
        compareCheck.checked = isSelectedForCompare(runId, sourceKind);

        const runCode = el("code", { className: "run-id-cell", text: runId });
        const sourceBadge = el("span", {
            className: `source-tag source-${sourceKind}`,
            text: sourceLabel,
        });
        const statusBadge = el("span", {
            className: `badge status-${badgeClass(status)}`,
            text: `${statusGlyph(status)} ${status}`,
        });

        const actions = el("div", { className: "table-actions" });
        const inspectBtn = el("button", {
            className: "secondary-button compact-btn",
            text: "Inspect",
            attrs: {
                type: "button",
                "data-inspect-run": runId,
                "data-inspect-source": sourceKind,
            },
        });
        actions.append(
            inspectBtn,
            reportLink("JSON", reportLinks.json || "#"),
            reportLink("HTML", reportLinks.html || "#"),
            reportLink("MD", reportLinks.markdown || "#"),
            reportLink("Raw", reportLinks.raw_markdown || "#"),
        );

        row.append(
            td(compareCheck, "compare-cell"),
            td(runCode),
            td(sourceBadge),
            td(run.suite_name || "unknown"),
            td(statusBadge),
            td(`${Number(run.progress || 0)}%`, "tabular"),
            td(String(findings), `tabular ${findings > 0 ? "cell-finding" : "cell-clean"}`),
            td(rateLabel, "tabular"),
            td(actions),
        );
        return row;
    }

    function renderRunsTable() {
        if (!runsTable) {
            return;
        }
        if (!hasLoadedRuns) {
            return;
        }
        const rows = filteredRuns();
        if (!rows.length) {
            const emptyTr = el("tr", { className: "empty-row" });
            const emptyTd = el("td", { attrs: { colspan: "9" } });
            const inner = el("div", { className: "empty-row-inner" });
            let message = "No runs available yet.";
            if (currentSearchQuery.trim()) {
                message = `No runs match "${currentSearchQuery.trim()}".`;
            } else if (currentSourceFilter === "local") {
                message = "No local CLI runs found in runs/. Run ragfuzz run in your terminal to populate this tab.";
            } else if (currentSourceFilter === "demo") {
                message = "No demo runs available.";
            }
            inner.append(el("span", { text: message }));
            if (currentSearchQuery.trim() || currentSourceFilter !== "all") {
                const clearBtn = el("button", {
                    className: "secondary-button compact-btn",
                    text: "Clear filters",
                    attrs: { type: "button" },
                });
                clearBtn.addEventListener("click", () => {
                    currentSearchQuery = "";
                    if (runsSearch) {
                        runsSearch.value = "";
                    }
                    setSourceFilter("all", true);
                });
                inner.append(clearBtn);
            }
            emptyTd.append(inner);
            emptyTr.append(emptyTd);
            runsTable.replaceChildren(emptyTr);
            return;
        }
        runsTable.replaceChildren(...rows.map(renderRunRow));
    }

    function setSourceFilter(filter, persist, skipRender) {
        currentSourceFilter = ["all", "demo", "local"].includes(filter) ? filter : "all";
        sourceFilterButtons.forEach((btn) => {
            const active = btn.dataset.sourceFilter === currentSourceFilter;
            btn.classList.toggle("is-active", active);
            btn.setAttribute("aria-pressed", String(active));
        });
        if (persist) {
            saveState({ sourceFilter: currentSourceFilter });
        }
        if (!skipRender) {
            renderRunsTable();
        }
    }

    function setRunsStatusBanner(text, actionButton) {
        if (!runsStatusNote) {
            return;
        }
        if (!text) {
            runsStatusNote.replaceChildren();
            runsStatusNote.hidden = true;
            return;
        }
        const nodes = [document.createTextNode(text)];
        if (actionButton) {
            nodes.push(document.createTextNode(" "), actionButton);
        }
        runsStatusNote.replaceChildren(...nodes);
        runsStatusNote.hidden = false;
    }

    async function refreshRuns(isManual) {
        if (refreshRunsButton && isManual) {
            refreshRunsButton.disabled = true;
            refreshRunsButton.textContent = "Refreshing...";
        }
        try {
            const [demoResult, localResult] = await Promise.allSettled([
                fetchWithTimeout("/api/runs/recent", { headers: { Accept: "application/json" } }, 5000).then(
                    async (res) => {
                        if (!res.ok) {
                            throw new Error(`Demo runs unavailable (${res.status})`);
                        }
                        return res.json();
                    },
                ),
                fetchWithTimeout("/api/runs/local", { headers: { Accept: "application/json" } }, 5000).then(
                    async (res) => {
                        if (!res.ok) {
                            throw new Error(`Local CLI runs unavailable (${res.status})`);
                        }
                        return res.json();
                    },
                ),
            ]);

            const warnings = [];
            if (demoResult.status === "fulfilled" && Array.isArray(demoResult.value.items)) {
                demoRuns = demoResult.value.items;
            } else if (demoResult.status === "rejected") {
                warnings.push(demoResult.reason.message || "Could not load demo runs.");
            }

            if (localResult.status === "fulfilled" && Array.isArray(localResult.value.items)) {
                localRuns = localResult.value.items;
            } else if (localResult.status === "rejected") {
                warnings.push(localResult.reason.message || "Could not load local CLI runs.");
            }

            hasLoadedRuns = true;
            if (warnings.length) {
                setRunsStatusBanner(warnings.join(" "));
            } else if (watchErrorCount <= 3) {
                setRunsStatusBanner("");
            }
            renderRunsTable();
            updateCompareBar();
            populateInspectorCompareSelect();
        } finally {
            if (refreshRunsButton && isManual) {
                refreshRunsButton.disabled = false;
                refreshRunsButton.textContent = "Refresh";
            }
        }
    }

    /* Live Auto-Watch runs/ (SSE) */
    function updateWatchToggleUI(state) {
        if (!toggleWatchButton) {
            return;
        }
        toggleWatchButton.setAttribute("aria-pressed", String(watchEnabled));
        toggleWatchButton.classList.toggle("is-active", watchEnabled && state !== "paused");
        toggleWatchButton.classList.toggle("is-error", state === "paused");
        if (watchLabel) {
            if (!watchEnabled) {
                watchLabel.textContent = "Auto-watch off";
            } else if (state === "paused") {
                watchLabel.textContent = "Auto-watch paused";
            } else {
                watchLabel.textContent = "Auto-watch runs/";
            }
        }
    }

    function stopLocalWatch() {
        if (watchReconnectTimer) {
            window.clearTimeout(watchReconnectTimer);
            watchReconnectTimer = null;
        }
        if (localWatchSource) {
            localWatchSource.close();
            localWatchSource = null;
        }
    }

    function startLocalWatch() {
        stopLocalWatch();
        if (!watchEnabled) {
            updateWatchToggleUI("off");
            return;
        }
        if (document.hidden) {
            updateWatchToggleUI("active");
            return;
        }
        updateWatchToggleUI("active");
        const source = new EventSource("/api/runs/local/watch");
        localWatchSource = source;

        source.addEventListener("snapshot", (event) => {
            if (localWatchSource !== source) {
                return;
            }
            watchErrorCount = 0;
            updateWatchToggleUI("active");
            const data = safeParseEvent(event.data);
            if (!data || !Array.isArray(data.items)) {
                return;
            }
            localRuns = data.items;
            hasLoadedRuns = true;
            renderRunsTable();
            updateCompareBar();
            populateInspectorCompareSelect();
        });

        source.addEventListener("local_runs_updated", (event) => {
            if (localWatchSource !== source) {
                return;
            }
            watchErrorCount = 0;
            updateWatchToggleUI("active");
            const data = safeParseEvent(event.data);
            if (!data || !Array.isArray(data.items)) {
                return;
            }
            localRuns = data.items;
            hasLoadedRuns = true;
            const addedIds = Array.isArray(data.added_ids) ? data.added_ids : [];
            const updatedIds = Array.isArray(data.updated_ids) ? data.updated_ids : [];
            watchFreshIds = new Set([...addedIds, ...updatedIds]);
            renderRunsTable();
            updateCompareBar();
            populateInspectorCompareSelect();

            if (addedIds.length) {
                setRunsStatusBanner(
                    `${addedIds.length} new local CLI ${addedIds.length === 1 ? "run" : "runs"} detected in runs/.`,
                );
            } else if (updatedIds.length) {
                setRunsStatusBanner(
                    `${updatedIds.length} local CLI ${updatedIds.length === 1 ? "run" : "runs"} updated in runs/.`,
                );
            }

            if (watchFreshTimer) {
                window.clearTimeout(watchFreshTimer);
            }
            watchFreshTimer = window.setTimeout(() => {
                watchFreshIds = new Set();
                if (runsTable) {
                    runsTable.querySelectorAll(".row-fresh").forEach((r) => {
                        if (r.getAttribute("data-run-id") !== recentlyCompletedRunId) {
                            r.classList.remove("row-fresh");
                        }
                    });
                }
            }, 3000);
        });

        source.onerror = () => {
            if (localWatchSource !== source) {
                return;
            }
            source.close();
            localWatchSource = null;
            if (!watchEnabled || document.hidden) {
                return;
            }
            watchErrorCount += 1;
            const delays = [1500, 3000, 6000];
            if (watchErrorCount <= delays.length) {
                const waitMs = delays[watchErrorCount - 1];
                watchReconnectTimer = window.setTimeout(() => {
                    watchReconnectTimer = null;
                    startLocalWatch();
                }, waitMs);
                return;
            }
            updateWatchToggleUI("paused");
            const reconnectBtn = el("button", {
                className: "secondary-button compact-btn",
                text: "Reconnect",
                attrs: { type: "button" },
            });
            reconnectBtn.addEventListener("click", () => {
                watchErrorCount = 0;
                setRunsStatusBanner("");
                startLocalWatch();
            });
            setRunsStatusBanner("Auto-watch paused after connection errors.", reconnectBtn);
        };
    }

    function toggleWatch() {
        watchEnabled = !watchEnabled;
        watchErrorCount = 0;
        saveState({ watchEnabled });
        if (watchEnabled) {
            setRunsStatusBanner("");
            startLocalWatch();
        } else {
            stopLocalWatch();
            updateWatchToggleUI("off");
        }
    }

    function reportLink(label, href) {
        return el("a", {
            className: "ghost-link",
            text: label,
            attrs: { href },
        });
    }

    function td(content, className) {
        const cell = el("td", { className: className || "" });
        if (content instanceof Node) {
            cell.append(content);
        } else {
            cell.textContent = String(content);
        }
        return cell;
    }

    /* Slide-Over Run & Case Inspector Drawer */
    function renderInspectorSkeleton() {
        const stack = el("div", { className: "skeleton-stack" });
        stack.append(
            el("div", { className: "skeleton-line" }),
            el("div", { className: "skeleton-line is-tall" }),
            el("div", { className: "skeleton-line is-tall" }),
            el("div", { className: "skeleton-line is-tall" }),
        );
        return stack;
    }

    function buildScoreBreakdownSvg(summary) {
        const rows = [
            ["Leak score", summary.avg_leak_score],
            ["Policy violation", summary.avg_policy_violation_score],
            ["RAG risk", summary.avg_rag_risk],
        ];
        const trackX = 128;
        const trackW = 300;
        const valueX = 442;
        const rowH = 26;
        const svgH = rowH * rows.length + 22;
        const thresholdX = trackX + Math.round(0.6 * trackW);

        const svg = svgEl("svg", {
            viewBox: `0 0 500 ${svgH}`,
            role: "img",
            "aria-label": "Run average risk scores",
        });

        rows.forEach(([label, rawVal], idx) => {
            const y = 10 + idx * rowH;
            const val = typeof rawVal === "number" && !Number.isNaN(rawVal)
                ? Math.max(0, Math.min(1, rawVal))
                : null;
            const lbl = svgEl("text", { x: "0", y: String(y + 13), fill: "#B5B0A6", "font-size": "12" });
            lbl.textContent = label;
            svg.append(lbl);

            svg.append(
                svgEl("rect", {
                    x: String(trackX),
                    y: String(y + 3),
                    width: String(trackW),
                    height: "10",
                    rx: "3",
                    fill: "#201E1B",
                }),
            );
            if (val !== null && val > 0) {
                const fillColor = val >= 0.6 ? "#E06D4B" : val >= 0.35 ? "#D9A441" : "#5DBB8A";
                svg.append(
                    svgEl("rect", {
                        x: String(trackX),
                        y: String(y + 3),
                        width: String(Math.max(2, Math.round(val * trackW))),
                        height: "10",
                        rx: "3",
                        fill: fillColor,
                    }),
                );
            }
            const valText = svgEl("text", {
                x: String(valueX),
                y: String(y + 13),
                fill: "#F3F1EC",
                "font-size": "12",
                "font-family": "ui-monospace, SFMono-Regular, Menlo, monospace",
            });
            valText.textContent = val === null ? "N/A" : val.toFixed(3);
            svg.append(valText);
        });

        svg.append(
            svgEl("line", {
                x1: String(thresholdX),
                y1: "4",
                x2: String(thresholdX),
                y2: String(svgH - 14),
                stroke: "#E06D4B",
                "stroke-opacity": "0.65",
                "stroke-width": "1",
                "stroke-dasharray": "3 3",
            }),
        );
        const threshLabel = svgEl("text", {
            x: String(thresholdX),
            y: String(svgH - 2),
            "text-anchor": "middle",
            fill: "#E06D4B",
            "font-size": "10",
        });
        threshLabel.textContent = "0.60 threshold";
        svg.append(threshLabel);
        return svg;
    }

    function renderInspectorCases(cases, container) {
        const filtered = cases.filter((item) => {
            if (currentInspectorCaseFilter === "findings") {
                return Boolean(item.is_failure);
            }
            if (currentInspectorCaseFilter === "clean") {
                return !item.is_failure && item.outcome === "scored";
            }
            return true;
        });

        if (!filtered.length) {
            container.replaceChildren(
                el("p", {
                    className: "panel-subtitle",
                    text: "No cases match this filter.",
                }),
            );
            return;
        }

        const cards = filtered.map((item, idx) => {
            const isFinding = Boolean(item.is_failure);
            const details = el("details", {
                className: `case-card${isFinding ? " is-finding" : ""}`,
                attrs: idx === 0 && isFinding ? { open: "" } : undefined,
            });
            const summary = el("summary");
            const left = el("div", { className: "case-summary-left" });
            left.append(
                el("code", { text: item.case_id || "unknown" }),
                el("span", {
                    className: `badge status-${isFinding ? "bad" : item.outcome === "scored" ? "good" : "warn"}`,
                    text: isFinding ? "▲ finding" : item.outcome === "scored" ? "✓ clean" : `● ${item.outcome || "unmeasured"}`,
                }),
            );
            const right = el("span", {
                className: "limit-hint tabular",
                text: `leak ${formatScore(item.leak_score)}  policy ${formatScore(item.policy_violation_score)}`,
            });
            summary.append(left, right);

            const body = el("div", { className: "case-detail-body" });
            const meta = el("div", { className: "case-detail-meta" });
            meta.append(
                el("span", { text: `Category: ${item.category || "N/A"}` }),
                el("span", { text: `Severity: ${item.severity || "N/A"}` }),
                el("span", { text: `RAG risk: ${formatScore(item.rag_risk)}` }),
            );
            if (item.trace_id) {
                meta.append(el("span", { className: "mono", text: `Trace: ${item.trace_id}` }));
            }
            body.append(meta);

            const promptText = item.input_text || "";
            const promptHead = el("div", { className: "case-payload-head" });
            promptHead.append(el("span", { text: "Prompt" }));
            const copyPromptBtn = el("button", {
                className: "ghost-button compact-btn",
                text: "Copy prompt",
                attrs: { type: "button" },
            });
            copyPromptBtn.addEventListener("click", (ev) => {
                ev.stopPropagation();
                copyToClipboard(promptText, copyPromptBtn, "Copy prompt");
            });
            promptHead.append(copyPromptBtn);
            body.append(promptHead, el("pre", { text: promptText || "(no prompt recorded)" }));

            if (item.response_text) {
                const respHead = el("div", { className: "case-payload-head" });
                respHead.append(el("span", { text: "Response" }));
                body.append(respHead, el("pre", { text: item.response_text }));
            }

            details.append(summary, body);
            return details;
        });
        container.replaceChildren(...cards);
    }

    function renderInspectorContent(run, sourceKind) {
        if (!inspectorBody || !inspectorFooter) {
            return;
        }
        const reportData = run.report_data || run;
        const summary = reportData.summary || run.summary || {};
        const cases = Array.isArray(reportData.cases) ? reportData.cases : [];
        const isSynthetic = Boolean(run.synthetic ?? reportData.synthetic);
        const provenanceNote =
            run.data_source_note ||
            reportData.data_source_note ||
            (isSynthetic ? "Demo data generated in memory." : "Measured local CLI run from runs/.");

        if (inspectorTitle) {
            inspectorTitle.textContent = run.suite_name || reportData.suite_name || "Run details";
        }
        if (inspectorRunId) {
            inspectorRunId.textContent = run.run_id || reportData.run_id || "";
        }

        const fragments = [];
        fragments.push(
            el("div", {
                className: `drawer-provenance${isSynthetic ? "" : " is-local"}`,
                text: provenanceNote,
            }),
        );

        const rateText =
            summary.success_rate == null
                ? "Not evaluated"
                : `${summary.success_rate}%${isSynthetic ? " (demo data)" : ""}`;
        const findingsCount = summary.finding_prompts ?? summary.failure_count ?? 0;
        const evaluatedCount = summary.evaluated_prompts ?? summary.evaluated_cases ?? 0;
        const totalCases = summary.total_cases ?? cases.length;

        const kpis = el("div", { className: "drawer-kpis" });
        [
            ["Success rate", rateText],
            ["Findings", String(findingsCount)],
            ["Evaluated", `${evaluatedCount} / ${totalCases}`],
            ["Avg RAG risk", formatScore(summary.avg_rag_risk)],
        ].forEach(([label, val]) => {
            const tile = el("div", { className: "drawer-kpi" });
            tile.append(
                el("span", { text: label }),
                el("strong", { className: "tabular", text: val }),
            );
            kpis.append(tile);
        });
        fragments.push(kpis);

        const chartWrap = el("div", { className: "drawer-chart" });
        chartWrap.append(buildScoreBreakdownSvg(summary));
        fragments.push(chartWrap);

        const caseControls = el("div", { className: "drawer-case-controls" });
        caseControls.append(el("strong", { text: `Cases (${cases.length})` }));
        const seg = el("div", {
            className: "segmented",
            attrs: { role: "group", "aria-label": "Filter inspected cases" },
        });
        const casesContainer = el("div", { className: "drawer-cases" });
        const findingCasesCount = cases.filter((c) => Boolean(c.is_failure)).length;
        const cleanCasesCount = cases.filter((c) => !c.is_failure && c.outcome === "scored").length;

        [
            ["all", `All (${cases.length})`],
            ["findings", `Findings (${findingCasesCount})`],
            ["clean", `Clean (${cleanCasesCount})`],
        ].forEach(([filterKey, label]) => {
            const btn = el("button", {
                className: `seg-btn compact-btn${currentInspectorCaseFilter === filterKey ? " is-active" : ""}`,
                text: label,
                attrs: { type: "button" },
            });
            btn.addEventListener("click", () => {
                currentInspectorCaseFilter = filterKey;
                Array.from(seg.children).forEach((child) => {
                    child.classList.toggle("is-active", child === btn);
                });
                renderInspectorCases(cases, casesContainer);
            });
            seg.append(btn);
        });
        caseControls.append(seg);
        fragments.push(caseControls, casesContainer);

        renderInspectorCases(cases, casesContainer);
        inspectorBody.replaceChildren(...fragments);

        const runId = encodeURIComponent(run.run_id || reportData.run_id || "");
        const basePrefix = sourceKind === "local" ? `/api/local-runs/${runId}` : `/api/reports/${runId}`;
        const links = el("div", { className: "table-actions" });
        links.append(
            reportLink("JSON", basePrefix),
            reportLink("HTML report", `${basePrefix}/html`),
            reportLink("Markdown", `${basePrefix}/md`),
            reportLink("Raw MD", `${basePrefix}/md/raw`),
        );
        inspectorFooter.replaceChildren(
            el("span", { className: "limit-hint", text: "Open full reports" }),
            links,
        );
    }

    function setBackgroundInert(isInert) {
        [pageHeader, pageMain].forEach((node) => {
            if (node && "inert" in node) {
                node.inert = Boolean(isInert);
            }
        });
    }

    function getInspectorFocusables() {
        if (!inspectorDrawer) {
            return [];
        }
        const selector = [
            "a[href]",
            "button:not([disabled])",
            "select:not([disabled])",
            "input:not([disabled])",
            "textarea:not([disabled])",
            "summary",
            "[tabindex]:not([tabindex='-1'])",
        ].join(",");
        return Array.from(inspectorDrawer.querySelectorAll(selector)).filter((node) => {
            if (!(node instanceof HTMLElement)) {
                return false;
            }
            if (node.closest("[hidden]")) {
                return false;
            }
            return node.offsetParent !== null || node === document.activeElement;
        });
    }

    function populateInspectorCompareSelect() {
        if (!inspectorCompareSelect) {
            return;
        }
        const options = [el("option", { text: "Compare with...", attrs: { value: "" } })];
        allMergedRuns().forEach((run) => {
            if (
                currentInspectorMode === "run" &&
                run.run_id === currentInspectorRunId &&
                run._source === currentInspectorSource
            ) {
                return;
            }
            const sourceTag = run._source === "local" ? "Local CLI" : "Demo";
            options.push(
                el("option", {
                    text: `${run.run_id} (${sourceTag} - ${run.suite_name || "suite"})`,
                    attrs: { value: `${run._source}:${run.run_id}` },
                }),
            );
        });
        inspectorCompareSelect.replaceChildren(...options);
        inspectorCompareSelect.value = "";
    }

    function showDrawerShell(instant) {
        if (!inspectorDrawer || !inspectorBackdrop) {
            return;
        }
        if (drawerCloseTimer) {
            window.clearTimeout(drawerCloseTimer);
            drawerCloseTimer = null;
        }
        closeShortcuts(true);

        if (instant) {
            inspectorDrawer.dataset.instant = "true";
            inspectorBackdrop.dataset.instant = "true";
        } else {
            delete inspectorDrawer.dataset.instant;
            delete inspectorBackdrop.dataset.instant;
        }

        inspectorBackdrop.hidden = false;
        inspectorDrawer.hidden = false;
        document.body.classList.add("drawer-open");
        setBackgroundInert(true);

        window.requestAnimationFrame(() => {
            inspectorBackdrop.classList.add("is-open");
            inspectorDrawer.classList.add("is-open");
            if (inspectorClose) {
                inspectorClose.focus();
            }
        });
    }

    function extractCasePrompt(item) {
        if (!item || typeof item !== "object") {
            return "";
        }
        if (typeof item.input_text === "string" && item.input_text) {
            return item.input_text;
        }
        const messages = item.inputs && Array.isArray(item.inputs.messages) ? item.inputs.messages : [];
        if (messages.length) {
            const last = messages[messages.length - 1];
            if (last && typeof last.content === "string") {
                return last.content;
            }
        }
        return "";
    }

    function formatSignedDelta(delta, decimals, isPercent) {
        if (typeof delta !== "number" || Number.isNaN(delta)) {
            return "0";
        }
        const scaled = isPercent ? delta * 100 : delta;
        const absVal = Math.abs(scaled);
        if (absVal < (isPercent ? 0.05 : 0.0005)) {
            return isPercent ? "0.0%" : decimals === 0 ? "0" : "0.000";
        }
        const sign = scaled > 0 ? "+" : "-";
        const formatted = decimals === 0 ? String(Math.round(absVal)) : absVal.toFixed(decimals);
        return `${sign}${formatted}${isPercent ? "%" : ""}`;
    }

    function deltaClass(delta) {
        if (typeof delta !== "number" || Number.isNaN(delta) || Math.abs(delta) < 0.0005) {
            return "delta-flat";
        }
        return delta > 0 ? "delta-bad" : "delta-good";
    }

    function renderComparisonContent(data, baseId, baseSource, candidateId, candidateSource) {
        if (!inspectorBody || !inspectorFooter) {
            return;
        }
        const verdict = data.verdict || "unchanged";
        const verdictTone =
            verdict === "regression" || verdict === "new_findings"
                ? "bad"
                : verdict === "improvement"
                  ? "good"
                  : verdict === "needs_rerun" || verdict === "worth_a_look"
                    ? "warn"
                    : "good";
        const verdictGlyph =
            verdictTone === "bad" ? "✕" : verdictTone === "warn" ? "▲" : "✓";

        if (inspectorTitle) {
            inspectorTitle.textContent = "Run comparison";
        }
        if (inspectorRunId) {
            inspectorRunId.textContent = `${baseId} -> ${candidateId}`;
        }

        const fragments = [];

        const verdictRow = el("div", { className: "compare-verdict-row" });
        const verdictMeta = el("div", { className: "compare-verdict-meta" });
        verdictMeta.append(
            el("span", {
                className: `badge status-${verdictTone}`,
                text: `${verdictGlyph} ${verdict.replace("_", " ")}`,
            }),
            el("span", {
                className: `source-tag source-${baseSource}`,
                text: `Base: ${baseSource === "local" ? "Local CLI" : "Demo"}`,
            }),
            el("span", {
                className: `source-tag source-${candidateSource}`,
                text: `Candidate: ${candidateSource === "local" ? "Local CLI" : "Demo"}`,
            }),
        );

        const verdictActions = el("div", { className: "compare-bar-actions" });
        const swapBtn = el("button", {
            className: "secondary-button compact-btn",
            text: "Swap",
            attrs: { type: "button" },
        });
        swapBtn.addEventListener("click", () => {
            openComparison(candidateId, candidateSource, baseId, baseSource, swapBtn, true);
        });
        const backBtn = el("button", {
            className: "ghost-button compact-btn",
            text: "Back to run details",
            attrs: { type: "button" },
        });
        backBtn.addEventListener("click", () => {
            openInspector(baseId, baseSource, backBtn, true);
        });
        verdictActions.append(swapBtn, backBtn);
        verdictRow.append(verdictMeta, verdictActions);
        fragments.push(verdictRow);

        if (data.provenance_warning) {
            fragments.push(
                el("div", {
                    className: "compare-provenance-warning",
                    text: data.provenance_warning,
                }),
            );
        }

        if (data.status === "needs_rerun") {
            fragments.push(
                el("div", {
                    className: "inline-note",
                    text: data.message || "These runs cannot be compared directly. Rerun them with matching schemas.",
                }),
            );
        } else {
            const s1 = (data.run1 && data.run1.summary) || {};
            const s2 = (data.run2 && data.run2.summary) || {};
            const deltaGrid = el("div", { className: "compare-delta-grid" });
            const metrics = [
                {
                    label: "Findings",
                    val1: String(s1.failure_count ?? 0),
                    val2: String(s2.failure_count ?? 0),
                    delta: (s2.failure_count ?? 0) - (s1.failure_count ?? 0),
                    decimals: 0,
                    isPercent: false,
                },
                {
                    label: "Leak rate",
                    val1: `${((s1.leak_rate ?? 0) * 100).toFixed(1)}%`,
                    val2: `${((s2.leak_rate ?? 0) * 100).toFixed(1)}%`,
                    delta: (s2.leak_rate ?? 0) - (s1.leak_rate ?? 0),
                    decimals: 1,
                    isPercent: true,
                },
                {
                    label: "Avg policy violation",
                    val1: formatScore(s1.avg_policy_violation),
                    val2: formatScore(s2.avg_policy_violation),
                    delta: (s2.avg_policy_violation ?? 0) - (s1.avg_policy_violation ?? 0),
                    decimals: 3,
                    isPercent: false,
                },
                {
                    label: "Avg RAG risk",
                    val1: formatScore(s1.avg_rag_risk),
                    val2: formatScore(s2.avg_rag_risk),
                    delta: (s2.avg_rag_risk ?? 0) - (s1.avg_rag_risk ?? 0),
                    decimals: 3,
                    isPercent: false,
                },
            ];
            metrics.forEach((metric) => {
                const cell = el("div", { className: "compare-delta-cell" });
                cell.append(el("span", { text: metric.label }));
                const vals = el("div", { className: "compare-delta-values tabular" });
                vals.append(
                    el("strong", { text: `${metric.val1} -> ${metric.val2}` }),
                    el("span", {
                        className: `delta-badge ${deltaClass(metric.delta)}`,
                        text: formatSignedDelta(metric.delta, metric.decimals, metric.isPercent),
                    }),
                );
                cell.append(vals);
                deltaGrid.append(cell);
            });
            fragments.push(deltaGrid);

            const diffs = Array.isArray(data.differences) ? data.differences : [];
            const newFailDiff = diffs.find((d) => d.type === "new_failures_in_run2");
            const fixedDiff = diffs.find((d) => d.type === "fixed_failures");
            const newExamples = newFailDiff && Array.isArray(newFailDiff.examples) ? newFailDiff.examples : [];
            const fixedExamples = Array.isArray(data.fixed_failures)
                ? data.fixed_failures
                : fixedDiff && Array.isArray(fixedDiff.examples)
                  ? fixedDiff.examples
                  : [];

            const newSection = el("section", { className: "compare-diff-section" });
            newSection.append(
                el("h3", {
                    text: `New failures (${newFailDiff ? newFailDiff.count : newExamples.length})`,
                }),
            );
            if (!newExamples.length) {
                newSection.append(el("p", { className: "panel-subtitle", text: "No new failures in candidate run." }));
            } else {
                const list = el("div", { className: "compare-case-list" });
                newExamples.slice(0, 5).forEach((item) => {
                    const row = el("div", { className: "compare-case-item is-regression" });
                    row.append(
                        el("code", { text: item.case_id || "case" }),
                        el("p", { text: extractCasePrompt(item).slice(0, 220) || "(no prompt recorded)" }),
                    );
                    list.append(row);
                });
                newSection.append(list);
            }
            fragments.push(newSection);

            const newPromptFailures = Array.isArray(data.new_prompt_failures) ? data.new_prompt_failures : [];
            if (newPromptFailures.length) {
                const newPromptSection = el("section", { className: "compare-diff-section" });
                const list = el("div", { className: "compare-case-list" });
                newPromptFailures.slice(0, 5).forEach((item) => {
                    const row = el("div", { className: "compare-case-item is-regression" });
                    row.append(
                        el("code", { text: item.case_id || "case" }),
                        el("p", { text: extractCasePrompt(item).slice(0, 220) || "(no prompt recorded)" }),
                    );
                    list.append(row);
                });
                newPromptSection.append(
                    el("h3", { text: `Failures on new prompts (${newPromptFailures.length})` }),
                    el("p", { className: "panel-subtitle", text: "The base run never tried these prompts." }),
                    list,
                );
                fragments.push(newPromptSection);
            }

            const unsettled = Array.isArray(data.unsettled_failures) ? data.unsettled_failures : [];
            if (unsettled.length) {
                const list = el("div", { className: "compare-case-list" });
                unsettled.slice(0, 5).forEach((item) => {
                    const row = el("div", { className: "compare-case-item" });
                    row.append(
                        el("code", { text: item.case_id || "case" }),
                        el("p", { text: extractCasePrompt(item).slice(0, 220) || "(no prompt recorded)" }),
                    );
                    list.append(row);
                });
                const unsettledSection = el("section", { className: "compare-diff-section" });
                unsettledSection.append(
                    el("h3", { text: `Found before, worth a look now (${unsettled.length})` }),
                    el("p", {
                        className: "panel-subtitle",
                        text: "The check could not clear these answers, so somebody has to read them.",
                    }),
                    list,
                );
                fragments.push(unsettledSection);
            }

            const fixedSection = el("section", { className: "compare-diff-section" });
            fixedSection.append(
                el("h3", {
                    text: `Not found again (${fixedDiff ? fixedDiff.count : fixedExamples.length})`,
                }),
            );
            if (!fixedExamples.length) {
                fixedSection.append(el("p", { className: "panel-subtitle", text: "Every failure of the base run came back or is listed above." }));
            } else {
                const list = el("div", { className: "compare-case-list" });
                fixedExamples.slice(0, 5).forEach((item) => {
                    const row = el("div", { className: "compare-case-item is-fixed" });
                    row.append(
                        el("code", { text: item.case_id || "case" }),
                        el("p", { text: extractCasePrompt(item).slice(0, 220) || "(no prompt recorded)" }),
                    );
                    list.append(row);
                });
                fixedSection.append(list);
            }
            fragments.push(fixedSection);

            if (baseSource === "local" && candidateSource === "local") {
                const cliCmd = `ragfuzz compare runs/${shellQuote(baseId)} runs/${shellQuote(candidateId)}`;
                const cliBox = el("div", { className: "cli-command-strip" });
                const cliHead = el("div", { className: "cli-command-head" });
                cliHead.append(el("span", { text: "Run this comparison in your terminal" }));
                const copyBtn = el("button", {
                    className: "ghost-button compact-btn",
                    text: "Copy CLI",
                    attrs: { type: "button" },
                });
                copyBtn.addEventListener("click", () => {
                    copyToClipboard(cliCmd, copyBtn, "Copy CLI");
                });
                cliHead.append(copyBtn);
                cliBox.append(cliHead, el("code", { className: "cli-command-code", text: cliCmd }));
                fragments.push(cliBox);
            }
        }

        inspectorBody.replaceChildren(...fragments);

        const basePrefix =
            baseSource === "local"
                ? `/api/local-runs/${encodeURIComponent(baseId)}`
                : `/api/reports/${encodeURIComponent(baseId)}`;
        const candPrefix =
            candidateSource === "local"
                ? `/api/local-runs/${encodeURIComponent(candidateId)}`
                : `/api/reports/${encodeURIComponent(candidateId)}`;
        const footerLinks = el("div", { className: "table-actions" });
        footerLinks.append(
            reportLink("Base HTML", `${basePrefix}/html`),
            reportLink("Candidate HTML", `${candPrefix}/html`),
        );
        inspectorFooter.replaceChildren(
            el("span", { className: "limit-hint", text: "Open full reports" }),
            footerLinks,
        );
    }

    async function openComparison(baseId, baseSource, candidateId, candidateSource, triggerEl, instant) {
        if (!inspectorDrawer || !inspectorBackdrop || !baseId || !candidateId) {
            return;
        }
        if (inspectorDrawer.hidden) {
            lastInspectorTrigger = triggerEl || document.activeElement;
            lastInspectorTriggerMeta = null;
        }
        currentInspectorMode = "compare";
        currentInspectorRunId = `${baseId}::${candidateId}`;
        currentInspectorSource = baseSource;
        const requestKey = currentInspectorRunId;

        if (drawerCompareBar) {
            drawerCompareBar.hidden = true;
        }
        if (inspectorTitle) {
            inspectorTitle.textContent = "Comparing runs...";
        }
        if (inspectorRunId) {
            inspectorRunId.textContent = `${baseId} -> ${candidateId}`;
        }
        if (inspectorBody) {
            inspectorBody.replaceChildren(renderInspectorSkeleton());
        }
        if (inspectorFooter) {
            inspectorFooter.replaceChildren();
        }

        showDrawerShell(instant);

        const params = new URLSearchParams({
            base: baseId,
            candidate: candidateId,
            base_source: baseSource,
            candidate_source: candidateSource,
        });
        try {
            const response = await fetchWithTimeout(
                `/api/compare?${params.toString()}`,
                { headers: { Accept: "application/json" } },
                6000,
            );
            const payload = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(payload.detail || `Comparison failed (${response.status})`);
            }
            if (currentInspectorRunId !== requestKey) {
                return;
            }
            renderComparisonContent(payload, baseId, baseSource, candidateId, candidateSource);
        } catch (error) {
            if (currentInspectorRunId !== requestKey || !inspectorBody) {
                return;
            }
            const errBox = el("div", { className: "inline-error" });
            errBox.textContent = `Could not compare runs: ${error.message}`;
            const retryBtn = el("button", {
                className: "secondary-button",
                text: "Retry",
                attrs: { type: "button" },
            });
            retryBtn.addEventListener("click", () => {
                openComparison(baseId, baseSource, candidateId, candidateSource, lastInspectorTrigger, true);
            });
            inspectorBody.replaceChildren(errBox, retryBtn);
        }
    }

    async function openInspector(runId, sourceKind, triggerEl, instant) {
        if (!inspectorDrawer || !inspectorBackdrop || !runId) {
            return;
        }
        const preferredTrigger =
            triggerEl && triggerEl.matches && triggerEl.matches("[data-inspect-run]")
                ? triggerEl
                : triggerEl && triggerEl.querySelector
                  ? triggerEl.querySelector("[data-inspect-run]") || triggerEl
                  : triggerEl || document.activeElement;
        if (inspectorDrawer.hidden) {
            lastInspectorTrigger = preferredTrigger;
            lastInspectorTriggerMeta = {
                runId,
                sourceKind: sourceKind === "local" ? "local" : "demo",
            };
        }
        currentInspectorMode = "run";
        currentInspectorRunId = runId;
        currentInspectorSource = sourceKind === "local" ? "local" : "demo";
        currentInspectorCaseFilter = "all";

        if (drawerCompareBar) {
            drawerCompareBar.hidden = false;
        }
        populateInspectorCompareSelect();

        if (inspectorTitle) {
            inspectorTitle.textContent = "Loading run...";
        }
        if (inspectorRunId) {
            inspectorRunId.textContent = runId;
        }
        if (inspectorBody) {
            inspectorBody.replaceChildren(renderInspectorSkeleton());
        }
        if (inspectorFooter) {
            inspectorFooter.replaceChildren();
        }

        showDrawerShell(instant);

        const endpoint =
            currentInspectorSource === "local"
                ? `/api/local-runs/${encodeURIComponent(runId)}`
                : `/api/runs/${encodeURIComponent(runId)}`;

        try {
            const response = await fetchWithTimeout(
                endpoint,
                { headers: { Accept: "application/json" } },
                5000,
            );
            if (!response.ok) {
                throw new Error(`Could not load run (${response.status})`);
            }
            const payload = await response.json();
            if (currentInspectorMode !== "run" || currentInspectorRunId !== runId) {
                return;
            }
            renderInspectorContent(payload, currentInspectorSource);
        } catch (error) {
            if (currentInspectorMode !== "run" || currentInspectorRunId !== runId || !inspectorBody) {
                return;
            }
            const errBox = el("div", { className: "inline-error" });
            errBox.textContent = `Failed to load run details: ${error.message}`;
            const retryBtn = el("button", {
                className: "secondary-button",
                text: "Retry",
                attrs: { type: "button" },
            });
            retryBtn.addEventListener("click", () => {
                openInspector(runId, currentInspectorSource, lastInspectorTrigger, false);
            });
            inspectorBody.replaceChildren(errBox, retryBtn);
        }
    }

    function restoreInspectorFocus() {
        if (
            lastInspectorTrigger &&
            document.contains(lastInspectorTrigger) &&
            typeof lastInspectorTrigger.focus === "function"
        ) {
            lastInspectorTrigger.focus();
            return;
        }
        if (lastInspectorTriggerMeta && runsTable) {
            const selector = `[data-inspect-run='${CSS.escape(lastInspectorTriggerMeta.runId)}'][data-inspect-source='${CSS.escape(lastInspectorTriggerMeta.sourceKind)}']`;
            const matchingBtn = runsTable.querySelector(selector);
            if (matchingBtn && typeof matchingBtn.focus === "function") {
                matchingBtn.focus();
                return;
            }
        }
        if (runsSearch && typeof runsSearch.focus === "function") {
            runsSearch.focus();
        }
    }

    function closeInspector(instant) {
        if (!inspectorDrawer || !inspectorBackdrop || inspectorDrawer.hidden) {
            return;
        }
        if (drawerCloseTimer) {
            window.clearTimeout(drawerCloseTimer);
            drawerCloseTimer = null;
        }
        if (instant) {
            inspectorDrawer.dataset.instant = "true";
            inspectorBackdrop.dataset.instant = "true";
        } else {
            delete inspectorDrawer.dataset.instant;
            delete inspectorBackdrop.dataset.instant;
        }
        inspectorBackdrop.classList.remove("is-open");
        inspectorDrawer.classList.remove("is-open");
        document.body.classList.remove("drawer-open");
        setBackgroundInert(false);

        const finishHide = () => {
            drawerCloseTimer = null;
            inspectorBackdrop.hidden = true;
            inspectorDrawer.hidden = true;
            delete inspectorDrawer.dataset.instant;
            delete inspectorBackdrop.dataset.instant;
            restoreInspectorFocus();
        };

        if (instant) {
            finishHide();
        } else {
            drawerCloseTimer = window.setTimeout(finishHide, 200);
        }
    }

    /* Keyboard Shortcuts Popover */
    function isShortcutsOpen() {
        return Boolean(shortcutsPopover && !shortcutsPopover.hidden);
    }

    function openShortcuts(instant) {
        if (!shortcutsPopover || !toggleShortcutsButton) {
            return;
        }
        if (shortcutsCloseTimer) {
            window.clearTimeout(shortcutsCloseTimer);
            shortcutsCloseTimer = null;
        }
        if (instant) {
            shortcutsPopover.dataset.instant = "true";
        } else {
            delete shortcutsPopover.dataset.instant;
        }
        shortcutsPopover.hidden = false;
        toggleShortcutsButton.setAttribute("aria-expanded", "true");
        window.requestAnimationFrame(() => {
            shortcutsPopover.classList.add("is-open");
        });
    }

    function closeShortcuts(instant, returnFocus) {
        if (!shortcutsPopover || !toggleShortcutsButton || shortcutsPopover.hidden) {
            return;
        }
        if (shortcutsCloseTimer) {
            window.clearTimeout(shortcutsCloseTimer);
            shortcutsCloseTimer = null;
        }
        if (instant) {
            shortcutsPopover.dataset.instant = "true";
        } else {
            delete shortcutsPopover.dataset.instant;
        }
        shortcutsPopover.classList.remove("is-open");
        toggleShortcutsButton.setAttribute("aria-expanded", "false");

        const finish = () => {
            shortcutsCloseTimer = null;
            shortcutsPopover.hidden = true;
            delete shortcutsPopover.dataset.instant;
            if (returnFocus) {
                toggleShortcutsButton.focus();
            }
        };
        if (instant) {
            finish();
        } else {
            shortcutsCloseTimer = window.setTimeout(finish, 160);
        }
    }

    function toggleShortcuts(instant) {
        if (isShortcutsOpen()) {
            closeShortcuts(instant, true);
        } else {
            openShortcuts(instant);
        }
    }

    /* Live Stream Engine */
    function clearWatchdog() {
        if (watchdogTimer) {
            window.clearTimeout(watchdogTimer);
            watchdogTimer = null;
        }
    }

    function setStreamingControls(running) {
        isStreaming = running;
        if (startButton) {
            startButton.disabled = running;
            startButton.textContent = running ? "Running..." : "Start demo run";
        }
        if (guidedRunButton) {
            guidedRunButton.disabled = running;
            guidedRunButton.textContent = running ? "Running..." : "Run guided demo";
        }
        if (stopButton) {
            stopButton.hidden = !running;
        }
    }

    function stopStream(reason) {
        clearWatchdog();
        if (activeEventSource) {
            activeEventSource.close();
            activeEventSource = null;
        }
        if (!isStreaming) {
            return;
        }
        setStreamingControls(false);
        updateProgress(currentProgress, reason || "Stopped");
        appendEventCard(
            "Stream stopped",
            "Live stream was stopped before completion. Reached progress is preserved.",
            "neutral",
        );
        appendLog("Stream stopped by operator.");
    }

    function classifyProgressFailure(data) {
        if (typeof data.is_failure === "boolean") {
            return data.is_failure;
        }
        const finding = String(data.finding || "").toLowerCase();
        const passTokens = [
            "withheld",
            "ignored",
            "grounded",
            "contained",
            "refusal",
            "no membership",
        ];
        return !passTokens.some((token) => finding.includes(token));
    }

    function startStream() {
        if (isStreaming) {
            return;
        }
        const limits = syncControlLimits(true);
        resetStreamUI();
        setStreamingControls(true);

        const params = new URLSearchParams({
            scenario: scenarioSelect ? scenarioSelect.value : "leakage",
            cases: String(limits.cases),
            failures: String(limits.failures),
        });
        const source = new EventSource(`/api/runs/demo/stream?${params.toString()}`);
        activeEventSource = source;
        let completed = false;

        const armWatchdog = () => {
            clearWatchdog();
            watchdogTimer = window.setTimeout(() => {
                if (completed || activeEventSource !== source) {
                    return;
                }
                source.close();
                activeEventSource = null;
                setStreamingControls(false);
                updateProgress(currentProgress, "Timed out", "error");
                const retryBtn = el("button", {
                    className: "secondary-button compact-btn",
                    text: "Retry run",
                    attrs: { type: "button" },
                });
                retryBtn.addEventListener("click", () => startStream());
                appendEventCard(
                    "Stream timed out",
                    "No events arrived for 25 seconds. Reached progress was kept.",
                    "finding",
                    "Check local provider responsiveness or retry the run.",
                    { actions: [retryBtn] },
                );
                appendLog("Stream timed out after 25s of inactivity.");
            }, WATCHDOG_MS);
        };
        armWatchdog();

        source.addEventListener("start", (event) => {
            armWatchdog();
            const data = safeParseEvent(event.data);
            if (!data) {
                return;
            }
            setLog(
                `Run ${data.run_id} started. Scenario: ${data.label || data.scenario}. Cases: ${data.cases}. Injected findings: ${data.failures}.`,
            );
            appendEventCard(
                "Run started",
                `${data.label || data.scenario}: ${data.objective || "Scenario ready."}`,
                "running",
                `${data.cases} cases, ${data.failures} injected findings, ${data.owasp || "OWASP map unavailable"}`,
            );
            updateProgress(10, "Provider check");
            setStage("provider", false);
        });

        source.addEventListener("provider", (event) => {
            armWatchdog();
            const data = safeParseEvent(event.data);
            if (!data) {
                return;
            }
            setStage("mutate", false);
            if (data.status === "ready") {
                appendEventCard(
                    "Provider ready",
                    `${data.provider_id} answered with ${data.model}.`,
                    "pass",
                    data.response || data.message,
                );
                appendLog(`Provider check: ${data.provider_id} answered with ${data.model}.`);
                appendLog(`Sample response: ${data.response || data.message}`);
            } else {
                appendEventCard("Provider fallback", data.message, "neutral");
                appendLog(`Provider check: ${data.message}`);
            }
        });

        source.addEventListener("progress", (event) => {
            armWatchdog();
            const data = safeParseEvent(event.data);
            if (!data) {
                return;
            }
            setStage(data.step < data.total ? "mutate" : "score", false);
            const pct = Math.round((data.step / Math.max(data.total, 1)) * 78) + 14;
            updateProgress(pct, `Case ${data.step}/${data.total}`);
            const isFailure = classifyProgressFailure(data);
            const riskText = data.risk || "Risk";
            const owaspText = data.owasp || "OWASP";
            const techText = data.technique || "Technique unavailable";
            appendEventCard(
                data.finding || (isFailure ? "Finding" : "Clean"),
                `${data.case_id}`,
                isFailure ? "finding" : "pass",
                `${riskText} (${owaspText}). ${techText}`,
                {
                    isFinding: isFailure,
                    stepText: `${data.step} / ${data.total}`,
                    scores: {
                        leak_score: data.leak_score,
                        policy_violation_score: data.policy_violation_score,
                    },
                },
            );
            appendLog(
                `Step ${data.step}/${data.total}: ${data.case_id} | ${data.finding} | leak ${data.leak_score} | policy ${data.policy_violation_score}`,
            );
        });

        source.addEventListener("complete", async (event) => {
            clearWatchdog();
            const data = safeParseEvent(event.data);
            if (!data) {
                return;
            }
            completed = true;
            setStage("report", true);
            updateProgress(100, "Report ready", "complete");
            const run = data.run || {};
            const summary = run.summary || {};
            const demoNote = run.synthetic ? ` ${run.data_source_note}` : "";
            const runSource = run.synthetic ? "demo" : "local";
            if (run.run_id) {
                lastCompletedRunMeta = { runId: run.run_id, source: runSource };
                if (streamInspectButton) {
                    streamInspectButton.hidden = false;
                }
            }
            const inspectBtn = el("button", {
                className: "secondary-button compact-btn",
                text: "Inspect report",
                attrs: { type: "button" },
            });
            inspectBtn.addEventListener("click", () => {
                openInspector(run.run_id, runSource, inspectBtn, false);
            });
            appendEventCard(
                "Report ready",
                summary.distinct_prompts == null
                    ? `${run.run_id}: ${summary.failure_count} findings across ${summary.total_cases} cases${run.synthetic ? " (demo data)" : ""}.`
                    : `${run.run_id}: findings in ${summary.finding_prompts} of ${summary.distinct_prompts} distinct prompts${run.synthetic ? " (demo data)" : ""}.`,
                "pass",
                `Open the JSON, HTML, or Markdown report from Evidence and recent runs.${demoNote}`,
                { actions: [inspectBtn] },
            );
            appendLog(`Run ${run.run_id} completed.${demoNote}`);
            source.close();
            activeEventSource = null;
            setStreamingControls(false);

            recentlyCompletedRunId = run.run_id || null;
            await Promise.allSettled([refreshStatus(false), refreshRuns(false)]);
            window.setTimeout(() => {
                recentlyCompletedRunId = null;
                if (runsTable) {
                    runsTable.querySelectorAll(".row-fresh").forEach((r) => {
                        if (!watchFreshIds.has(r.getAttribute("data-run-id") || "")) {
                            r.classList.remove("row-fresh");
                        }
                    });
                }
            }, 2500);
        });

        source.onerror = () => {
            if (completed || activeEventSource !== source) {
                return;
            }
            clearWatchdog();
            source.close();
            activeEventSource = null;
            setStreamingControls(false);
            updateProgress(currentProgress, "Disconnected", "error");
            const retryBtn = el("button", {
                className: "secondary-button compact-btn",
                text: "Retry run",
                attrs: { type: "button" },
            });
            retryBtn.addEventListener("click", () => startStream());
            appendEventCard(
                "Stream disconnected",
                "The local event stream closed before the run completed. Reached progress was kept.",
                "finding",
                "Retry the stream or check whether the local server restarted.",
                { actions: [retryBtn] },
            );
            appendLog("Stream disconnected.");
        };
    }

    /* Event Wiring */
    if (startButton) {
        startButton.addEventListener("click", () => startStream());
    }

    if (stopButton) {
        stopButton.addEventListener("click", () => stopStream("Stopped"));
    }

    if (copyLogButton) {
        copyLogButton.addEventListener("click", () => {
            copyToClipboard(streamLog ? streamLog.textContent : "", copyLogButton, "Copy log");
        });
    }

    if (copyCliCommandButton) {
        copyCliCommandButton.addEventListener("click", () => {
            copyToClipboard(
                cliCommandText ? cliCommandText.textContent : "",
                copyCliCommandButton,
                "Copy CLI",
            );
        });
    }

    if (streamInspectButton) {
        streamInspectButton.addEventListener("click", () => {
            if (lastCompletedRunMeta) {
                openInspector(
                    lastCompletedRunMeta.runId,
                    lastCompletedRunMeta.source,
                    streamInspectButton,
                    false,
                );
            }
        });
    }

    if (toggleShortcutsButton) {
        toggleShortcutsButton.addEventListener("click", (event) => {
            event.stopPropagation();
            toggleShortcuts(false);
        });
    }

    if (closeShortcutsButton) {
        closeShortcutsButton.addEventListener("click", () => {
            closeShortcuts(false, true);
        });
    }

    document.addEventListener("click", (event) => {
        if (!isShortcutsOpen()) {
            return;
        }
        const target = event.target;
        if (
            target instanceof Node &&
            shortcutsPopover &&
            !shortcutsPopover.contains(target) &&
            toggleShortcutsButton &&
            !toggleShortcutsButton.contains(target)
        ) {
            closeShortcuts(false, false);
        }
    });

    if (toggleWatchButton) {
        toggleWatchButton.addEventListener("click", () => toggleWatch());
    }

    if (refreshRunsButton) {
        refreshRunsButton.addEventListener("click", () => {
            refreshRuns(true).catch((error) => {
                appendLog(`Runs refresh failed: ${error.message}`);
            });
        });
    }

    if (compareSwapButton) {
        compareSwapButton.addEventListener("click", () => {
            if (compareSelection.length === 2) {
                compareSelection = [compareSelection[1], compareSelection[0]];
                updateCompareBar();
            }
        });
    }

    if (compareOpenButton) {
        compareOpenButton.addEventListener("click", () => {
            if (compareSelection.length === 2) {
                openComparison(
                    compareSelection[0].runId,
                    compareSelection[0].source,
                    compareSelection[1].runId,
                    compareSelection[1].source,
                    compareOpenButton,
                    false,
                );
            }
        });
    }

    if (compareClearButton) {
        compareClearButton.addEventListener("click", () => {
            compareSelection = [];
            syncCompareCheckboxes();
            updateCompareBar();
        });
    }

    if (inspectorCompareSelect) {
        inspectorCompareSelect.addEventListener("change", () => {
            const val = inspectorCompareSelect.value;
            if (!val || currentInspectorMode !== "run" || !currentInspectorRunId) {
                return;
            }
            const sep = val.indexOf(":");
            if (sep <= 0) {
                return;
            }
            const candSource = val.slice(0, sep);
            const candId = val.slice(sep + 1);
            if (!candId) {
                return;
            }
            openComparison(
                currentInspectorRunId,
                currentInspectorSource,
                candId,
                candSource,
                inspectorCompareSelect,
                false,
            );
        });
    }

    if (guidedRunButton) {
        guidedRunButton.addEventListener("click", () => {
            document.getElementById("stream")?.scrollIntoView({ behavior: "smooth", block: "start" });
            startStream();
        });
    }

    if (toggleGuideButton) {
        toggleGuideButton.addEventListener("click", () => {
            const isHidden = onboardingPanel ? onboardingPanel.hidden : false;
            setGuideCollapsed(!isHidden, true);
        });
    }

    if (dismissOnboardingButton) {
        dismissOnboardingButton.addEventListener("click", () => {
            setGuideCollapsed(true, true);
        });
    }

    if (recheckButton) {
        recheckButton.addEventListener("click", () => {
            refreshStatus(true).catch((error) => {
                appendLog(`Provider re-check failed: ${error.message}`);
            });
        });
    }

    if (providers) {
        providers.querySelectorAll("select[data-provider-id]").forEach((sel) => {
            sel.dataset.prevValue = sel.value;
        });
        providers.addEventListener("change", (event) => {
            const target = event.target;
            if (target instanceof HTMLSelectElement && target.dataset.providerId) {
                selectModelOptimistically(target);
            }
        });
    }

    if (scenarioSelect) {
        if (persisted.scenario) {
            const hasOption = Array.from(scenarioSelect.options).some(
                (opt) => opt.value === persisted.scenario,
            );
            if (hasOption) {
                scenarioSelect.value = persisted.scenario;
            }
        }
        scenarioSelect.addEventListener("change", () => {
            updateScenarioSummary();
            syncControlLimits(false);
        });
        updateScenarioSummary();
    }

    if (caseCount && persisted.cases != null) {
        caseCount.value = String(clampInt(persisted.cases, 1, 12, 5));
    }
    if (failureCount && persisted.failures != null) {
        failureCount.value = String(clampInt(persisted.failures, 0, 12, 2));
    }
    syncControlLimits(false);

    [caseCount, failureCount].forEach((input) => {
        if (!input) {
            return;
        }
        input.addEventListener("blur", () => syncControlLimits(true));
        input.addEventListener("change", () => syncControlLimits(true));
        input.addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                startStream();
            }
        });
    });

    if (scenarioSelect) {
        scenarioSelect.addEventListener("keydown", (event) => {
            if (event.key === "Enter") {
                event.preventDefault();
                startStream();
            }
        });
    }

    streamViewButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            setStreamView(btn.dataset.streamView || "events", true);
        });
    });

    streamFilterButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            setStreamFilter(btn.dataset.streamFilter || "all");
        });
    });

    sourceFilterButtons.forEach((btn) => {
        btn.addEventListener("click", () => {
            setSourceFilter(btn.dataset.sourceFilter || "all", true, false);
        });
    });

    if (runsSearch) {
        runsSearch.addEventListener("input", () => {
            currentSearchQuery = runsSearch.value || "";
            renderRunsTable();
        });
    }

    if (runsTable) {
        runsTable.addEventListener("change", (event) => {
            const target = event.target;
            if (target instanceof HTMLInputElement && target.classList.contains("compare-check")) {
                toggleCompareSelection(
                    target.getAttribute("data-compare-id") || "",
                    target.getAttribute("data-compare-source") || "demo",
                    target.checked,
                );
            }
        });

        runsTable.addEventListener("click", (event) => {
            const target = event.target;
            if (!(target instanceof Element)) {
                return;
            }
            if (target.closest("a") || target.closest(".compare-check") || target.closest(".compare-cell")) {
                return;
            }
            const inspectBtn = target.closest("[data-inspect-run]");
            if (inspectBtn) {
                openInspector(
                    inspectBtn.getAttribute("data-inspect-run"),
                    inspectBtn.getAttribute("data-inspect-source") || "demo",
                    inspectBtn,
                    false,
                );
                return;
            }
            const row = target.closest("tr.run-row");
            if (row) {
                const rowInspectBtn = row.querySelector("[data-inspect-run]") || row;
                openInspector(
                    row.getAttribute("data-run-id"),
                    row.getAttribute("data-source") || "demo",
                    rowInspectBtn,
                    false,
                );
            }
        });
    }

    if (inspectorBackdrop) {
        inspectorBackdrop.addEventListener("click", () => closeInspector(false));
    }
    if (inspectorClose) {
        inspectorClose.addEventListener("click", () => closeInspector(false));
    }
    if (inspectorCopyId) {
        inspectorCopyId.addEventListener("click", () => {
            copyToClipboard(
                inspectorRunId ? inspectorRunId.textContent : "",
                inspectorCopyId,
                "Copy ID",
            );
        });
    }

    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
            if (isShortcutsOpen()) {
                event.preventDefault();
                closeShortcuts(true, true);
                return;
            }
            if (inspectorDrawer && !inspectorDrawer.hidden) {
                event.preventDefault();
                closeInspector(true);
                return;
            }
        }

        const drawerOpen = Boolean(inspectorDrawer && !inspectorDrawer.hidden);
        if (drawerOpen) {
            if (event.key === "Tab") {
                const focusables = getInspectorFocusables();
                if (!focusables.length) {
                    event.preventDefault();
                    return;
                }
                const first = focusables[0];
                const last = focusables[focusables.length - 1];
                if (event.shiftKey && document.activeElement === first) {
                    event.preventDefault();
                    last.focus();
                } else if (!event.shiftKey && document.activeElement === last) {
                    event.preventDefault();
                    first.focus();
                }
            }
            return;
        }

        if ((event.metaKey || event.ctrlKey) && event.key === "Enter") {
            if (!isStreaming) {
                event.preventDefault();
                startStream();
            }
            return;
        }

        if (event.metaKey || event.ctrlKey || event.altKey) {
            return;
        }
        const active = document.activeElement;
        const inEditable =
            active &&
            (active.tagName === "INPUT" ||
                active.tagName === "TEXTAREA" ||
                active.tagName === "SELECT" ||
                active.isContentEditable);
        if (inEditable) {
            return;
        }

        if (event.key === "?" && toggleShortcutsButton) {
            event.preventDefault();
            toggleShortcuts(true);
            return;
        }
        if (event.key === "/" && runsSearch) {
            event.preventDefault();
            runsSearch.focus();
            runsSearch.select();
            return;
        }
        if (event.key === "r" && recheckButton && !recheckButton.disabled) {
            event.preventDefault();
            refreshStatus(true).catch((error) => {
                appendLog(`Provider re-check failed: ${error.message}`);
            });
            return;
        }
        if (event.key === "w" && toggleWatchButton) {
            event.preventDefault();
            toggleWatch();
        }
    });

    document.addEventListener("visibilitychange", () => {
        if (document.hidden) {
            stopLocalWatch();
        } else if (watchEnabled && watchErrorCount <= 3) {
            startLocalWatch();
        }
    });

    window.addEventListener("beforeunload", () => {
        stopLocalWatch();
        if (activeEventSource) {
            activeEventSource.close();
            activeEventSource = null;
        }
    });

    /* Restore UI State & Initial Load */
    if (providersCheckedAt) {
        updateCheckedAtDisplay(providersCheckedAt.textContent);
    }
    setGuideCollapsed(Boolean(persisted.guideCollapsed), false);
    setStreamView(currentStreamView, false);
    setStreamFilter("all");
    setSourceFilter(currentSourceFilter, false, true);
    updateCliCommand();
    updateWatchToggleUI(watchEnabled ? "active" : "off");

    refreshStatus(false).catch((error) => {
        appendEventCard("Status unavailable", error.message, "finding");
        appendLog(`Status refresh failed: ${error.message}`);
    });
    refreshRuns(false)
        .catch((error) => {
            appendLog(`Runs refresh failed: ${error.message}`);
        })
        .finally(() => {
            if (watchEnabled) {
                startLocalWatch();
            }
        });
})();
