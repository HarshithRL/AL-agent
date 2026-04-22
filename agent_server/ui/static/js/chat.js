(function () {
  "use strict";

  const STREAM_URL = "/invocations";

  const messages = [];
  let pending = false;

  const els = {
    chat: document.getElementById("chat"),
    messages: document.getElementById("messages"),
    emptyState: document.getElementById("emptyState"),
    form: document.getElementById("composerForm"),
    input: document.getElementById("composerInput"),
    sendBtn: document.getElementById("sendBtn"),
  };

  function configureMarked() {
    if (window.marked && typeof window.marked.setOptions === "function") {
      window.marked.setOptions({
        gfm: true,
        breaks: true,
        headerIds: false,
        mangle: false,
      });
    }
  }

  function renderMarkdown(text) {
    const raw = window.marked ? window.marked.parse(text || "") : escapeHtml(text || "");
    return window.DOMPurify ? window.DOMPurify.sanitize(raw) : raw;
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#39;",
    })[c]);
  }

  function hideEmptyState() {
    if (els.emptyState && !els.emptyState.classList.contains("hidden")) {
      els.emptyState.style.display = "none";
      els.emptyState.classList.add("hidden");
    }
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      els.chat.scrollTop = els.chat.scrollHeight;
    });
  }

  function formatCell(v) {
    if (v === null || v === undefined) return "—";
    if (typeof v === "number") {
      if (Number.isInteger(v)) return v.toLocaleString();
      return Number(v.toFixed(4)).toLocaleString();
    }
    return String(v);
  }

  function renderTable(wrap, content) {
    const figure = document.createElement("figure");
    figure.className = "data-table";

    if (content.query) {
      const cap = document.createElement("figcaption");
      cap.className = "data-table-caption";
      cap.textContent = content.query;
      figure.appendChild(cap);
    }

    const scroller = document.createElement("div");
    scroller.className = "data-table-scroll";

    const table = document.createElement("table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    (content.columns || []).forEach((col) => {
      const th = document.createElement("th");
      th.textContent = col.name || "";
      if (col.type) th.title = String(col.type);
      headRow.appendChild(th);
    });
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    const rows = content.rows || [];
    const MAX_ROWS = 200;
    rows.slice(0, MAX_ROWS).forEach((row) => {
      const tr = document.createElement("tr");
      row.forEach((cell) => {
        const td = document.createElement("td");
        const v = formatCell(cell);
        td.textContent = v;
        if (typeof cell === "number") td.classList.add("num");
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    scroller.appendChild(table);
    figure.appendChild(scroller);

    if (rows.length > MAX_ROWS) {
      const more = document.createElement("div");
      more.className = "data-table-more";
      more.textContent = `Showing first ${MAX_ROWS.toLocaleString()} of ${rows.length.toLocaleString()} rows`;
      figure.appendChild(more);
    }

    wrap.appendChild(figure);
  }

  function renderVisualization(wrap, chartConfig) {
    const container = document.createElement("div");
    container.className = "viz";
    wrap.appendChild(container);

    const draw = () => {
      if (!window.Highcharts) {
        // Highcharts loads async with `defer` — retry shortly.
        setTimeout(draw, 60);
        return;
      }
      try {
        const cfg = Object.assign({}, chartConfig);
        cfg.credits = Object.assign({ enabled: false }, cfg.credits || {});
        cfg.chart = Object.assign({}, cfg.chart || {}, {
          backgroundColor: "transparent",
          style: { fontFamily: "inherit" },
        });
        cfg.accessibility = Object.assign({ enabled: true }, cfg.accessibility || {});
        window.Highcharts.chart(container, cfg);
      } catch (err) {
        container.className = "viz viz-error";
        container.textContent = "Could not render chart.";
        console.error("Highcharts render failed", err, chartConfig);
      }
    };
    draw();
  }

  function appendUserMessage(text) {
    const wrap = document.createElement("div");
    wrap.className = "msg user";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    els.messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function createAssistantWrap() {
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    els.messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function appendItemToWrap(wrap, item) {
    if (!item || !item.type) return;
    if (item.type === "text") {
      const content = typeof item.content === "string" ? item.content : "";
      if (!content) return;
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.innerHTML = renderMarkdown(content);
      wrap.appendChild(bubble);
    } else if (item.type === "table" && item.content) {
      renderTable(wrap, item.content);
    } else if (item.type === "visualization" && item.content) {
      renderVisualization(wrap, item.content);
    }
    scrollToBottom();
  }

  function finalizeAssistantWrap(wrap, opts) {
    opts = opts || {};
    if (!wrap.children.length) {
      const bubble = document.createElement("div");
      bubble.className = "bubble";
      bubble.innerHTML = renderMarkdown("(empty response)");
      wrap.appendChild(bubble);
    }
    if (opts.meta) {
      const meta = document.createElement("div");
      meta.className = "msg-meta";
      meta.textContent = opts.meta;
      wrap.appendChild(meta);
    }
    if (opts.traceId) {
      wrap.appendChild(buildFeedbackBar(opts.traceId));
    }
    scrollToBottom();
  }

  function appendSystemMessage(text) {
    const wrap = document.createElement("div");
    wrap.className = "msg system";
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrap.appendChild(bubble);
    els.messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function buildFeedbackBar(traceId) {
    const bar = document.createElement("div");
    bar.className = "feedback-bar";
    bar.dataset.traceId = traceId;
    bar.innerHTML = `
      <button type="button" class="fb-btn fb-up" aria-label="Helpful">👍</button>
      <button type="button" class="fb-btn fb-down" aria-label="Not helpful">👎</button>
      <div class="fb-comment hidden">
        <textarea class="fb-textarea" maxlength="500"
          placeholder="What was wrong? (optional)"></textarea>
        <button type="button" class="fb-submit">Submit feedback</button>
      </div>
      <span class="fb-status" aria-live="polite"></span>
    `;

    const up = bar.querySelector(".fb-up");
    const down = bar.querySelector(".fb-down");
    const commentBox = bar.querySelector(".fb-comment");
    const textarea = bar.querySelector(".fb-textarea");
    const submit = bar.querySelector(".fb-submit");
    const status = bar.querySelector(".fb-status");

    up.addEventListener("click", () => {
      submitFeedback(bar, traceId, true, null, status, { up, down, commentBox });
    });
    down.addEventListener("click", () => {
      commentBox.classList.remove("hidden");
      textarea.focus();
    });
    submit.addEventListener("click", () => {
      const comment = textarea.value.trim() || null;
      submitFeedback(bar, traceId, false, comment, status, { up, down, commentBox });
    });

    return bar;
  }

  async function submitFeedback(bar, traceId, isHelpful, comment, statusEl, controls) {
    if (bar.dataset.submitted === "1") return;
    bar.dataset.submitted = "1";
    controls.up.disabled = true;
    controls.down.disabled = true;
    statusEl.textContent = "Sending…";

    try {
      const resp = await fetch("/ui/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        credentials: "same-origin",
        body: JSON.stringify({
          trace_id: traceId,
          is_helpful: isHelpful,
          comment: comment,
          user_id: "ui-user",
        }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      statusEl.textContent = "Thanks — recorded.";
      controls.commentBox.classList.add("hidden");
    } catch (err) {
      bar.dataset.submitted = "";
      controls.up.disabled = false;
      controls.down.disabled = false;
      statusEl.textContent = "Couldn't send feedback.";
      console.error(err);
    }
  }

  function appendTypingIndicator() {
    const wrap = document.createElement("div");
    wrap.className = "msg assistant";
    wrap.dataset.role = "typing";
    const bubble = document.createElement("div");
    bubble.className = "bubble typing";
    bubble.innerHTML = "<span></span><span></span><span></span>";
    wrap.appendChild(bubble);
    els.messages.appendChild(wrap);
    scrollToBottom();
    return wrap;
  }

  function assistantTextFromOutput(output) {
    if (!Array.isArray(output)) return "";
    const parts = [];
    for (const item of output) {
      if (item && item.type === "text" && typeof item.content === "string") {
        parts.push(item.content);
      }
    }
    return parts.join("\n\n");
  }

  // Parse a chunk of SSE text. Returns {events, remainder} where events is an
  // array of decoded JSON payloads from `data:` lines (with `[DONE]` filtered),
  // and remainder is leftover text waiting for more bytes.
  function parseSseChunk(buffer) {
    const events = [];
    const parts = buffer.split(/\n\n/);
    const remainder = parts.pop();
    for (const block of parts) {
      if (!block.trim()) continue;
      for (const line of block.split(/\n/)) {
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (!payload || payload === "[DONE]") continue;
        try {
          events.push(JSON.parse(payload));
        } catch (err) {
          console.warn("Skipping unparseable SSE event", err, payload.slice(0, 200));
        }
      }
    }
    return { events, remainder };
  }

  async function sendMessage(text) {
    if (pending || !text.trim()) return;
    pending = true;
    setSendDisabled(true);
    hideEmptyState();

    const userMsg = { role: "user", content: text };
    messages.push(userMsg);
    appendUserMessage(text);

    const typingEl = appendTypingIndicator();

    let wrap = null;
    let firstEventSeen = false;
    let requestId = null;
    let traceId = null;
    const collectedItems = [];

    function ensureWrap() {
      if (firstEventSeen) return;
      firstEventSeen = true;
      typingEl.remove();
      wrap = createAssistantWrap();
    }

    try {
      const resp = await fetch(STREAM_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Accept": "text/event-stream",
        },
        body: JSON.stringify({ input: messages, stream: true }),
        credentials: "same-origin",
      });

      if (!resp.ok || !resp.body) {
        typingEl.remove();
        const body = await resp.text().catch(() => "");
        appendSystemMessage(
          `Request failed (${resp.status}). ${body.slice(0, 240)}`
        );
        messages.pop();
        return;
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const { events, remainder } = parseSseChunk(buffer);
        buffer = remainder;
        for (const evt of events) {
          const co = (evt && evt.custom_outputs) || {};
          if (co.request_id && !requestId) requestId = co.request_id;
          if (co.mlflow_trace_id && !traceId) traceId = co.mlflow_trace_id;
          const item = co.item;
          if (item && item.type) {
            ensureWrap();
            appendItemToWrap(wrap, item);
            collectedItems.push(item);
          }
        }
      }

      // Drain any trailing event in the buffer that didn't end with \n\n.
      if (buffer.trim()) {
        const { events } = parseSseChunk(buffer + "\n\n");
        for (const evt of events) {
          const co = (evt && evt.custom_outputs) || {};
          if (co.request_id && !requestId) requestId = co.request_id;
          if (co.mlflow_trace_id && !traceId) traceId = co.mlflow_trace_id;
          const item = co.item;
          if (item && item.type) {
            ensureWrap();
            appendItemToWrap(wrap, item);
            collectedItems.push(item);
          }
        }
      }

      if (!firstEventSeen) {
        typingEl.remove();
        wrap = createAssistantWrap();
      }

      const opts = {};
      if (requestId) opts.meta = `request_id: ${String(requestId).slice(0, 8)}`;
      if (traceId) opts.traceId = traceId;
      finalizeAssistantWrap(wrap, opts);

      const echoed = assistantTextFromOutput(collectedItems) || "(empty response)";
      messages.push({ role: "assistant", content: echoed });
    } catch (err) {
      typingEl.remove();
      appendSystemMessage(
        "Couldn't reach the agent. Check your connection and try again."
      );
      messages.pop();
      console.error(err);
    } finally {
      pending = false;
      setSendDisabled(false);
      els.input.focus();
    }
  }

  function setSendDisabled(disabled) {
    els.sendBtn.disabled = disabled;
  }

  function autoResize() {
    els.input.style.height = "auto";
    const next = Math.min(els.input.scrollHeight, 180);
    els.input.style.height = next + "px";
  }

  function clearConversation() {
    messages.length = 0;
    els.messages.innerHTML = "";
    if (els.emptyState) {
      els.emptyState.style.display = "";
      els.emptyState.classList.remove("hidden");
    }
    els.input.value = "";
    autoResize();
    els.input.focus();
  }

  function bind() {
    els.form.addEventListener("submit", (e) => {
      e.preventDefault();
      const text = els.input.value;
      if (!text.trim()) return;
      els.input.value = "";
      autoResize();
      sendMessage(text);
    });

    els.input.addEventListener("input", autoResize);

    els.input.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        els.form.requestSubmit();
      }
    });

    document.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        clearConversation();
      }
    });

    document.querySelectorAll(".suggestion").forEach((btn) => {
      btn.addEventListener("click", () => {
        const prompt = btn.dataset.prompt || btn.textContent.trim();
        els.input.value = prompt;
        autoResize();
        els.form.requestSubmit();
      });
    });
  }

  function init() {
    configureMarked();
    bind();
    autoResize();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
