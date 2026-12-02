export function mountLogPanel(prefix, labels, downloadPrefix) {
  const $ = (id) => document.getElementById(prefix + id);
  const logWindow = $("logs");
  const logResize = $("log-resize");
  const logTabs = $("log-tabs");
  const panel = logWindow.closest(".task-logs");
  let current;
  let tabSignature;

  function showLog(text, ready = false) {
    if (logWindow.textContent !== text) logWindow.textContent = text;
    $("copy-log").disabled = !ready;
    $("download-log").disabled = !ready;
  }

  function render(view) {
    const changed = current !== view;
    current = view;
    panel.hidden = !view;
    if (changed) {
      tabSignature = undefined;
      logStatus("");
    }
    if (!view) {
      logWindow.textContent = "";
      logTabs.replaceChildren();
      return;
    }
    const stages = Object.entries(labels).filter(([stage]) => view.logs.text(stage) || view.logStage === stage);
    const entries = [["all", "全部"], ...stages].map(([stage, label]) => [stage, label, view.logStates?.[stage] === "failed"]);
    const signature = JSON.stringify(entries);
    if (tabSignature !== signature) {
      const focusedStage = logTabs.contains(document.activeElement) ? document.activeElement.dataset.logStage : undefined;
      const tabs = entries.map(([stage, label, failed]) => {
        const tab = document.createElement("button");
        tab.type = "button";
        tab.id = prefix + `log-stage-${stage}`;
        tab.className = "log-tab";
        tab.textContent = label;
        tab.dataset.logStage = stage;
        tab.setAttribute("role", "tab");
        tab.setAttribute("aria-controls", logWindow.id);
        if (failed) {
          tab.dataset.failed = "";
          tab.setAttribute("aria-label", `${label}（失败）`);
        }
        return tab;
      });
      logTabs.replaceChildren(...tabs);
      logTabs.hidden = tabs.length === 1;
      tabSignature = signature;
      if (focusedStage) tabs.find((tab) => tab.dataset.logStage === focusedStage)?.focus({ preventScroll: true });
    }
    for (const tab of logTabs.children) {
      const selected = tab.dataset.logStage === view.logStage;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    }
    if (logTabs.hidden) logWindow.removeAttribute("role");
    else logWindow.setAttribute("role", "tabpanel");
    logWindow.setAttribute("aria-labelledby", prefix + (logTabs.hidden ? "logs-title" : `log-stage-${view.logStage}`));
    const text = view.logs.text(view.logStage);
    showLog(text || (view.logFinished ? "暂无日志。" : "等待日志…"), view.logReady && Boolean(text));
    if (changed) {
      logTabs.scrollLeft = 0;
      logWindow.scrollTop = 0;
    }
  }

  logTabs.addEventListener("click", (event) => {
    const tab = event.target.closest("[data-log-stage]");
    if (!tab || !current || current.logStage === tab.dataset.logStage) return;
    current.logStage = tab.dataset.logStage;
    render(current);
    logWindow.scrollTop = 0;
    logStatus("");
  });

  logTabs.addEventListener("keydown", (event) => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    const tabs = [...logTabs.children];
    const current = tabs.indexOf(event.target);
    if (current < 0) return;
    const next = { ArrowLeft: (current - 1 + tabs.length) % tabs.length,
      ArrowRight: (current + 1) % tabs.length, Home: 0, End: tabs.length - 1 }[event.key];
    event.preventDefault();
    tabs[next].focus();
    tabs[next].click();
  });

  function logHeightRange() {
    const min = Math.ceil(parseFloat(getComputedStyle(logWindow).minHeight));
    return { min, max: Math.max(min, window.innerHeight) };
  }

  function resizeLog(height) {
    const { min, max } = logHeightRange();
    logWindow.style.setProperty("--log-height", `${Math.max(min, Math.min(max, Math.round(height)))}px`);
  }

  let logDrag;
  logResize.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0) return;
    logDrag = { y: event.clientY, height: logWindow.offsetHeight };
    logResize.setPointerCapture(event.pointerId);
  });
  logResize.addEventListener("pointermove", (event) => {
    if (logDrag && logResize.hasPointerCapture(event.pointerId)) {
      resizeLog(logDrag.height + event.clientY - logDrag.y);
    }
  });
  logResize.addEventListener("lostpointercapture", () => { logDrag = undefined; });
  logResize.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
    event.preventDefault();
    resizeLog(logWindow.offsetHeight + (event.key === "ArrowDown" ? 24 : -24));
  });

  new ResizeObserver(() => {
    if (!logWindow.offsetHeight) return;
    const { min, max } = logHeightRange();
    logResize.setAttribute("aria-valuemin", String(min));
    logResize.setAttribute("aria-valuemax", String(max));
    logResize.setAttribute("aria-valuenow", String(logWindow.offsetHeight));
  }).observe(logWindow);

  function logStatus(text) {
    $("log-status").textContent = text;
    $("log-status").hidden = !text;
  }

  async function copyText(text) {
    if (navigator.clipboard?.writeText) {
      try {
        await navigator.clipboard.writeText(text);
        return;
      } catch {
        // Fall back to selection when clipboard permission is unavailable.
      }
    }
    const focused = document.activeElement;
    const buffer = document.createElement("textarea");
    buffer.className = "clipboard-buffer";
    buffer.tabIndex = -1;
    buffer.readOnly = true;
    buffer.value = text;
    document.body.append(buffer);
    try {
      buffer.select();
      if (!document.execCommand("copy")) throw new Error("Clipboard unavailable");
    } finally {
      buffer.remove();
      focused?.focus({ preventScroll: true });
    }
  }

  $("copy-log").addEventListener("click", async () => {
    const view = current;
    const stage = view?.logStage;
    const text = view?.logs.text(stage);
    if (!text) return;
    let result = "日志已复制。";
    try {
      await copyText(text);
    } catch {
      result = "浏览器未允许复制。可下载日志或手动选中复制。";
    }
    if (view === current && stage === view.logStage) logStatus(result);
  });

  $("download-log").addEventListener("click", () => {
    const view = current;
    const text = view?.logs.text(view.logStage);
    if (!text) return;
    const url = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    const suffix = view.logStage === "all" ? "" : `-${view.logStage}`;
    link.download = `${downloadPrefix}-${view.id}${suffix}.log`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  return { render, status: logStatus };
}
