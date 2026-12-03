import { drawTimeline, elapsedTime } from "./components.jsx";
import { matchesDeclaredShape } from "./datasets.js";
import { mountLogPanel } from "./log-panel.js";
import { createStageLog } from "./stage-logs.js";
import { focusPicker, matchesFileExtension } from "./uploads.js";

const byId = (id) => document.getElementById(id);
const labels = {
  intake: "上传与输入校验", onnx: "执行 ONNX", fp16_compile: "编译 FP16 OM",
  fp16_run: "执行 910B2 FP16 OM", quantize: "AMCT INT8 量化", int8_compile: "编译 INT8 OM",
  int8_run: "执行 910B2 INT8 OM", compare: "Golden 对比", profile: "910B2 性能采集", archive: "归档",
};
const states = {
  pending: "未开始", queued: "排队中", running: "进行中", succeeded: "已完成",
  failed: "失败", rejected: "FP16 未通过", verified: "模拟验收通过", archived: "已归档",
  skipped: "已跳过",
};
const activeStates = new Set(["queued", "running"]);
const submissionLogs = () => createStageLog(Object.keys(labels), "Submission stage");

function revisionCaption(row) {
  const version = row.algorithm_version ? `版本 ${row.algorithm_version} · ` : "";
  return `${version}修订 ${row.revision}`;
}

function concreteShape(value, declared) {
  const dimensions = value.trim().split(/\s*,\s*/);
  if (!dimensions.every((dim) => /^[1-9]\d*$/.test(dim) && Number.isSafeInteger(Number(dim)))) return;
  const shape = dimensions.map(Number);
  if (matchesDeclaredShape(shape, declared)) return shape;
}

export function mountSubmissions(api) {
  const form = byId("submission-form");
  const history = byId("submission-history");
  const refreshButton = byId("submission-refresh");
  const newButton = byId("new-submission");
  const retryButton = byId("submission-retry");
  const submit = form.querySelector("[type=submit]");
  const fieldset = byId("submission-fields");
  const uploads = [...form.querySelectorAll("[data-submission-file]")];
  const fileFields = new Set(uploads.map((zone) => zone.dataset.submissionFile));
  const logPanel = mountLogPanel("submission-", labels, "submission");
  let session;
  let generation = 0;
  let current;
  let logView;
  let revision;
  let timer;
  let attempt;
  let visible = false;
  let refreshRequest = 0;

  function announce(message = "", progress = "") {
    const status = byId("submission-status");
    status.textContent = message;
    status.hidden = !message;
    const hint = byId("submission-progress");
    hint.textContent = progress;
    hint.hidden = !progress;
  }

  function renderHistory(records, selected) {
    const focusedId = history.contains(document.activeElement) ? document.activeElement.dataset.submissionId : undefined;
    byId("submission-empty-history").hidden = records.length > 0;
    history.replaceChildren(...records.map((record) => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      const info = document.createElement("span");
      const name = document.createElement("span");
      const summary = document.createElement("span");
      const status = document.createElement("span");
      button.type = "button";
      button.dataset.submissionId = record.id;
      button.setAttribute("aria-current", String(record.id === selected?.id));
      name.className = "history-name";
      name.textContent = record.algorithm_name;
      name.title = record.algorithm_name;
      summary.className = "help history-caption";
      summary.textContent = revisionCaption(record);
      summary.title = summary.textContent;
      status.className = "status-pill";
      status.dataset.state = record.state;
      status.textContent = states[record.state];
      info.append(name, summary);
      button.append(info, status);
      item.append(button);
      return item;
    }));
    if (focusedId) {
      const focused = [...history.querySelectorAll("button")].find((button) => button.dataset.submissionId === focusedId);
      focused?.focus({ preventScroll: true });
    }
  }

  function render(row) {
    current = row;
    const stages = row?.stages || Object.keys(labels).map((name) => ({ name, state: "pending" }));
    drawTimeline("submission-stages", stages.map((stage) => ({
      key: stage.name,
      title: labels[stage.name],
      state: stage.state,
      label: states[stage.state],
      duration: elapsedTime(stage),
    })));
    byId("submission-detail").hidden = !row;
    const result = byId("submission-result");
    const caption = states[row?.state] || "";
    if (result.textContent !== caption) result.textContent = caption;
    result.dataset.state = row?.state || "";
    const error = byId("submission-error");
    error.textContent = row?.error || "";
    error.hidden = !row?.error;
    const agreement = byId("submission-agreement");
    agreement.hidden = !row?.agreement;
    agreement.replaceChildren();
    if (row?.agreement) {
      const details = document.createElement("dl");
      const scores = { onnx: "ONNX", fp16_run: "FP16", int8_run: "INT8（仅记录）" };
      for (const [key, label] of Object.entries(scores)) {
        const metric = document.createElement("div");
        const title = document.createElement("dt"), score = document.createElement("dd");
        title.textContent = label;
        score.textContent = (row.agreement.means[key] * 100).toFixed(1) + "%";
        metric.append(title, score);
        details.append(metric);
      }
      const threshold = document.createElement("strong");
      threshold.textContent = `FP16 门槛 ${(row.agreement.policy.threshold * 100).toFixed(1)}%`;
      agreement.append(threshold, details);
    }
    retryButton.hidden = row?.state !== "failed";
    byId("submission-revise").hidden = !row?.editable || activeStates.has(row.state);
    const archive = byId("submission-archive");
    archive.parentElement.hidden = !row?.archive;
    if (row?.archive) archive.href = row.archive;
    if (logView?.id !== row?.id || (row?.state === "queued" && logView?.logReady)) {
      logView = row ? { id: row.id, logStage: "all", logs: submissionLogs() } : undefined;
    }
    if (logView) {
      logView.logStates = Object.fromEntries(stages.map(({ name, state }) => [name, state]));
      logView.logFinished = !activeStates.has(row.state);
    }
    logPanel.render(logView);
  }

  async function refreshLog(view, isCurrent) {
    let text = "";
    let errorMessage = "";
    try {
      text = await api(`/submissions/${view.id}/log`, { readText: true });
    } catch (error) {
      if (error.status !== 404) errorMessage = error.message;
    }
    if (!isCurrent()) return;
    if (view.logError !== errorMessage) logPanel.status(errorMessage);
    view.logError = errorMessage;
    if (errorMessage) return;

    const previous = view.logs.text("all");
    if (!text.startsWith(previous)) view.logs = submissionLogs();
    const added = text.slice(view.logs.text("all").length);
    if (added) view.logs.append(added);
    view.logReady = true;
    logPanel.render(view);
  }

  async function refresh(id = current?.id) {
    clearTimeout(timer);
    const active = generation;
    const request = ++refreshRequest;
    const isCurrent = () => active === generation && request === refreshRequest;
    const loading = byId("submission-history-loading");
    refreshButton.disabled = true;
    if (!history.children.length) {
      byId("submission-empty-history").hidden = true;
      loading.hidden = false;
    }
    try {
      const records = await api("/submissions");
      if (!isCurrent()) return;
      const selected = records.find((row) => row.id === id);
      const row = selected || (id ? await api(`/submissions/${id}`) : undefined);
      if (!isCurrent()) return;
      render(row);
      renderHistory(row && !selected ? [...records, row] : records, row);
      if (visible && row && row.state !== "queued") {
        await refreshLog(logView, () => visible && isCurrent());
      }
      if (visible && isCurrent() && activeStates.has(row?.state)) {
        timer = setTimeout(() => refresh(row.id), 1600);
      }
    } catch (error) {
      if (active === generation && request === refreshRequest) announce(error.message);
    } finally {
      if (active === generation && request === refreshRequest) {
        loading.hidden = true;
        refreshButton.disabled = false;
      }
    }
  }

  const post = (path, body) => api(path, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const upload = (path, file) => api(`${path}?${new URLSearchParams({ filename: file.name })}`, {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
  });
  const nextId = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (byte) => byte.toString(16).padStart(2, "0")).join("");

  function showFile(input) {
    const name = byId(`submission-${input.name}-name`);
    name.textContent = input.files[0]?.name || "";
    name.hidden = !name.textContent;
  }

  function validFile(input, file) {
    return file?.size > 0 && file.size <= session?.max_upload_bytes && matchesFileExtension(file.name, input.accept);
  }

  function fileError(zone, input) {
    const title = zone.querySelector(".upload-title").textContent;
    const extensions = input.accept.split(",").join(" 或 ");
    announce(`请为${title}选择一个大小在限制内的非空 ${extensions} 文件。`);
    focusPicker(zone);
  }

  for (const zone of uploads) {
    const input = form.elements[zone.dataset.submissionFile];
    zone.addEventListener("atc-files", ({ detail: files }) => {
      if (files.length !== 1 || !validFile(input, files[0])) {
        fileError(zone, input);
        return;
      }
      const transfer = new DataTransfer();
      transfer.items.add(files[0]);
      input.files = transfer.files;
      input.dispatchEvent(new Event("input", { bubbles: true }));
    });
    input.addEventListener("input", () => {
      if (input.files.length && !validFile(input, input.files[0])) {
        input.value = "";
        fileError(zone, input);
      } else {
        announce();
      }
      showFile(input);
    });
  }

  function showInputs(inputs = [], previousShapes) {
    const list = byId("submission-model-inputs");
    const shapes = byId("submission-shapes");
    list.replaceChildren();
    shapes.replaceChildren();
    list.hidden = !inputs.length;
    inputs.forEach(({ name, shape, type }, index) => {
      const item = document.createElement("li");
      item.textContent = `${name} · ${type} · [${shape?.map((dim) => dim ?? "?").join(", ") ?? "?"}]`;
      list.append(item);
      if (!Array.isArray(shape) || shape.some((dim) => !Number.isInteger(dim) || dim < 1)) {
        const label = document.createElement("label");
        const field = document.createElement("input");
        label.textContent = `${name} 的具体形状`;
        field.placeholder = shape?.map((dim) => Number.isInteger(dim) && dim > 0 ? dim : "?").join(", ") || "1, 3, 640, 640";
        field.dataset.inputIndex = String(index);
        const value = previousShapes?.get(name);
        if (value && concreteShape(value, shape)) field.value = value;
        label.append(field);
        shapes.append(label);
      }
    });
    byId("submission-shape-options").hidden = !shapes.children.length;
  }

  form.addEventListener("input", (event) => {
    if (attempt) {
      attempt.id = undefined;
      if (fileFields.has(event.target.name)) {
        delete attempt[event.target.name];
      }
      if (event.target.name === "model") {
        if (attempt.modelInputs) {
          attempt.inputDraft = new Map([...byId("submission-shapes").querySelectorAll("input")].map((field) =>
            [attempt.modelInputs[field.dataset.inputIndex].name, field.value]));
        }
        delete attempt.modelInputs;
        showInputs();
      }
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (submit.disabled) return;
    for (const zone of uploads) {
      const input = form.elements[zone.dataset.submissionFile];
      if (!validFile(input, input.files[0])) {
        fileError(zone, input);
        return;
      }
    }
    const active = generation;
    const fields = new FormData(form);
    setBusy(true);
    const files = attempt ??= {};
    const id = files.id ??= nextId();
    try {
      if (!files.modelInputs) {
        announce("", "正在上传并检查模型…");
        files.model ||= await upload("/models", fields.get("model"));
        if (active !== generation) return;
        let inspection = await api(`/tasks/${files.model.id}`);
        while (["queued", "running"].includes(inspection.state)) {
          await new Promise((resolve) => setTimeout(resolve, 700));
          if (active !== generation) return;
          inspection = await api(`/tasks/${files.model.id}`);
        }
        if (active !== generation) return;
        if (inspection.state !== "succeeded") {
          delete files.model;
          throw new Error(inspection.error || "模型检查失败。");
        }
        const report = inspection.outputs.find((output) => output.kind === "inspection");
        if (!report) throw new Error("模型检查报告不可用。");
        files.modelInputs = (await api(`/files/${report.id}`)).inputs;
        if (active !== generation) return;
        showInputs(files.modelInputs, files.inputDraft);
        delete files.inputDraft;
      }
      const shapes = {};
      for (const field of byId("submission-shapes").querySelectorAll("input")) {
        const { name, shape: declared } = files.modelInputs[field.dataset.inputIndex];
        const shape = concreteShape(field.value, declared);
        if (!shape) {
          announce(`请为 ${name} 填写逗号分隔的具体尺寸，并保留 ONNX 的固定维度。`);
          fieldset.disabled = false;
          field.focus();
          return;
        }
        shapes[field.dataset.inputIndex] = shape;
      }
      const attachments = { source: "C++ 源文件", calibration: "校准集", validation: "验证集" };
      for (const [name, title] of Object.entries(attachments)) {
        if (files[name]) continue;
        announce("", `正在上传${title}…`);
        files[name] = await upload(`/submission-files/${name}`, fields.get(name));
        if (active !== generation) return;
      }
      announce("", "正在提交验收…");
      const result = await post("/submissions", {
        submission_id: id, revision_of: revision || null, model: files.model.input_id,
        source: files.source.id, calibration: files.calibration.id, validation: files.validation.id, shapes,
        ...Object.fromEntries(["algorithm_name", "algorithm_version", "group", "contact_name", "contact_details"]
          .map((name) => [name, fields.get(name)])),
      });
      if (active !== generation) return;
      files.id = undefined;
      announce();
      void refresh(result.id);
    } catch (error) {
      if (active === generation) announce(error.message);
    } finally {
      if (active === generation) {
        setBusy(false);
      }
    }
  });

  function clearRevision() {
    revision = undefined;
    if (attempt) attempt.id = undefined;
    byId("submission-revision-label").hidden = true;
    byId("submission-clear-revision").hidden = true;
  }

  function setBusy(busy) {
    fieldset.disabled = busy;
    submit.disabled = newButton.disabled = busy || !session?.submission_enabled;
    byId("submission-clear-revision").disabled = busy;
    byId("submission-revise").disabled = busy;
    submit.setAttribute("aria-busy", String(busy));
  }

  function resetDraft() {
    form.reset();
    attempt = undefined;
    uploads.forEach((zone) => showFile(form.elements[zone.dataset.submissionFile]));
    showInputs();
    clearRevision();
  }

  newButton.addEventListener("click", () => {
    resetDraft();
    render();
    announce();
    form.elements.algorithm_name.focus();
    void refresh();
  });

  retryButton.addEventListener("click", async () => {
    if (retryButton.disabled || current?.state !== "failed") return;
    const active = generation;
    const id = current.id;
    retryButton.disabled = true;
    try {
      const row = await post(`/submissions/${id}/retry`, {});
      if (active === generation) await refresh(row.id);
    } catch (error) {
      if (active !== generation) return;
      await refresh(id);
      if (active === generation && current?.id === id && current.state === "failed") announce(error.message);
    } finally {
      if (active === generation) retryButton.disabled = false;
    }
  });
  byId("submission-revise").addEventListener("click", () => {
    revision = current.id;
    if (attempt) attempt.id = undefined;
    form.elements.revision_label.value = `${current.algorithm_name} · ${revisionCaption(current)}`;
    form.elements.algorithm_name.value = current.algorithm_name;
    form.elements.algorithm_version.value = "";
    byId("submission-revision-label").hidden = false;
    byId("submission-clear-revision").hidden = false;
    form.elements.algorithm_version.focus();
  });
  byId("submission-clear-revision").addEventListener("click", clearRevision);
  refreshButton.addEventListener("click", () => refresh());
  history.addEventListener("click", (event) => {
    const item = event.target.closest("[data-submission-id]");
    if (item) void refresh(item.dataset.submissionId);
  });

  return {
    open(info) {
      visible = true;
      session = info;
      setBusy(fieldset.disabled);
      byId("submission-mode-note").hidden = !info.submission_simulated;
      if (!info.submission_enabled) announce("此部署尚未启用提交验收。");
      render(current);
      void refresh();
    },
    close() {
      visible = false;
      clearTimeout(timer);
    },
    reset() {
      visible = false;
      ++generation;
      clearTimeout(timer);
      session = undefined;
      retryButton.disabled = false;
      setBusy(false);
      resetDraft();
      history.replaceChildren();
      render();
      announce();
    },
  };
}
