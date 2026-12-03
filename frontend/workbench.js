import { drawTimeline, elapsedTime } from "./components.jsx";
import { captureInputSettings, inputSettings, mountDataset, renderInputSettings } from "./datasets.js";
import { mountLogPanel } from "./log-panel.js";
import { createStageLog } from "./stage-logs.js";
import { mountSubmissions } from "./submissions.js";
import { bindDrop, focusPicker, matchesFileExtension, pickedFiles, preventFileNavigation } from "./uploads.js";

const $ = (id) => document.getElementById(id);
const apiRoot = "/web/api";
const connectionError = "无法连接服务，请检查网络后重试。";
const modelUpload = $("model-upload");
const modelPicker = $("model");
const cppPicker = $("cpp-picker");
const pickCpp = $("pick-cpp");
const replaceCpp = $("replace-cpp");
const stateText = {
  idle: "未开始", uploading: "上传中", queued: "排队中", running: "进行中",
  succeeded: "已完成", failed: "失败", cancelled: "已取消", pending: "未开始", skipped: "已跳过",
};
const operationText = { inspect_onnx: "模型检查", compile_om: "编译", retry_step: "验证重试" };
const presetText = { "310b4-simulation": "310B4 · 模拟转换", "310b4-float": "310B4 · 浮点编译" };
const precisionText = { origin: "原始类型", mixed_float16: "Float16 · 自动混合", fp16: "Float16 · 优先 FP16", int8: "INT8 · 默认量化" };
const stageText = { prepare_calibration: "准备校准数据", quantize: "AMCT INT8 量化", compile: "编译模型", compile_baseline: "编译浮点基线",
  prepare_validation: "准备验证数据", compare: "精度对比", profile: "msprof 性能采集" };
const outputLabels = {
  om: "OM 模型", simulated_om: "模拟模型", inspection: "模型检查报告", build_info: "构建信息",
  accuracy: "精度报告", profiling: "性能采集", quantized_onnx: "量化 ONNX", tensors: "张量输出", baseline_om: "浮点基线模型",
};
const terminal = new Set(["succeeded", "failed", "cancelled"]);
let session;
let model;
let cppSource;
let busy = false;
let attemptKey;
let preferredPrecision;
let viewing;
let timer;
let inspectionStage = { key: "inspect", title: "上传并检查 ONNX", state: "idle", label: stateText.idle };
let executionStages = [];
const dataset = {
  calibration: mountDataset($("calibration-set"), "校准集", changed),
  validation: mountDataset($("validation-set"), "验证集", changed),
};
const retryDataset = mountDataset($("retry-dataset"), "验证集", () => { if (viewing) viewing.retryKey = undefined; });
const logPanel = mountLogPanel("", stageText, "atc-task");
const submissions = mountSubmissions(api);

function submissionKey() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)), (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function message(value) {
  $("notice").textContent = value;
  $("notice").hidden = !value;
}

async function api(path, { readText = false, ...options } = {}) {
  const activeSession = session;
  const headers = new Headers(options.headers);
  if (activeSession && options.method === "POST") headers.set("X-ATC-CSRF", activeSession.csrf);
  let response;
  try {
    response = await fetch(apiRoot + path, { ...options, headers, cache: "no-store" });
  } catch (error) {
    if (error instanceof TypeError) throw new Error(connectionError, { cause: error });
    throw error;
  }
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    if (response.status === 401 && path !== "/login" && activeSession && session === activeSession) {
      signInView("会话已结束，请重新登录。");
    }
    const error = new Error(typeof body.detail === "string" ? body.detail : `请求失败 (${response.status})`);
    error.status = response.status;
    throw error;
  }
  if (response.status === 204) return undefined;
  return readText ? response.text() : response.json();
}

function showStage(stage, state, timing) {
  const update = { state, label: stateText[state], duration: state === "succeeded" ? elapsedTime(timing) : "" };
  if (stage === "inspect") inspectionStage = { ...inspectionStage, ...update };
  else executionStages = executionStages.map((item) => item.key === stage ? { ...item, ...update } : item);
  drawTimeline("stages", [inspectionStage, ...executionStages]);
}

function selectedPreset() {
  return session?.workflow_presets?.find((preset) => preset.id === $("preset").value);
}

function choices() {
  const preset = selectedPreset();
  const compare = Boolean(preset?.checks && $("compare").checked);
  const profile = Boolean(preset?.checks && $("profile").checked);
  const calibration = preset?.precision === "int8";
  const validation = compare || profile;
  const cppEnabled = Boolean(session?.cpp_processing_enabled && (calibration || validation));
  return { preset, calibration, validation, compare, profile, cppEnabled, cpp: cppEnabled && Boolean(cppSource) };
}

function currentPlan(options) {
  const ordered = options.calibration ? ["prepare_calibration", "quantize", "compile"] : ["compile"];
  if (options.calibration && options.compare) ordered.push("compile_baseline");
  if (options.validation) ordered.push("prepare_validation");
  if (options.compare) ordered.push("compare");
  if (options.profile) ordered.push("profile");
  return Object.fromEntries(ordered.map((stage) => [stage, "pending"]));
}

function renderStages(stages, times = {}) {
  executionStages = Object.keys(stageText).filter((key) => key in stages).map((key) => ({
    key, title: stageText[key], state: stages[key], label: stateText[stages[key]],
    duration: stages[key] === "succeeded" ? elapsedTime(times[key]) : "",
  }));
  drawTimeline("stages", [inspectionStage, ...executionStages]);
}

function configuration() {
  const options = choices();
  const inputs = model.inputs;
  const limit = session.max_upload_bytes;
  const calibration = options.calibration ? dataset.calibration.samples(inputs.length, limit, options.cpp) : [];
  const validation = options.validation ? dataset.validation.samples(inputs.length, limit, options.cpp) : [];
  const raw = options.calibration && dataset.calibration.hasBinary() || options.validation && dataset.validation.hasBinary();
  return { calibration, validation, compare: options.compare, profile: options.profile,
    ...(options.cpp ? { cpp: {} } : {}),
    ...inputSettings(inputs, !options.cpp && (options.calibration || options.validation), raw) };
}

function changed() {
  attemptKey = undefined;
  refreshStart();
}

function refreshStart() {
  const options = choices();
  const inputs = model?.inputs || [];
  const offline = !navigator.onLine;
  const submitting = busy && Boolean(model?.ready);
  modelUpload.disabled = !session || busy || offline;
  modelPicker.disabled = modelUpload.disabled;
  $("new-model").disabled = busy;
  $("target").disabled = busy || !$("target").options.length;
  $("preset").disabled = busy || !$("preset").options.length;
  for (const field of $("compile-form").querySelectorAll("fieldset")) field.disabled = busy;
  $("capability-note").hidden = !options.preset?.simulated;
  $("model-loading").hidden = !model || model.ready || model.failed;
  $("checks").hidden = !options.preset?.checks;
  $("checks-unavailable").hidden = options.preset?.target !== "910B2" || options.preset.checks;
  dataset.calibration.show(options.calibration, inputs, options.cpp);
  dataset.validation.show(options.validation, inputs, options.cpp);
  $("processing").hidden = !options.calibration && !options.validation;
  $("cpp-controls").hidden = !options.cppEnabled;
  pickCpp.hidden = options.cpp;
  $("cpp-source").hidden = !options.cpp;
  $("clear-cpp").disabled = busy;
  replaceCpp.disabled = busy;
  $("cpp-file-name").textContent = cppSource?.file.name || "";
  $("preparation").hidden = options.cpp;
  $("processing-or").hidden = !options.cppEnabled;
  $("padding").hidden = !["pad", "letterbox"].includes($("geometry").value);
  $("custom").hidden = $("values").value !== "custom";
  $("raw-bin").hidden = !(options.calibration && dataset.calibration.hasBinary() || options.validation && dataset.validation.hasBinary());
  if (!viewing || viewing.reuseInspection || viewing.inspection) renderStages(currentPlan(options));
  let hint = "";
  if (offline) hint = "网络恢复后可提交任务。";
  else if (submitting) hint = options.calibration || options.validation ? "正在上传数据并提交任务…" : "正在提交任务…";
  else if (!model) hint = "请选择本地 ONNX 文件。";
  else if (model.failed) hint = "模型检查失败，请更换文件后再试。";
  else if (!model.ready) hint = "等待模型检查通过。";
  else if (!options.preset) hint = "当前部署没有可用的编译预设。";
  else {
    try { configuration(); }
    catch (error) { hint = error.message; }
  }
  const start = $("start");
  start.disabled = busy || Boolean(hint);
  start.setAttribute("aria-busy", String(submitting));
  const label = submitting ? "提交中…" : "开始执行";
  if ($("start-label").textContent !== label) $("start-label").textContent = label;
  $("execution-plan").toggleAttribute("data-submitting", submitting);
  const hintElement = $("start-hint");
  if (hintElement.textContent !== hint) hintElement.textContent = hint;
}

function stopWatching() {
  clearTimeout(timer);
  viewing = undefined;
  $("results").hidden = true;
  logPanel.render();
  markCurrentTask();
}

function resetModel() {
  stopWatching();
  model = undefined;
  attemptKey = undefined;
  modelPicker.value = "";
  $("model-inputs").replaceChildren();
  $("model-inputs").hidden = true;
  $("model-name").hidden = true;
  $("task-detail").hidden = true;
  renderInputSettings([]);
  showStage("inspect", "idle");
}

function resetForm() {
  resetModel();
  dataset.calibration.clear();
  dataset.validation.clear();
  cppSource = undefined;
  $("compare").checked = false;
  $("profile").checked = false;
  $("geometry").value = "keep";
  $("values").value = "raw";
  $("layout").value = "auto";
  $("fill").value = "0";
  $("mean").value = "";
  $("std").value = "";
  $("basis").value = "raw";
  $("raw-bin").open = false;
  refreshStart();
}

function signInView(notice = "") {
  session = undefined;
  preferredPrecision = undefined;
  submissions.reset();
  $("workbench-switch").hidden = true;
  $("submissions").hidden = true;
  busy = false;
  resetForm();
  $("history").replaceChildren();
  $("history-loading").hidden = true;
  $("empty-history").hidden = true;
  $("refresh").disabled = false;
  $("session-loading").hidden = true;
  $("account").hidden = true;
  $("workbench").hidden = true;
  $("sign-in").hidden = false;
  $("login-form").reset();
  message(notice);
  $("login-form").elements.username.focus();
}

function loadPresets() {
  const target = $("target").value;
  const presets = session.workflow_presets.filter((preset) => preset.target === target);
  const select = $("preset");
  select.replaceChildren(...presets.map((preset) => new Option(precisionText[preset.precision], preset.id)));
  const choice = presets.find((preset) => preset.precision === preferredPrecision) ?? presets[0];
  if (choice) {
    select.value = choice.id;
    preferredPrecision ??= choice.precision;
  }
  changed();
}

async function enter(info) {
  session = info;
  $("session-loading").hidden = true;
  $("account-name").textContent = info.username;
  $("account").hidden = false;
  $("workbench-switch").hidden = false;
  selectWorkbench(false);
  $("sign-in").hidden = true;
  const targets = new Set(info.workflow_presets.map((preset) => preset.target));
  $("target").replaceChildren(...Array.from(targets, (target) => new Option(target, target)));
  $("file-help").textContent = `点击选择或拖入内嵌权重的 .onnx 文件，大小上限 ${Math.floor(info.max_upload_bytes / 1048576)} MiB。`;
  loadPresets();
  await loadHistory();
}

function selectWorkbench(submission) {
  $("submissions").hidden = !submission;
  $("workbench").hidden = submission;
  $("open-debug").setAttribute("aria-pressed", String(!submission));
  $("open-submission").setAttribute("aria-pressed", String(submission));
  if (submission) submissions.open(session);
  else submissions.close();
}

$("open-debug").addEventListener("click", () => selectWorkbench(false));
$("open-submission").addEventListener("click", () => selectWorkbench(true));

async function loadHistory() {
  const activeSession = session;
  $("refresh").disabled = true;
  if (!$("history").children.length) {
    $("history-loading").hidden = false;
    $("empty-history").hidden = true;
  }
  let tasks;
  try {
    tasks = await api("/tasks");
    if (session !== activeSession) return;
  } finally {
    if (session === activeSession) {
      $("history-loading").hidden = true;
      $("refresh").disabled = false;
    }
  }
  $("empty-history").hidden = tasks.length > 0;
  const items = tasks.map((task) => {
    const row = document.createElement("li");
    const button = document.createElement("button");
    const info = document.createElement("span");
    const name = document.createElement("span");
    const summary = document.createElement("span");
    const status = document.createElement("span");
    button.type = "button";
    button.dataset.taskId = task.id;
    name.textContent = task.filename;
    name.className = "history-name";
    name.title = task.filename;
    summary.className = "help history-caption";
    status.className = "status-pill";
    status.dataset.state = task.state;
    const [target, precision] = (task.preset || "").split("-");
    const description = precisionText[precision] ? `${target.toUpperCase()} · ${precisionText[precision]}` : presetText[task.preset] || operationText[task.operation];
    summary.textContent = description;
    status.textContent = stateText[task.state];
    info.append(name, summary);
    button.append(info, status);
    row.append(button);
    button.addEventListener("click", () => {
      if (busy) return;
      message("");
      resetForm();
      watchTask(task.id, operationText[task.operation], task.filename, task.operation === "inspect_onnx");
    });
    return row;
  });
  const focused = document.activeElement;
  const focusedTask = $("history").contains(focused) ? focused.dataset.taskId : undefined;
  $("history").replaceChildren(...items);
  markCurrentTask();
  if (focusedTask) {
    const button = [...$("history").querySelectorAll("button")].find((item) => item.dataset.taskId === focusedTask);
    button?.focus({ preventScroll: true });
  }
}

function markCurrentTask() {
  for (const button of $("history").querySelectorAll("button")) {
    button.setAttribute("aria-current", String(button.dataset.taskId === viewing?.id));
  }
}

function showOutputs(job) {
  $("results").hidden = !job.outputs.length;
  const model = job.outputs.find((output) => ["om", "simulated_om"].includes(output.kind));
  const outputs = model ? [model, ...job.outputs.filter((output) => output !== model)] : job.outputs;
  const items = outputs.map((output) => {
    const item = document.createElement("li");
    const info = document.createElement("div");
    const title = document.createElement("strong");
    const filename = document.createElement("span");
    const link = document.createElement("a");
    item.className = "output-file";
    info.className = "output-file-info";
    title.textContent = outputLabels[output.kind] || "文件";
    filename.className = "help";
    filename.textContent = output.filename;
    link.href = `${apiRoot}/files/${output.id}`;
    link.download = output.filename;
    link.className = "download-button download-icon-button";
    link.title = `下载 ${output.filename}`;
    link.setAttribute("aria-label", link.title);
    info.append(title, filename);
    item.append(info, link);
    return item;
  });
  $("downloads").replaceChildren(...items);
}

async function uploadSamples(samples, uploaded, activeSession) {
  const ids = [];
  for (const sample of samples) {
    const row = [];
    for (const file of sample) {
      if (session !== activeSession) throw new Error("会话已结束，请重新登录。");
      if (!uploaded.has(file)) {
        const asset = await api(`/dataset-files?${new URLSearchParams({ filename: file.name })}`, {
          method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
        });
        uploaded.set(file, asset.id);
      }
      row.push(uploaded.get(file));
    }
    ids.push(row);
  }
  return ids;
}

function showVerification(job, view) {
  const verdict = $("accuracy-verdict");
  const summary = job.accuracy_summary;
  verdict.hidden = !summary;
  const postprocess = $("postprocess-verdict");
  postprocess.hidden = !summary?.postprocess;
  if (summary) {
    verdict.dataset.result = summary.simulated ? "simulated" : summary.passed ? "passed" : "failed";
    const label = summary.simulated ? "模拟精度报告" : summary.passed ? "精度对比通过" : "精度对比超出容差";
    verdict.textContent = `${summary.postprocess ? "原始张量 · " : ""}${label} · ${summary.samples} 个样本`;
  }
  if (summary?.postprocess) {
    const { scores, errors, task } = summary.postprocess;
    const labels = { onnx_vs_om: "ONNX 与 OM", floating_om_vs_int8_om: "浮点 OM 与 INT8 OM" };
    const tasks = { classification: "分类", detection: "目标检测", semantic_segmentation: "语义分割", instance_segmentation: "实例分割" };
    const details = Object.entries(scores).map(([pair, score]) => `${labels[pair]} ${(score * 100).toFixed(1)}%`);
    if (tasks[task]) details.unshift(tasks[task]);
    if (summary.simulated && errors < summary.samples) details.push("已执行 ONNX 后处理（模拟模式）");
    if (errors) details.push(`${errors} 个样本后处理失败，详情见日志`);
    postprocess.textContent = ["后处理结果", ...details].join(" · ");
  }
  view.parent = job.parent_job_id;
  $("retry-parent").hidden = !view.parent;
  const steps = job.retryable_steps || [];
  $("retry-panel").hidden = !steps.length;
  if (!steps.length || view.retrySteps === steps.join(",")) return;
  view.retrySteps = steps.join(",");
  const inputs = Array.from({ length: job.validation_input_count }, (_, index) => ({ name: model?.inputs?.[index]?.name || `输入 ${index + 1}` }));
  retryDataset.show(true, inputs, job.cpp_processing);
  const actions = steps.map((step) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "quiet";
    button.textContent = `重试${stageText[step]}`;
    button.addEventListener("click", async () => {
      if (busy || view !== viewing || view.retrying) return;
      view.retrying = true;
      for (const action of actions) action.disabled = true;
      message("");
      const activeSession = session;
      try {
        const body = { step };
        if ($("retry-inputs").open) {
          const samples = retryDataset.samples(inputs.length, session.max_upload_bytes, job.cpp_processing);
          body.validation = await uploadSamples(samples, view.retryUploads ??= new Map(), activeSession);
        }
        if (viewing !== view || session !== activeSession) return;
        view.retryKey ??= {};
        view.retryKey[step] ??= submissionKey();
        const retried = await api(`/tasks/${job.id}/retry`, {
          method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": view.retryKey[step] }, body: JSON.stringify(body),
        });
        if (viewing === view) watchTask(retried.id, "验证重试", view.filename);
      } catch (error) {
        if (viewing === view) message(error.message);
      } finally {
        view.retrying = false;
        for (const action of actions) action.disabled = false;
      }
    });
    return button;
  });
  $("retry-actions").replaceChildren(...actions);
}

async function inspectResult(job, view) {
  const selected = model;
  if (!selected || job.input_id !== selected.id || job.operation !== "inspect_onnx") return;
  selected.failed = job.state === "failed" || job.state === "cancelled";
  if (job.state === "succeeded" && !selected.ready) {
    const report = job.outputs.find((output) => output.kind === "inspection");
    if (report) {
      const metadata = await api(`/files/${report.id}`);
      if (viewing !== view || model !== selected) return;
      const rows = metadata.inputs.map(({ name, shape, type }) => {
        const row = document.createElement("li");
        const dimensions = Array.isArray(shape) ? shape.map((dim) => dim ?? "?").join(" × ") : "?";
        row.textContent = `${name} · ${type ?? "未知类型"} · [${dimensions}]`;
        return row;
      });
      $("model-inputs").replaceChildren(...rows);
      $("model-inputs").hidden = !rows.length;
      selected.inputs = metadata.inputs;
      renderInputSettings(metadata.inputs, selected.inputDraft);
      delete selected.inputDraft;
      selected.ready = true;
    }
  }
  refreshStart();
}

async function refreshTask(view) {
  try {
    const job = await api(`/tasks/${view.id}`);
    if (viewing !== view) return;
    if (view.reuseInspection && !model && job.outputs.some((output) => output.kind === "inspection")) {
      model = { id: job.input_id, filename: view.filename };
      $("model-name").textContent = view.filename;
      $("model-name").hidden = false;
    }
    if (job.operation === "inspect_onnx") {
      view.inspection = true;
      showStage("inspect", job.state, job);
      renderStages(currentPlan(choices()));
    } else {
      showStage("inspect", "succeeded", job.stage_times?.inspect);
      if (Object.keys(job.stages).length) {
        renderStages(job.stages, job.stage_times);
      } else {
        renderStages({ compile: job.state }, { compile: job });
      }
    }
    $("cancel").hidden = terminal.has(job.state) || job.cancel_requested;
    const taskMessage = job.error || (job.cancel_requested && !terminal.has(job.state) ? "正在取消…" : "") ||
      (job.state === "succeeded" && Object.values(job.stages).includes("failed") ? "编译已完成。部分验证阶段失败，详情见日志。" : "") ||
      (job.state === "succeeded" && !job.outputs.length ? "该任务的文件已不在当前会话中，日志仍可查看。" : "") ||
      (job.state === "succeeded" && job.operation === "compile_om" ? "请在退出登录或会话到期前下载所需文件。" : "");
    $("task-message").textContent = taskMessage;
    $("task-message").hidden = !taskMessage;
    const outputIds = job.outputs.map(({ id }) => id).join(",");
    if (view.outputs !== outputIds) showOutputs(job);
    view.outputs = outputIds;
    showVerification(job, view);
    await inspectResult(job, view);
    if (viewing !== view) return;

    if (view.attempt !== job.attempt_id) {
      view.attempt = job.attempt_id;
      view.offset = 0;
      view.logs = createStageLog(Object.keys(stageText));
      view.logReady = false;
      view.logFinished = false;
      logPanel.render(view);
      logPanel.status("");
    }
    const part = await api(`/tasks/${view.id}/logs?offset=${view.offset}`);
    if (viewing !== view) return;
    if (part.attempt_id !== view.attempt) {
      timer = setTimeout(() => refreshTask(view), 250);
      return;
    }
    const additionalLog = part.next_offset > view.offset;
    const hasMore = part.has_more ?? additionalLog;
    view.offset = part.next_offset;
    if (additionalLog) view.logs.append(part.text);
    view.logStates = job.stages;
    view.logReady = !hasMore;
    view.logFinished = terminal.has(job.state);
    logPanel.render(view);
    if (!terminal.has(job.state) || hasMore) {
      timer = setTimeout(() => refreshTask(view), hasMore ? 150 : 900);
    } else {
      await loadHistory();
    }
  } catch (error) {
    if (viewing !== view) return;
    message(error.message);
    timer = setTimeout(() => refreshTask(view), 2500);
  }
}

function watchTask(id, label, filename, reuseInspection = false) {
  stopWatching();
  viewing = { id, filename, reuseInspection, offset: 0, attempt: null,
    logStage: "all", logs: createStageLog(Object.keys(stageText)) };
  $("task-title").textContent = `${label} · ${filename}`;
  $("task-detail").hidden = false;
  $("task-message").hidden = true;
  $("accuracy-verdict").hidden = true;
  $("postprocess-verdict").hidden = true;
  $("retry-panel").hidden = true;
  $("retry-parent").hidden = true;
  $("retry-inputs").open = false;
  retryDataset.clear();
  $("cancel").hidden = true;
  logPanel.render(viewing);
  markCurrentTask();
  if (!$("history").querySelector('[aria-current="true"]')) {
    const view = viewing;
    void loadHistory().catch((error) => { if (viewing === view) message(error.message); });
  }
  void refreshTask(viewing);
}

$("login-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  message("");
  const form = event.currentTarget;
  const button = form.querySelector("button");
  if (button.disabled) return;
  button.disabled = true;
  let loginAccepted = false;
  try {
    await api("/login", {
      method: "POST", headers: { "Content-Type": "application/json", "X-ATC-Login": "1" },
      body: JSON.stringify({ username: form.elements.username.value.trim(), password: form.elements.password.value }),
    });
    loginAccepted = true;
    form.reset();
    await enter(await api("/session"));
  } catch (error) {
    if (loginAccepted && !session && error.status === 401) {
      message(window.isSecureContext
        ? "登录后未能建立会话，请检查浏览器是否允许此站点使用 Cookie。"
        : "登录后未能建立会话。直接访问服务器请使用 HTTPS，也可通过 SSH 隧道访问本机地址。");
    } else {
      message(error.message);
    }
  } finally {
    form.elements.password.value = "";
    button.disabled = false;
  }
});

$("logout").addEventListener("click", async () => {
  if (!window.confirm("退出后，调试文件将无法下载。任务会继续，提交归档仍可在下次登录时下载。确定退出？")) return;
  try {
    await api("/logout", { method: "POST" });
    signInView();
  } catch (error) {
    message(error.message);
  }
});

$("target").addEventListener("change", loadPresets);
$("compile-form").addEventListener("input", (event) => {
  const { id, type } = event.target;
  if (id === "preset") preferredPrecision = selectedPreset()?.precision;
  if (!["model", "target"].includes(id) && type !== "file") changed();
});
$("new-model").addEventListener("click", () => {
  resetForm();
  message("");
  focusPicker(modelUpload);
});
for (const button of document.querySelectorAll(".history-toggle")) {
  const history = button.closest(".history");
  const title = history.querySelector("h2").textContent;
  const refresh = history.querySelector(".section-head > .quiet");
  const content = $(button.getAttribute("aria-controls"));
  button.addEventListener("click", () => {
    const collapsed = history.closest(".workbench-layout").toggleAttribute("data-history-collapsed");
    const label = `${collapsed ? "展开" : "折叠"}${title}`;
    button.setAttribute("aria-expanded", String(!collapsed));
    button.setAttribute("aria-label", label);
    button.title = label;
    content.hidden = collapsed;
    refresh.hidden = collapsed;
  });
}
$("refresh").addEventListener("click", () => loadHistory().catch((error) => message(error.message)));
$("retry-parent").addEventListener("click", () => {
  if (viewing?.parent) watchTask(viewing.parent, "转换任务", viewing.filename);
});

function showConnection() {
  $("connection").hidden = navigator.onLine;
  if (navigator.onLine && $("notice").textContent === connectionError) message("");
  refreshStart();
}

window.addEventListener("online", showConnection);
window.addEventListener("offline", showConnection);
showConnection();

async function uploadModel(files) {
  if (modelUpload.disabled) return;
  const activeSession = session;
  const file = files.length === 1 ? files[0].file : null;
  if (!file?.name.toLowerCase().endsWith(".onnx") || !file.size || file.size > activeSession.max_upload_bytes) {
    message("请添加一个大小在限制内的非空 .onnx 文件。");
    return;
  }
  const inputDraft = model?.ready ? captureInputSettings(model.inputs) : model?.inputDraft;
  const uploaded = model?.uploaded;
  resetModel();
  message("");
  busy = true;
  model = { filename: file.name, inputDraft, uploaded };
  $("model-name").textContent = file.name;
  $("model-name").hidden = false;
  showStage("inspect", "uploading");
  refreshStart();
  try {
    const job = await api(`/models?${new URLSearchParams({ filename: file.name })}`, {
      method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
    });
    if (session !== activeSession) return;
    model.id = job.input_id;
    showStage("inspect", job.state);
    watchTask(job.id, "模型检查", file.name);
  } catch (error) {
    if (session !== activeSession) return;
    model.failed = true;
    showStage("inspect", "failed");
    message(error.message);
  } finally {
    if (session === activeSession) {
      busy = false;
      refreshStart();
    }
  }
}

modelUpload.addEventListener("atc-files", ({ detail: files }) => void uploadModel(pickedFiles(files)));
modelPicker.addEventListener("change", () => {
  const files = pickedFiles(modelPicker.files);
  modelPicker.value = "";
  if (files.length) void uploadModel(files);
});
function selectCpp(files) {
  if (busy || !choices().cppEnabled) return;
  const file = files.length === 1 ? files[0] : null;
  if (!file || !matchesFileExtension(file.name, cppPicker.accept) || !file.size || file.size > session?.max_upload_bytes || file.name.length > 200) {
    message("请添加一个大小在限制内的非空 .cpp 或 .cc 文件。");
    return;
  }
  const moveFocus = document.activeElement === pickCpp;
  cppSource = { file };
  message("");
  changed();
  if (moveFocus) replaceCpp.focus();
}
pickCpp.addEventListener("click", () => cppPicker.click());
replaceCpp.addEventListener("click", () => cppPicker.click());
cppPicker.addEventListener("change", () => {
  if (cppPicker.files.length) selectCpp(cppPicker.files);
  cppPicker.value = "";
});
bindDrop($("processing"), (transfer) => selectCpp(transfer.files));
$("clear-cpp").addEventListener("click", () => {
  cppSource = undefined;
  changed();
  pickCpp.focus();
});
preventFileNavigation();

$("compile-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("start").disabled) return;
  const activeSession = session;
  const preset = $("preset").value;
  const key = attemptKey ??= submissionKey();
  busy = true;
  const selected = model;
  const source = cppSource;
  refreshStart();
  message("");
  try {
    const payload = configuration();
    const uploaded = selected.uploaded ??= new Map();
    for (const role of ["calibration", "validation"]) {
      payload[role] = await uploadSamples(payload[role], uploaded, activeSession);
    }
    if (session !== activeSession) return;
    if (payload.cpp) {
      source.id ||= (await api(`/submission-files/source?${new URLSearchParams({ filename: source.file.name })}`, {
        method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: source.file,
      })).id;
      payload.cpp.source_id = source.id;
    }
    if (session !== activeSession) return;
    const job = await api("/conversions", {
      method: "POST", headers: { "Content-Type": "application/json", "Idempotency-Key": key },
      body: JSON.stringify({ model_id: selected.id, preset, ...payload }),
    });
    if (session !== activeSession) return;
    attemptKey = undefined;
    renderStages(currentPlan(choices()));
    showStage("compile", job.state);
    watchTask(job.id, "编译", model.filename);
  } catch (error) {
    if (session === activeSession) message(error.message);
  } finally {
    if (session === activeSession) {
      busy = false;
      refreshStart();
    }
  }
});

$("cancel").addEventListener("click", async (event) => {
  const button = event.currentTarget;
  const view = viewing;
  if (!view || button.disabled || !window.confirm("确定取消该任务？")) return;
  button.disabled = true;
  try {
    await api(`/tasks/${view.id}/cancel`, { method: "POST" });
    if (viewing === view) $("cancel").hidden = true;
  } catch (error) {
    message(error.message);
  } finally {
    button.disabled = false;
  }
});

try {
  await enter(await api("/session"));
} catch (error) {
  if (!session) signInView(error.message === "Sign in to continue." ? "" : error.message);
  else message(error.message);
}
