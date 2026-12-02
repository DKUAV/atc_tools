const byId = (id) => document.getElementById(id);
const labels = {
  intake: "上传与输入校验", onnx: "执行 ONNX", fp16_compile: "编译 FP16 OM",
  fp16_run: "执行 910B2 FP16 OM", quantize: "AMCT INT8 量化", int8_compile: "编译 INT8 OM",
  int8_run: "执行 910B2 INT8 OM", compare: "Golden 对比", profile: "910B2 性能采集", archive: "归档",
};
const states = {
  pending: "待执行", queued: "排队中", running: "执行中", succeeded: "完成",
  failed: "失败", rejected: "FP16 未通过", verified: "模拟验收通过", archived: "已归档",
  skipped: "已跳过",
};

export function mountSubmissions(api) {
  const form = byId("submission-form");
  const history = byId("submission-history");
  const submit = form.querySelector("[type=submit]");
  const fieldset = byId("submission-fields");
  let session;
  let generation = 0;
  let current;
  let revision;
  let timer;
  let attempt;
  let visible = false;
  let refreshRequest = 0;

  function announce(message) {
    const status = byId("submission-status");
    status.textContent = message;
    status.hidden = !message;
  }

  function render(row) {
    current = row;
    const stages = row?.stages || Object.keys(labels).map((name) => ({ name, state: "pending" }));
    byId("submission-stages").replaceChildren(...stages.map((stage) => {
      const item = document.createElement("li");
      const status = document.createElement("span");
      const elapsed = (Date.parse(stage.finished_at) - Date.parse(stage.started_at)) / 1000;
      item.textContent = labels[stage.name];
      status.textContent = states[stage.state] + (Number.isFinite(elapsed) ? ` · ${elapsed.toFixed(1)} 秒` : "");
      status.className = "status-pill";
      status.dataset.state = stage.state;
      item.append(status);
      return item;
    }));
    const agreement = byId("submission-agreement");
    agreement.replaceChildren();
    if (row?.agreement) {
      const details = document.createElement("dl");
      const scores = { onnx: "ONNX", fp16_run: "FP16", int8_run: "INT8（仅记录）" };
      for (const [key, label] of Object.entries(scores)) {
        const title = document.createElement("dt"), score = document.createElement("dd");
        title.textContent = label;
        score.textContent = (row.agreement.means[key] * 100).toFixed(1) + "%";
        details.append(title, score);
      }
      const threshold = document.createElement("p");
      threshold.textContent = `FP16 门槛 ${(row.agreement.policy.threshold * 100).toFixed(1)}%`;
      agreement.append(threshold, details);
    }
    byId("submission-retry").hidden = row?.state !== "failed";
    byId("submission-revise").hidden = !row?.editable || ["queued", "running"].includes(row.state);
    const archive = byId("submission-archive");
    archive.hidden = !row?.archive;
    if (row?.archive) archive.href = row.archive;
    const log = byId("submission-log");
    log.hidden = !row || row.state === "queued";
    if (row) log.href = `/web/api/submissions/${row.id}/log`;
  }

  async function refresh(id = current?.id) {
    clearTimeout(timer);
    const active = generation;
    const request = ++refreshRequest;
    try {
      const records = await api("/submissions");
      if (active !== generation || request !== refreshRequest) return;
      history.replaceChildren(new Option("请选择提交", ""), ...records.map((row) =>
        new Option(`${row.algorithm_name} · 版本 ${row.revision} · ${states[row.state]}`, row.id)));
      const selected = id && records.find((row) => row.id === id);
      const row = selected || (id ? await api(`/submissions/${id}`) : undefined);
      if (active !== generation || request !== refreshRequest) return;
      render(row);
      history.value = row?.id || "";
      announce(row?.error || (row ? states[row.state] : session?.submission_enabled ? "" : "此部署尚未启用提交验收。"));
      if (visible && row && ["queued", "running"].includes(row.state)) {
        timer = setTimeout(() => refresh(row.id), 1600);
      }
    } catch (error) {
      if (active === generation && request === refreshRequest) announce(error.message);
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

  function showInputs(inputs = []) {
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
        field.placeholder = "1, 3, 640, 640";
        field.dataset.inputIndex = String(index);
        label.append(field);
        shapes.append(label);
      }
    });
  }

  form.addEventListener("input", (event) => {
    if (attempt) {
      attempt.id = nextId();
      if (["model", "source", "dataset"].includes(event.target.name)) {
        delete attempt[event.target.name];
      }
      if (event.target.name === "model") {
        delete attempt.modelInputs;
        showInputs();
      }
    }
  });
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const active = generation;
    submit.disabled = true;
    const fields = new FormData(form);
    fieldset.disabled = true;
    attempt ||= { id: nextId() };
    const files = attempt;
    try {
      announce("正在上传并检查模型…");
      files.model ||= await upload("/models", fields.get("model"));
      let inspection = await api(`/tasks/${files.model.id}`);
      while (["queued", "running"].includes(inspection.state)) {
        await new Promise((resolve) => setTimeout(resolve, 700));
        if (active !== generation) return;
        inspection = await api(`/tasks/${files.model.id}`);
      }
      if (active !== generation) return;
      if (inspection.state !== "succeeded") {
        throw new Error(inspection.error || "模型检查失败。");
      }
      if (!files.modelInputs) {
        const report = inspection.outputs.find((output) => output.kind === "inspection");
        if (!report) throw new Error("模型检查报告不可用。");
        files.modelInputs = (await api(`/files/${report.id}`)).inputs;
        if (active !== generation) return;
        showInputs(files.modelInputs);
      }
      const shapes = {};
      for (const field of byId("submission-shapes").querySelectorAll("input")) {
        const value = field.value.trim().split(/\s*,\s*/);
        if (!value.every((dim) => /^[1-9]\d*$/.test(dim) && Number.isSafeInteger(Number(dim)))) {
          announce("请为每个动态输入填写逗号分隔的具体形状后再开始验收。");
          field.focus();
          return;
        }
        shapes[field.dataset.inputIndex] = value.map(Number);
      }
      announce("正在上传 C++ 源文件和数据集…");
      files.source ||= await upload("/submission-files/source", fields.get("source"));
      if (active !== generation) return;
      files.dataset ||= await upload("/submission-files/dataset", fields.get("dataset"));
      if (active !== generation) return;
      const result = await post("/submissions", {
        submission_id: files.id, revision_of: revision || null, model: files.model.input_id,
        source: files.source.id, dataset: files.dataset.id, shapes,
        ...Object.fromEntries(["algorithm_name", "group", "contact_name", "contact_details"]
          .map((name) => [name, fields.get(name)])),
      });
      if (active !== generation) return;
      form.reset();
      showInputs();
      clearRevision();
      await refresh(result.id);
    } catch (error) {
      if (active === generation) announce(error.message);
    } finally {
      if (active === generation) {
        fieldset.disabled = false;
        submit.disabled = !session?.submission_enabled;
      }
    }
  });

  function clearRevision() {
    revision = undefined;
    attempt = undefined;
    byId("submission-revision-label").hidden = true;
    byId("submission-clear-revision").hidden = true;
  }

  byId("submission-retry").addEventListener("click", async () => {
    const active = generation;
    try {
      const row = await post(`/submissions/${current.id}/retry`, {});
      if (active === generation) await refresh(row.id);
    } catch (error) {
      if (active === generation) announce(error.message);
    }
  });
  byId("submission-revise").addEventListener("click", () => {
    revision = current.id;
    attempt = undefined;
    form.elements.revision_label.value = `${current.algorithm_name} · 版本 ${current.revision}`;
    form.elements.algorithm_name.value = current.algorithm_name;
    byId("submission-revision-label").hidden = false;
    byId("submission-clear-revision").hidden = false;
    form.elements.algorithm_name.focus();
  });
  byId("submission-clear-revision").addEventListener("click", clearRevision);
  byId("submission-refresh").addEventListener("click", () => refresh());
  history.addEventListener("change", () => refresh(history.value));

  return {
    open(info) {
      visible = true;
      session = info;
      submit.disabled = fieldset.disabled || !info.submission_enabled;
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
      fieldset.disabled = false;
      form.reset();
      showInputs();
      clearRevision();
      history.replaceChildren();
      render();
      announce("");
    },
  };
}
