import React, { useRef } from "react";
import { createRoot } from "react-dom/client";
import { ConfigProvider, Steps, Tag, Upload } from "antd";
import zhCN from "antd/locale/zh_CN";

const csp = { nonce: document.querySelector('meta[name="csp-nonce"]').content };
const theme = {
  token: {
    colorPrimary: "#3558cc",
    colorText: "#172641",
    borderRadius: 9,
    controlHeight: 36,
    fontFamily: '"Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif',
  },
};
const stageStatus = { queued: "process", uploading: "process", running: "process", succeeded: "finish", failed: "error" };
const tagColor = { queued: "blue", uploading: "blue", running: "blue", succeeded: "green", failed: "red", cancelled: "orange" };
const timelines = new Map();

export function Design({ children }) {
  return <ConfigProvider csp={csp} theme={theme} locale={zhCN}>{children}</ConfigProvider>;
}

export function setupTimelines() {
  for (const id of ["stages", "submission-stages"]) {
    timelines.set(id, createRoot(document.getElementById(id)));
  }
}

export function elapsedTime(timing) {
  const milliseconds = Date.parse(timing?.finished_at) - Date.parse(timing?.started_at);
  if (!Number.isFinite(milliseconds) || milliseconds < 0) return "";
  if (milliseconds < 1000) return `${milliseconds} 毫秒`;
  if (milliseconds < 60000) return `${(milliseconds / 1000).toFixed(1)} 秒`;
  const seconds = Math.floor(milliseconds / 1000);
  return `${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒`;
}

export function drawTimeline(id, stages) {
  const items = stages.map(({ key, title, state, label, duration }) => ({
    key,
    status: stageStatus[state] || "wait",
    title: <span className="stage-line">
      <span className="stage-name" data-stage={key}>{title}</span>
      <span className="stage-result">
        {duration && <span className="stage-time">{duration}</span>}
        <Tag color={tagColor[state]} data-state={state}>{label}</Tag>
      </span>
    </span>,
  }));
  timelines.get(id).render(<Design><Steps orientation="vertical" type="dot" size="small"
    classNames={{ itemSection: "stage-section", itemTitle: "stage-title" }} items={items} /></Design>);
}

export function FilePicker({ id, inputId, name, accept, title, help, helpId, fileNameId }) {
  const picker = useRef(null);
  const activate = (event) => {
    if (event.key === " " && event.target.matches('[role="button"]') && !picker.current.matches(":disabled")) {
      event.preventDefault();
      event.target.click();
    }
  };
  return <fieldset id={id} ref={picker} className="file-picker" data-submission-file={name} onKeyDown={activate}>
    <Upload.Dragger
      accept={{ format: accept, filter: "native" }}
      multiple
      showUploadList={false}
      aria-label={title}
      beforeUpload={(file, files) => {
        if (file === files[0] && !picker.current.matches(":disabled")) {
          picker.current.dispatchEvent(new CustomEvent("atc-files", { detail: files }));
        }
        return Upload.LIST_IGNORE;
      }}
    >
      <span className="upload-copy">
        <span className="upload-mark" aria-hidden="true" />
        <span>
          <strong className="upload-title">{title}</strong>
          <span id={helpId} className="upload-help">{help}</span>
        </span>
      </span>
    </Upload.Dragger>
    <input id={inputId} name={name} type="file" accept={accept} hidden />
    <p id={fileNameId} className="model-name" aria-live="polite" hidden></p>
  </fieldset>;
}
