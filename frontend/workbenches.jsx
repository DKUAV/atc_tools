import React from "react";
import { Button, Card, Layout } from "antd";
import { FilePicker } from "./components.jsx";
import { CPP_SOURCE_ACCEPT } from "./uploads.js";

function Panel({ children, ...attributes }) {
  return <Card {...attributes} styles={{ body: { padding: 0 } }}>{children}</Card>;
}

function LogPanel({ prefix = "" }) {
  const titleId = `${prefix}logs-title`;
  const logsId = `${prefix}logs`;
  return <Panel id={`${prefix}task-logs`} className="panel task-logs" aria-labelledby={titleId} hidden>
    <div className="section-head">
      <h2 id={titleId}>运行日志</h2>
      <div className="log-actions">
        <Button id={`${prefix}copy-log`} className="quiet" htmlType="button" type="text" disabled>复制日志</Button>
        <Button id={`${prefix}download-log`} className="quiet" htmlType="button" type="text" disabled>下载日志</Button>
      </div>
    </div>
    <p id={`${prefix}log-status`} className="help log-status" role="status" hidden></p>
    <div id={`${prefix}log-tabs`} className="log-tabs" role="tablist" aria-label="日志阶段" hidden></div>
    <pre id={logsId} tabIndex="0" aria-labelledby={titleId}>等待日志…</pre>
    <div id={`${prefix}log-resize`} className="log-resize" role="separator" tabIndex="0" aria-label="调整日志窗口高度" aria-controls={logsId} aria-orientation="horizontal" title="拖动调整日志窗口高度"></div>
  </Panel>;
}

export function Workbenches() {
  return <Layout className="app-layout">
  <Layout.Header className="topbar">
    <div className="topbar-inner">
      <a className="brand" href="/" aria-label="ATC Tools 首页"><span className="brand-mark" aria-hidden="true"></span>ATC Tools</a>
      <nav id="workbench-switch" className="workbench-switch" aria-label="工作台" hidden>
        <Button htmlType="button" type="text" id="open-debug" aria-pressed="true">调试工作台</Button>
        <Button htmlType="button" type="text" id="open-submission" aria-pressed="false">提交工作台</Button>
      </nav>
      <div id="account" className="account" hidden>
        <span id="account-name" className="account-name"></span><Button id="logout" className="quiet" htmlType="button" type="text">退出登录</Button>
      </div>
    </div>
  </Layout.Header>
  <main>
    <p id="notice" className="notice" role="status" hidden></p>
    <p id="connection" className="notice connection" role="status" hidden>连接已断开。当前配置和已加载的任务信息仍保留在此页面。</p>
    <section id="session-loading" className="startup" aria-busy="true" aria-label="正在加载工作台">
      <div className="panel startup-card" aria-hidden="true">
        <span className="skeleton skeleton-title"></span>
        <span className="skeleton skeleton-line"></span>
        <span className="skeleton skeleton-block"></span>
      </div>
    </section>
    <Panel id="sign-in" className="panel login" hidden aria-labelledby="login-title">
      <span className="brand-mark login-mark" aria-hidden="true"></span>
      <h1 id="login-title">登录工作台</h1>
      <p>使用实验室管理员分配的账号。</p>
      <form id="login-form" method="post">
        <label>账号<input name="username" autoComplete="username" required maxLength="64" /></label>
        <label>密码<input name="password" type="password" autoComplete="current-password" required maxLength="128" /></label>
        <Button htmlType="submit" type="primary" className="primary">登录</Button>
      </form>
    </Panel>
    <section id="submissions" className="workbench-layout submission-layout" aria-labelledby="submission-title" hidden>
      <div className="page-head">
        <div className="page-title"><h1 id="submission-title">提交工作台</h1><p>上传 ONNX、C++ 源文件和数据集，发起交付验收。</p></div>
        <Button htmlType="button" type="default" id="new-submission" className="secondary new-button" disabled><span aria-hidden="true">+</span>新建提交</Button>
      </div>
      <Panel className="panel history" aria-labelledby="submission-history-title">
        <div className="section-head">
          <div className="panel-heading">
            <Button className="history-toggle" htmlType="button" type="default" aria-controls="submission-history-content" aria-expanded="true" aria-label="折叠历史提交" title="折叠历史提交">
              <span className="section-icon history-icon" aria-hidden="true"></span>
            </Button>
            <h2 id="submission-history-title">历史提交</h2>
          </div>
          <Button htmlType="button" type="text" id="submission-refresh" className="quiet">刷新</Button>
        </div>
        <div id="submission-history-content" className="history-content">
          <div id="submission-history-loading" className="history-loading" role="status" hidden>
            <span className="sr-only">正在加载提交…</span>
            <div className="skeleton-row" aria-hidden="true"><span className="skeleton skeleton-line"></span><span className="skeleton skeleton-pill"></span></div>
            <div className="skeleton-row" aria-hidden="true"><span className="skeleton skeleton-line"></span><span className="skeleton skeleton-pill"></span></div>
          </div>
          <p id="submission-empty-history" className="empty-history help" hidden>暂无提交</p>
          <ul id="submission-history" className="history-list"></ul>
        </div>
      </Panel>
      <div className="work-grid">
        <Panel className="panel configuration" aria-labelledby="submission-form-title">
          <div className="panel-heading">
            <span className="section-icon model-icon" aria-hidden="true"></span>
            <h2 id="submission-form-title">提交配置</h2>
          </div>
          <form id="submission-form">
            <fieldset id="submission-fields">
              <div className="fields">
                <label className="wide-field">算法名称<input name="algorithm_name" maxLength="200" required /></label>
                <label>版本号<input name="algorithm_version" maxLength="64" placeholder="例如 1.2.0" pattern=".*\S.*" required /></label>
                <label>组别<input name="group" maxLength="200" required /></label>
                <label>联系人<input name="contact_name" maxLength="200" required /></label>
                <label>联系方式<input name="contact_details" maxLength="200" required /></label>
              </div>
              <label id="submission-revision-label" hidden>基于提交<input name="revision_label" readOnly /></label>
              <FilePicker name="model" accept=".onnx" title="ONNX 模型" help="点击选择或拖入内嵌权重的 .onnx 文件" fileNameId="submission-model-name" />
              <ul id="submission-model-inputs" className="model-inputs" aria-label="模型输入" hidden></ul>
              <fieldset id="submission-shape-options" className="options" hidden>
                <legend>模型输入尺寸</legend>
                <div id="submission-shapes" className="input-options"></div>
              </fieldset>
              <FilePicker name="source" accept={CPP_SOURCE_ACCEPT} title="预处理/后处理 C++ 文件" help="上传新版 process.cc，或使用旧接口的 .cpp / .cc 文件" fileNameId="submission-source-name" />
              <FilePicker name="calibration" accept=".zip" title="校准集" help="上传含 calibration/ 的 .zip，用于 INT8 量化" fileNameId="submission-calibration-name" />
              <FilePicker name="validation" accept=".zip" title="验证集" help="上传含 validation/ 和 dataset.json 的 .zip，用于 Golden 对比" fileNameId="submission-validation-name" />
            </fieldset>
            <p id="submission-mode-note" className="mode-note" hidden><strong>模拟模式</strong><span>ONNX 和 C++ 前后处理实际执行，编译和 NPU 产物为模拟结果。</span></p>
            <p id="submission-status" className="notice" role="status" hidden></p>
            <div className="start-row">
              <Button htmlType="submit" type="primary" className="primary" aria-busy="false" disabled>开始验收</Button>
              <Button htmlType="button" type="text" id="submission-clear-revision" className="quiet" hidden>作为独立提交</Button>
              <p id="submission-progress" className="help" role="status" hidden></p>
            </div>
          </form>
        </Panel>
        <Panel className="panel execution" aria-labelledby="submission-stages-title">
          <div className="section-head execution-top">
            <div className="panel-heading execution-heading">
              <span className="section-icon execution-icon" aria-hidden="true"></span>
              <h2 id="submission-stages-title">验收流程</h2>
            </div>
            <div hidden><a id="submission-archive" className="download-button download-primary" download>下载交付包</a></div>
          </div>
          <div id="submission-stages" className="stages" aria-live="polite"></div>
          <div id="submission-detail" className="task-detail" hidden>
            <div className="section-head">
              <h3>验收结果</h3>
              <span id="submission-result" className="status-pill" aria-live="polite"></span>
            </div>
            <p id="submission-error" className="help" hidden></p>
            <div id="submission-agreement" className="mode-note" hidden></div>
            <div className="submission-actions">
              <Button htmlType="button" type="default" id="submission-retry" className="secondary" hidden>重试失败阶段</Button>
              <Button htmlType="button" type="text" id="submission-revise" className="quiet" hidden>提交新版本</Button>
            </div>
          </div>
        </Panel>
      </div>
      <LogPanel prefix="submission-" />
    </section>
    <div id="workbench" className="workbench-layout" hidden>
      <div className="page-head">
        <div className="page-title"><h1>调试工作台</h1><p>上传 ONNX，配置并执行模型转换。</p></div>
        <Button htmlType="button" type="default" id="new-model" className="secondary new-button"><span aria-hidden="true">+</span>新建转换</Button>
      </div>
      <Panel className="panel history" aria-labelledby="history-title">
        <div className="section-head">
          <div className="panel-heading">
            <Button id="toggle-history" className="history-toggle" htmlType="button" type="default" aria-controls="history-content" aria-expanded="true" aria-label="折叠历史任务" title="折叠历史任务">
              <span className="section-icon history-icon" aria-hidden="true"></span>
            </Button>
            <h2 id="history-title">历史任务</h2>
          </div>
          <Button htmlType="button" type="text" id="refresh" className="quiet">刷新</Button>
        </div>
        <div id="history-content" className="history-content">
          <div id="history-loading" className="history-loading" role="status" hidden>
            <span className="sr-only">正在加载任务…</span>
            <div className="skeleton-row" aria-hidden="true"><span className="skeleton skeleton-line"></span><span className="skeleton skeleton-pill"></span></div>
            <div className="skeleton-row" aria-hidden="true"><span className="skeleton skeleton-line"></span><span className="skeleton skeleton-pill"></span></div>
          </div>
          <p id="empty-history" className="empty-history help" hidden>暂无任务</p>
          <ul id="history" className="history-list"></ul>
        </div>
      </Panel>
      <div className="work-grid">
        <Panel className="panel configuration" aria-labelledby="configuration-title">
          <div className="panel-heading">
            <span className="section-icon model-icon" aria-hidden="true"></span>
            <h2 id="configuration-title">转换配置</h2>
          </div>
          <form id="compile-form">
            <FilePicker id="model-upload" inputId="model" accept=".onnx" title="ONNX 模型" help="点击选择或拖入内嵌权重的 .onnx 文件" helpId="file-help" fileNameId="model-name" />
            <div id="model-loading" className="loading-inset" role="status" hidden>
              <span className="skeleton skeleton-line" aria-hidden="true"></span>
              <span>正在读取模型输入…</span>
            </div>
            <ul id="model-inputs" className="model-inputs" aria-label="模型输入" hidden></ul>
            <div className="fields">
              <label>目标设备<select id="target" disabled></select></label>
              <label>编译预设<select id="preset" disabled></select></label>
            </div>
            <p id="capability-note" className="mode-note" hidden><strong>模拟模式</strong><span>输入数据会实际处理，编译和 NPU 产物为模拟结果。</span></p>
            <fieldset id="shapes" className="options" hidden>
              <legend>模型输入尺寸</legend>
              <div id="shape-inputs" className="input-options"></div>
            </fieldset>
            <fieldset id="checks" className="options" hidden>
              <legend>910B2 验证选项</legend>
              <label className="check"><input type="checkbox" id="compare" />精度对比</label>
              <label className="check"><input type="checkbox" id="profile" />msprof 性能采集</label>
            </fieldset>
            <p id="checks-unavailable" className="mode-note" hidden>当前部署未配置 910B2 运行设备。请联系管理员启用精度对比和 msprof 性能采集。</p>
            <fieldset id="processing" className="options" hidden>
              <legend>前后处理</legend>
              <div id="cpp-controls" hidden>
                <button id="pick-cpp" className="upload-zone cpp-upload" type="button">
                  <span className="upload-mark" aria-hidden="true"></span>
                  <span>
                    <strong className="upload-title">预处理/后处理 C++ 文件</strong>
                    <span className="upload-help">点击选择或拖入 .cpp 或 .cc 文件</span>
                  </span>
                </button>
                <div id="cpp-source" className="cpp-source" hidden>
                  <div className="upload-copy">
                    <span className="section-icon model-icon" aria-hidden="true"></span>
                    <div>
                      <strong id="cpp-file-name" className="upload-title" aria-live="polite"></strong>
                      <span className="upload-help">校准集和验证集使用此文件处理。</span>
                    </div>
                  </div>
                  <div className="picker-actions">
                    <Button id="replace-cpp" htmlType="button" aria-describedby="cpp-file-name">更换源码</Button>
                    <Button id="clear-cpp" className="quiet" htmlType="button" type="text">移除源码</Button>
                  </div>
                </div>
                <input id="cpp-picker" type="file" accept={CPP_SOURCE_ACCEPT} hidden />
              </div>
              <div id="preparation" className="input-options">
                <p id="processing-or" className="processing-or help" hidden>或使用内置配置</p>
                <p className="help">校准集和验证集共用此配置。先处理尺寸，再处理数值。</p>
                <div className="fields">
                  <label>尺寸处理<select id="geometry"><option value="keep">保持原尺寸</option><option value="resize">缩放到目标尺寸</option><option value="pad">补边到目标尺寸</option><option value="letterbox">等比例缩放并补边</option></select></label>
                  <label>输入布局<select id="layout"><option value="auto">自动识别</option><option value="nchw">NCHW / CHW</option><option value="nhwc">NHWC / HWC</option></select></label>
                </div>
                <label id="padding" hidden>补边值<input type="number" step="any" id="fill" defaultValue="0" /></label>
                <label>数值处理<select id="values"><option value="raw">使用原值</option><option value="unit">除以 255</option><option value="imagenet">ImageNet 标准化</option><option value="custom">自定义标准化</option></select></label>
                <div id="custom" className="input-options" hidden>
                  <label>标准化前<select id="basis"><option value="raw">使用原值</option><option value="unit">先除以 255</option></select></label>
                  <label>各通道均值<input id="mean" placeholder="0.485, 0.456, 0.406" /></label>
                  <label>各通道标准差<input id="std" placeholder="0.229, 0.224, 0.225" /></label>
                </div>
                <details id="raw-bin" hidden><summary>指定 .bin 源尺寸或类型</summary><div id="raw-inputs" className="input-options"></div></details>
              </div>
            </fieldset>
            <div id="calibration-set" hidden></div>
            <div id="validation-set" hidden></div>
            <div className="start-row">
              <Button id="start" className="primary" htmlType="submit" type="primary" aria-busy="false" disabled><span id="start-label">开始执行</span></Button>
              <p id="start-hint" className="help" aria-live="polite"></p>
            </div>
          </form>
        </Panel>
        <div className="execution-column">
          <Panel id="execution-plan" className="panel execution" aria-labelledby="execution-title">
            <div className="panel-heading execution-heading">
              <span className="section-icon execution-icon" aria-hidden="true"></span>
              <h2 id="execution-title">执行计划</h2>
            </div>
            <div id="stages" className="stages" aria-live="polite"></div>
            <div id="task-detail" className="task-detail" hidden>
              <div className="section-head"><h3 id="task-title">任务详情</h3><Button id="cancel" className="quiet" htmlType="button" type="text" hidden>取消任务</Button></div>
              <p id="task-message" className="help" aria-live="polite" hidden></p>
              <p id="accuracy-verdict" className="mode-note" hidden></p>
              <p id="postprocess-verdict" className="mode-note" hidden></p>
              <div id="retry-panel" hidden>
                <details id="retry-inputs"><summary>更换验证集</summary><div id="retry-dataset"></div></details>
                <div id="retry-actions" className="picker-actions"></div>
              </div>
              <Button id="retry-parent" className="quiet" htmlType="button" type="text" hidden>返回原转换任务</Button>
            </div>
          </Panel>
          <Panel id="results" className="panel outputs" aria-labelledby="outputs-title" hidden>
            <h2 id="outputs-title">输出文件</h2>
            <ul id="downloads" className="downloads"></ul>
          </Panel>
        </div>
      </div>
      <LogPanel />
    </div>
  </main>
  </Layout>;
}
