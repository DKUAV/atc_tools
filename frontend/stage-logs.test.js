import assert from "node:assert/strict";
import test from "node:test";
import { createStageLog } from "./stage-logs.js";

test("keeps the original stream and splits markers across poll responses", () => {
  const logs = createStageLog(["compile", "profile"]);
  const chunks = [
    "Executor identity\r\nStage com",
    "pile started.\r\nCompiling\r\nStage compile fini",
    "shed.\r\nExecutor info\r\nStage profile started.\r\nPartial",
    " profile output",
  ];
  chunks.forEach((chunk) => logs.append(chunk));
  assert.equal(logs.text("all"), chunks.join(""));
  assert.equal(logs.text("compile"), "Stage compile started.\r\nCompiling\r\nStage compile finished.\r\n");
  assert.equal(logs.text("profile"), "Stage profile started.\r\nPartial profile output");
});

test("keeps errors without a finish marker and combines repeated stages", () => {
  const logs = createStageLog(["compile", "compare"]);
  logs.append("Stage compile started.\nCompiler failed\nStage compare started.\nComparison data\n");
  logs.append("Stage compare finished.\nOutside the stages\nStage compile started.\nStage compile finished.\n");
  assert.equal(logs.text("compile"), "Stage compile started.\nCompiler failed\nStage compile started.\nStage compile finished.\n");
  assert.equal(logs.text("compare"), "Stage compare started.\nComparison data\nStage compare finished.\n");
  assert.equal(logs.text("profile"), "");
});

test("keeps unmarked and unknown-stage logs available as a full log", () => {
  const logs = createStageLog(["compile"]);
  const text = "Model inspection output\nStage unknown started.\nUnrelated output";
  logs.append(text);
  assert.equal(logs.text("all"), text);
  assert.equal(logs.text("compile"), "");
  assert.equal(logs.text("unknown"), "");
});

test("groups submission output by its own markers, including FP16 and INT8", () => {
  const logs = createStageLog(["fp16_compile", "int8_run"], "Submission stage");
  const compile = "Submission stage fp16_compile started.\nStage int8_run started.\nATC output\n";
  const run = "Submission stage int8_run started.\nExecutor error";
  logs.append("Executor identity\n" + compile + "Submission stage int8_");
  logs.append("run started.\nExecutor error");
  assert.equal(logs.text("fp16_compile"), compile);
  assert.equal(logs.text("int8_run"), run);
  assert.equal(logs.text("all"), "Executor identity\n" + compile + run);
});
