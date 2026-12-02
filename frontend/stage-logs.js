const stageMarker = /^(Stage|Submission stage) ([a-z0-9_]+) (started|finished)\.\r?$/;

export function createStageLog(names, prefix = "Stage") {
  const stages = new Set(names);
  const byStage = new Map();
  let full = "";
  let tail = "";
  let active;

  return {
    append(text) {
      full += text;
      const lines = (tail + text).split("\n");
      // A poll can end partway through a marker or an ordinary log line.
      tail = lines.pop();
      for (const line of lines) {
        const [, marker, stage, action] = stageMarker.exec(line) || [];
        if (marker === prefix && action === "started" && stages.has(stage)) active = stage;
        if (active) byStage.set(active, (byStage.get(active) || "") + line + "\n");
        if (marker === prefix && action === "finished" && stage === active) active = undefined;
      }
    },
    text(stage) {
      if (stage === "all") return full;
      return (byStage.get(stage) || "") + (stage === active ? tail : "");
    },
  };
}
