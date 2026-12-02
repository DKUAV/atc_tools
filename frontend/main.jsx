import React from "react";
import { createRoot } from "react-dom/client";
import { flushSync } from "react-dom";
import { Design, setupTimelines } from "./components.jsx";
import { Workbenches } from "./workbenches.jsx";
import "antd/dist/reset.css";
import "./workbench.css";

const root = createRoot(document.getElementById("app"));
flushSync(() => root.render(<Design><Workbenches /></Design>));
setupTimelines();
// The request controllers bind to the mounted forms and panels.
void import("./workbench.js");
