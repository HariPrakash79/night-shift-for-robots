/**
 * One durable Omega workflow per incident. Each step runs `python -m crew.staged STEP SHIFT`,
 * which does that step of the loop and saves its output under runs/<incident>/. The workflow
 * saves an Omega checkpoint to disk after every step, before the next one starts, so a killed run
 * resumes from the last checkpoint; a step that was in flight is run again, and the Python side
 * skips whatever it had already finished.
 *
 *     node crew/omega/incident_workflow.mjs SHIFT RUN_DIR
 *
 * Environment: OMEGA_CORE (path to @omega/core's dist/index.js), PYTHON_BIN, CREW_STAGED_ARGS
 * (a JSON array of extra arguments for crew.staged).
 */
import { spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(here, "..", "..");
const CORE = process.env.OMEGA_CORE ?? join(process.env.HOME, "omega-examples/packages/core/dist/index.js");
const {
  AgentWorkflowRunner, OmegaRuntime, ProviderRegistry, ToolRegistry,
  defineWorkflow, inputStep, outputStep, tool, toolStep,
} = await import(pathToFileURL(CORE).href);

export const STEPS = ["watch", "analyse", "attempt_1", "attempt_2", "finish"];

function runStep(step, shift) {
  const extra = JSON.parse(process.env.CREW_STAGED_ARGS ?? "[]");
  const args = ["-B", "-m", "crew.staged", step, shift, ...extra];
  return new Promise((resolveStep, reject) => {
    const child = spawn(process.env.PYTHON_BIN ?? "python3", args, { cwd: REPO });
    let out = "";
    let err = "";
    child.stdout.on("data", (chunk) => (out += chunk));
    child.stderr.on("data", (chunk) => (err += chunk));
    child.on("close", (code) => {
      if (code !== 0) return reject(new Error(`crew.staged ${step} exited ${code}: ${err.slice(-400)}`));
      resolveStep(JSON.parse(out.trim().split("\n").pop()));
    });
  });
}

const stepTool = tool({
  name: "crew_step",
  description: "Run one step of the incident loop.",
  inputSchema: { step: "string", shift: "string" },
  execute: ({ step, shift }) => runStep(step, shift),
});

export function incidentWorkflow() {
  const steps = STEPS.map((id) =>
    toolStep(id, "crew_step", {
      arguments: { step: id, shift: "{{input.shift}}" },
      retry: { maxAttempts: 2, backoffMs: 5000 },
    }),
  );
  return defineWorkflow({
    id: "incident-loop",
    name: "Incident loop",
    steps: [inputStep(), ...steps, outputStep("final", { inputFrom: "nodes.finish.content" })],
  }).workflow;
}

const stamp = () => new Date().toISOString();

/** Write each checkpoint to disk before the next step starts (rename keeps the old one safe). */
export function checkpointSaver(dir) {
  const file = join(dir, "omega_checkpoint.json");
  return (event) => {
    if (event.kind !== "workflow.checkpointed") return;
    writeFileSync(`${file}.tmp`, JSON.stringify({ workflowRunId: event.workflowRunId, checkpoint: event.checkpoint }));
    renameSync(`${file}.tmp`, file);
    const { phase, superstep, completedNodeIds, nextNodeIds } = event.checkpoint;
    appendFileSync(join(dir, "omega_events.jsonl"), JSON.stringify({ t: stamp(), phase, superstep, completedNodeIds, nextNodeIds }) + "\n");
  };
}

export async function runIncident(shift, dir) {
  mkdirSync(dir, { recursive: true });
  const done = join(dir, "omega_done.json");
  if (existsSync(done)) return { status: "already finished" };
  const tools = new ToolRegistry();
  tools.register(stepTool);
  const runtime = new OmegaRuntime({ tools, providers: new ProviderRegistry() });
  const runner = new AgentWorkflowRunner({ runtime, agents: [], onEvent: checkpointSaver(dir) });
  const workflow = incidentWorkflow();
  const saved = join(dir, "omega_checkpoint.json");
  const result = existsSync(saved)
    ? await (async () => {
        const { checkpoint } = JSON.parse(readFileSync(saved, "utf8"));
        appendFileSync(join(dir, "omega_events.jsonl"), JSON.stringify({ t: stamp(), resumed_from: checkpoint.superstep }) + "\n");
        return runner.resume(workflow, { input: checkpoint.state.input }, { checkpoint });
      })()
    : await runner.run(workflow, { input: { shift: resolve(shift) } });
  if (result.status === "succeeded") {
    writeFileSync(done, JSON.stringify({ t: stamp(), steps: result.steps.map((s) => s.nodeId) }));
  }
  return result;
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [shift, dir] = process.argv.slice(2);
  const result = await runIncident(shift, dir);
  console.log(`workflow ${result.status}`);
  if (result.status !== "succeeded" && result.status !== "already finished") {
    console.error(JSON.stringify(result.error ?? result.output ?? null));
    process.exit(1);
  }
}
