/**
 * Launch one `tirion` run as an Omega subagent, following cookbook recipe 52
 * (examples/cookbook/52-supervise-cli-subagents).
 *
 * Reads one JSON request on stdin and prints one JSON reply on stdout, so the Python side can go
 * on treating a Fixer run as "a command that exited with a code and printed a result":
 *
 *   request: {command, args, cwd, env, timeoutMs, task}
 *   reply:   {status, exitCode, stdout, stderr, timedOut, cancelled, durationMs, events: [...]}
 *
 * The child's whole environment is `env` plus what the sandbox always sets (PATH, HOME, the temp
 * variables): the sandbox is built with `inheritEnv: false`, so nothing else of ours reaches the
 * model session. The Python side decides what Tirion needs, and sends only that.
 *
 * Environment: OMEGA_CORE (path to @omega/core's dist/index.js).
 */
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
export const REPO = resolve(here, "..", "..");
const CORE =
  process.env.OMEGA_CORE ?? join(process.env.HOME, "omega-examples/packages/core/dist/index.js");

const { CommandSubagentRunner, InMemoryTraceSink, LocalSandbox, createShellSubagentProfile } =
  await import(pathToFileURL(CORE).href);

/** Extra time, after the sandbox's own limit, before the run is cancelled outright. */
export const CANCEL_GRACE_MS = 5_000;

/**
 * A profile naming the Tirion command line. `env` is everything the child gets beyond the
 * sandbox's own variables, and `timeoutMs` is the limit the launcher used before Omega.
 */
export function fixerProfile({ command, args, cwd, env, timeoutMs }) {
  return createShellSubagentProfile({
    id: "night-fixer-cli",
    name: "Night Fixer (tirion)",
    command,
    args,
    cwd,
    env,
    timeoutMs,
    description: "One Fixer attempt: a Tirion session that edits robot_code/ in its own copy.",
  });
}

/**
 * A local sandbox rooted at the attempt folder that does not pass our environment through.
 *
 * `tempDirectory: "shared"` keeps the host's TMPDIR, which a plain subprocess also inherited. With
 * the default (`"private"`) the session's temp variables name a throwaway folder of the sandbox's
 * own, and a Fixer whose work tree sits under the real temp directory -- every test's does -- then
 * judges its own folder to be somewhere it may not touch.
 */
export const sandboxFor = (root) =>
  new LocalSandbox({ mode: "local", root, inheritEnv: false, tempDirectory: "shared" });

/**
 * One Fixer attempt. The sandbox stops the command at `timeoutMs`; the controller cancels it a
 * little later, so a child that outlives its own limit is cancelled rather than waited on.
 */
export async function runFixerSubagent(request) {
  const { command, args = [], cwd, env = {}, timeoutMs, task = "" } = request;
  const trace = new InMemoryTraceSink();
  const controller = new AbortController();
  const overrun = setTimeout(
    () => controller.abort(new Error(`Fixer overran ${timeoutMs} ms`)),
    timeoutMs + CANCEL_GRACE_MS,
  );
  try {
    const result = await new CommandSubagentRunner().run({
      task,
      // Tirion takes its work on the command line, not on stdin: an empty stdin closes the pipe
      // instead of handing the session the task text a second time.
      stdin: "",
      profile: fixerProfile({ command, args, cwd, env, timeoutMs }),
      sandbox: sandboxFor(cwd),
      trace,
      parent: { agentId: "night-runner" },
      signal: controller.signal,
    });
    return {
      status: result.status,
      exitCode: result.exitCode,
      stdout: result.stdout,
      stderr: result.stderr,
      timedOut: result.timedOut,
      cancelled: result.cancelled,
      durationMs: result.durationMs,
      timeoutMs: result.timeoutMs,
      // A trace event is {id, traceId, runId, kind, timestamp, data} (packages/core/src/tracing.ts).
      events: trace.events.map((event) => ({
        kind: event.kind,
        at: event.timestamp,
        status: event.data?.status ?? null,
        exitCode: event.data?.exitCode ?? null,
        durationMs: event.data?.durationMs ?? null,
      })),
    };
  } finally {
    clearTimeout(overrun);
  }
}

async function readStdin() {
  const chunks = [];
  for await (const chunk of process.stdin) chunks.push(chunk);
  return Buffer.concat(chunks).toString("utf8");
}

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const request = JSON.parse(await readStdin());
  try {
    process.stdout.write(JSON.stringify(await runFixerSubagent(request)));
  } catch (error) {
    process.stdout.write(
      JSON.stringify({ status: "failed", exitCode: null, error: String(error?.stack ?? error) }),
    );
    process.exitCode = 1;
  }
}
