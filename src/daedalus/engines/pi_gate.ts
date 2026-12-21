// daedalus's gate for the pi engine (src/daedalus/engines/pi.py). Loaded with `pi -e`.
//
// 1. Registers the agent's own tools: daedalus's loopback MCP bridge, when the engine
//    passes its URL, token and name in DAEDALUS_PI_MCP_*. The token is removed from the
//    environment once read, so the tools pi runs (bash) don't inherit it. (They can still
//    read pi's initial environment from /proc; the token reaches only gated tools.)
// 2. Holds every tool call, built-in or MCP, until daedalus answers. In RPC mode
//    ctx.ui.input() becomes an extension_ui_request on stdout and pi waits, with no
//    timeout, for the matching extension_ui_response. Only the exact answer "allow" lets
//    the call run; "deny: <reason>" blocks it with that reason, and anything else
//    (cancelled, a timeout, an error) blocks it too. Fail closed.
//
// Policy lives in daedalus, not here: this file asks and obeys.

const TITLE = "daedalus-approve";

export default function (pi: any) {
  const url = process.env.DAEDALUS_PI_MCP_URL;
  const token = process.env.DAEDALUS_PI_MCP_TOKEN;
  const name = process.env.DAEDALUS_PI_MCP_NAME;
  delete process.env.DAEDALUS_PI_MCP_TOKEN;
  if (url && token && name) {
    pi.registerMcpServer(name, {
      url,
      headers: { Authorization: `Bearer ${token}` },
      exposure: "direct",
      // The bridge's permission-prompt tool is for Claude Code; never offer it to the model.
      toolExposure: { approve: "hidden" },
      description: "This agent's own tools.",
    });
  }

  pi.on("tool_call", async (event: any, ctx: any) => {
    let answer: unknown;
    try {
      answer = await ctx.ui.input(
        TITLE,
        JSON.stringify({ tool: event.toolName, input: event.input ?? {} }),
      );
    } catch {
      answer = undefined;
    }
    if (answer === "allow") return undefined;
    const reason =
      typeof answer === "string" && answer.startsWith("deny:")
        ? answer.slice(5).trim() || "denied"
        : "denied: no approval came (fail closed)";
    return { block: true, reason };
  });
}
