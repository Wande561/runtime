import { describe, expect, it } from "vitest";
import {
  createAgentRuntime,
  createScriptedModelAdapter,
  type RunEvent,
  type ToolDefinition,
} from "../src/index.js";

function createToolModel() {
  return createScriptedModelAdapter([
    { toolCalls: [{ callId: "c1", name: "work", arguments: {} }] },
    { content: "done" },
  ]);
}

function createTool(overrides: Partial<ToolDefinition>): ToolDefinition {
  return {
    name: "work",
    description: "Perform work",
    inputSchema: { type: "object", properties: {} },
    execute: async () => "ok",
    ...overrides,
  };
}

describe("tool cancellation and timeout", () => {
  it("does not retry when cancelled during the retry delay", async () => {
    const controller = new AbortController();
    let calls = 0;
    const tool = createTool({
      retry: { maxAttempts: 3, baseDelayMs: 100 },
      execute: async () => {
        calls += 1;
        throw new Error("temporary failure");
      },
    });
    const result = await createAgentRuntime({ model: createToolModel() }).run(
      { id: "agent", instructions: "Test", model: { model: "scripted" }, tools: [tool] },
      { prompt: "go" },
      {
        signal: controller.signal,
        onEvent: (event) => {
          if (event.type === "tool.retried") controller.abort("cancelled");
        },
      },
    );
    expect(result.status).toBe("Cancelled");
    expect(calls).toBe(1);
  });

  it("stops retrying after the tool timeout, even if the tool ignores cancellation", async () => {
    const events: RunEvent[] = [];
    const signals: AbortSignal[] = [];
    const tool = createTool({
      timeoutMs: 10,
      retry: { maxAttempts: 3, baseDelayMs: 1 },
      execute: async (_, context) => {
        signals.push(context.signal);
        return await new Promise<never>(() => {});
      },
    });
    const model = createToolModel();
    const result = await createAgentRuntime({ model }).run(
      { id: "agent", instructions: "Test", model: { model: "scripted" }, tools: [tool] },
      { prompt: "go" },
      { onEvent: (event) => events.push(event) },
    );
    expect(result.status).toBe("Completed");
    expect(signals).toHaveLength(1);
    expect(signals[0]?.aborted).toBe(true);
    expect(events.filter((event) => event.type === "tool.timed_out")).toHaveLength(1);
    expect(events.filter((event) => event.type === "tool.retried")).toHaveLength(0);
    expect(model.calls[1]?.messages).toContainEqual(
      expect.objectContaining({ role: "tool", isError: true, content: { error: "Tool timed out after 10ms" } }),
    );
  });

  it("counts retry delays toward the tool timeout", async () => {
    let calls = 0;
    const events: RunEvent[] = [];
    const tool = createTool({
      timeoutMs: 10,
      retry: { maxAttempts: 3, baseDelayMs: 100 },
      execute: async () => {
        calls += 1;
        throw new Error("temporary failure");
      },
    });
    const result = await createAgentRuntime({ model: createToolModel() }).run(
      { id: "agent", instructions: "Test", model: { model: "scripted" }, tools: [tool] },
      { prompt: "go" },
      { onEvent: (event) => events.push(event) },
    );
    expect(result.status).toBe("Completed");
    expect(calls).toBe(1);
    expect(events.filter((event) => event.type === "tool.timed_out")).toHaveLength(1);
  });

  it("still retries ordinary failures before the timeout", async () => {
    const keys: Array<string | undefined> = [];
    const tool = createTool({
      timeoutMs: 1000,
      retry: { maxAttempts: 2, baseDelayMs: 1 },
      execute: async (_, context) => {
        keys.push(context.idempotencyKey);
        if (keys.length === 1) throw new Error("temporary failure");
        return "recovered";
      },
    });
    const model = createToolModel();
    const result = await createAgentRuntime({ model }).run(
      { id: "agent", instructions: "Test", model: { model: "scripted" }, tools: [tool] },
      { prompt: "go" },
    );
    expect(result.status).toBe("Completed");
    expect(keys).toHaveLength(2);
    expect(keys[0]).toBeTruthy();
    expect(keys[1]).toBe(keys[0]);
    expect(model.calls[1]?.messages).toContainEqual(
      expect.objectContaining({ role: "tool", isError: false, content: "recovered" }),
    );
  });

  it("cancels an active tool even when it ignores the signal", async () => {
    const controller = new AbortController();
    let calls = 0;
    const tool = createTool({
      execute: async () => {
        calls += 1;
        controller.abort("cancelled");
        return await new Promise<never>(() => {});
      },
    });
    const result = await createAgentRuntime({ model: createToolModel() }).run(
      { id: "agent", instructions: "Test", model: { model: "scripted" }, tools: [tool] },
      { prompt: "go" },
      { signal: controller.signal },
    );
    expect(result.status).toBe("Cancelled");
    expect(calls).toBe(1);
  });
});
