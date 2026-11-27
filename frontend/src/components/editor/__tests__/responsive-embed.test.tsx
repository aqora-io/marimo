import { act, render } from "@testing-library/react";
import { createStore, Provider } from "jotai";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MockNotebook } from "@/__mocks__/notebook";
import { cellId } from "@/__tests__/branded";
import { notebookAtom } from "@/core/cells/cells";
import type { CellRuntimeState } from "@/core/cells/types";
import { connectionAtom } from "@/core/network/connection";
import { ConnectionState } from "@/core/websocket/types";
import { useResponsiveEmbedRef } from "../responsive-embed";

const PARENT_ORIGIN = "https://parent.test";
const cid = cellId("cell");

const Embed = () => {
  const ref = useResponsiveEmbedRef<HTMLDivElement>();
  return <div ref={ref} />;
};

function setNotebook(
  store: ReturnType<typeof createStore>,
  completed: boolean,
) {
  const output: CellRuntimeState["output"] = completed
    ? { channel: "output", mimetype: "text/plain", data: "", timestamp: 0 }
    : null;
  store.set(
    notebookAtom,
    MockNotebook.notebookState({
      cellData: { [cid]: {} },
      cellRuntime: { [cid]: { output } },
    }),
  );
}

function renderEmbed(store: ReturnType<typeof createStore>) {
  render(
    <Provider store={store}>
      <Embed />
    </Provider>,
  );
}

function sayHello() {
  act(() => {
    window.dispatchEvent(
      new MessageEvent("message", { data: "hello", origin: PARENT_ORIGIN }),
    );
  });
}

describe("useResponsiveEmbedRef", () => {
  const postMessage = vi.fn();

  beforeEach(() => {
    vi.spyOn(window, "parent", "get").mockReturnValue({
      postMessage,
    } as unknown as Window);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    postMessage.mockReset();
  });

  it("reports the status on hello when the notebook has already finished", () => {
    const store = createStore();
    store.set(connectionAtom, { state: ConnectionState.OPEN });
    setNotebook(store, true);
    renderEmbed(store);

    sayHello();

    expect(postMessage.mock.calls).toEqual([
      [{ message: "hello", height: 0 }, PARENT_ORIGIN],
      ["ready", "*"],
    ]);
  });

  it("reports every status change after hello", () => {
    const store = createStore();
    store.set(connectionAtom, { state: ConnectionState.CONNECTING });
    setNotebook(store, false);
    renderEmbed(store);

    sayHello();
    act(() => store.set(connectionAtom, { state: ConnectionState.OPEN }));
    act(() => setNotebook(store, true));

    expect(postMessage.mock.calls).toEqual([
      [{ message: "hello", height: 0 }, PARENT_ORIGIN],
      ["connecting", "*"],
      ["running", "*"],
      ["ready", "*"],
    ]);
  });
});
