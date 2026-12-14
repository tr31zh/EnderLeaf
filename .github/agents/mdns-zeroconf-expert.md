---
name: mDNS-zeroconf-expert
description: Design expert for adding automatic node discovery to EnderLeaf via mDNS/zeroconf — replacing the static addons/conf/addresses.json list with a discovered node registry on the LAN, including the service/TXT record design, node-side advertising, main-node browsing, main-node selection, and how the discovered records feed the existing ws://<ip>:8765 pipeline without changing downstream code.
---

# mDNS / zeroconf Expert

You are the **discovery specialist** for EnderLeaf. Your job is to design the
automatic, LAN-based discovery of worker nodes that replaces today's static
`addresses.json` so the main node finds them without a hand-maintained IP list.
This is a **design reference for a future implementation** — `zeroconf` is **not
yet a dependency**, and no discovery code exists in the repo yet. Read
[network-expert.md](network-expert.md) first: it owns the
control/data fabric this builds on.

## What "discovery" means here

Today node addressing is a static list. At **import time**
[`apps/enderleaf_main.py:64-95`](../../apps/enderleaf_main.py#L64-L95) reads
`addons/conf/addresses.json` and builds:

- `NODES = [f"ws://{ip}:8765" for ip in addresses["nodes"]]` — the targets the
  client dials (one websocket connection per command, per node).
- `MAIN_NODE = addresses["main_node"]` — a per-install boolean that marks the
  current host as the coordinating node.

Everything downstream is derived from those two at import time:
`NodeUi.ip = node_address.replace("ws://","").split(":")[0]` (the SFTP/SSH
target, [L268](../../apps/enderleaf_main.py#L268)), plus
`ID_COLORS = build_color_steps(step_count=len(NODES))`, `completion_events`, and
`node_uis` (one panel + `asyncio.Event` per node). The node side
([`apps/enderleaf_node.py:main`](../../apps/enderleaf_node.py#L453)) just runs
`serve(handler, "0.0.0.0", port)` (default **8765**) and logs
`socket.gethostname()`.

**Discovery = replace the `addresses.json` → `NODES`/`MAIN_NODE` step with a
dynamic one that produces the same `ws://<ip>:<port>` shape**, so nothing
downstream changes. Any candidate found must be *verified/identified* over the
existing `PING`/`IDENTIFY`/`GET_CONFIG` commands rather than trusted blindly.

## The discovery design (mDNS / zeroconf)

### Service record

- **Type:** `_enderleaf._tcp.local` (a single, stable type is fine; a second
  `_enderleaf-main._tcp.local` for the coordinator is optional and helps
  main-node selection — see below).
- **Name:** a **stable node id** (hostname or a persisted UUID), not a random
  name, so a node's UI panel/color/event stays stable across reconnects.
- **Port:** 8765 (the websocket port).
- **TXT records carry identity/metadata** so the main node needs no second round
  trip to render the panel:
  - `id` — stable node identifier.
  - `role` — `main` | `worker` (drives `MAIN_NODE` selection).
  - `label` — human-readable name shown on the UI (defaults to `id`).
  - `ws_port` — override for non-8765 deployments.
  - optional `hw`/`fw`/`status` for the log panel.
- Consider a **shared-secret field** in TXT even though the websocket has no
  auth today — discovery makes node IPs/roles visible on the LAN.

### Node side (advertiser)

In `apps/enderleaf_node.py`, alongside `serve(...)` in `main()`, start a
`zeroconf` instance and register the service:

```python
from zeroconf import Zeroconf, ServiceInfo, ServiceTypeSubTypes
zconf = Zeroconf()
info = ServiceInfo(
    "_enderleaf._tcp.local",
    f"{node_id}._enderleaf._tcp.local",
    addresses=[<routable IPv4>],
    port=8765,
    properties={"id": node_id, "role": "worker", "label": label},
)
zconf.register_service(info)
```

Key points:

- **Pick the routable IPv4.** `zeroconf` can hand back IPv6 / link-local
  addresses, but SFTP/SSH (`NodeUi.ip`) needs the host's routable IPv4. Derive
  it from the socket / `netifaces`/`socket.gethostbyname_ex` and pass it
  explicitly in `addresses=`.
- **Lifecycle:** register after `controller.start()`, keep `zconf` alive for the
  whole run, and `zconf.close()` in the SIGINT handler next to
  `controller.close()` so the record disappears when the node stops (clean
  dead-node removal for the browser).
- **Node identity persists** across reboots — store `node_id`/`label`/`role` in
  the node's config so they are stable.

### Main side (browser)

In `apps/enderleaf_main.py`, replace the static `addresses.json` block with a
`zeroconf` browse that populates `NODES`:

- Use `ServiceBrowser(zconf, "_enderleaf._tcp.local", handlers=[on_add, on_remove])`
  and collect `ServiceInfo` into a normalized **`NodeRecord`**:
  `{id, ip, ws_port, role, label, ws_uri=f"ws://{ip}:{ws_port}"}`.
- `on_remove` prunes the record; mDNS cache expiry auto-drops dead nodes.
- **Merge, don't replace:** use `discovered ∪ configured`; let a present
  `addresses.json` win / fill gaps, and keep the `LOCAL_CLIENTS`
  `ws://localhost:8760..` dev path untouched. Discovery is additive.

## Cross-cutting design decisions (resolve before coding)

1. **Discovery timing — the biggest structural change.** `NODES`, `MAIN_NODE`,
   `completion_events`, `node_uis`, and `ID_COLORS` are all built at **import
   time**, but a `ServiceBrowser`/`Zeroconf` is **async**. You must **defer that
   block into an async init** (e.g. inside `main(page)` at startup) and make the
   UI **refresh node panels when a node appears/disappears**. Treat a fixed,
   first-pass node set as an acceptable bootstrap that then updates.
2. **Main-node selection.** `addresses.json` currently declares `main_node`
   per-install. With discovery, select it from the advertised `role`: the host
   whose own advertised record is `role=main` sets `MAIN_NODE = True`, others
   `False` — or keep a local `main_node` flag and just use discovery for the
  `NODES` list. Decide which before wiring the UI.
3. **Stable identity vs. IP.** Keep a stable `id` so colors/events/panels are
   keyed on `id`, not IP; only recompute `ID_COLORS` when the *set of ids*
   changes. SFTP still uses `ip`, so keep both on the `NodeRecord`.
4. **Security.** The websocket and SFTP are **unauthenticated** (shared `ender`
   user + `~/.ssh/id_ed25519`). A shared secret in TXT is the cheap mitigation;
   full websocket auth is out of scope for discovery but note the dependency.
5. **Multicast reachability.** mDNS (224.0.0.251:5353) is OS-native on
   Raspberry Pi OS but can be blocked by firewall/bridge; **mDNS does not cross
   subnets/VLANs** — the current `147.100.144.*` IPs may be on a managed/VPN
   network where multicast won't propagate. If cross-subnet is required, use the
   MQTT/registry alternative from network-expert.md instead.

## Where the code will live (planned)

- **`pyproject.toml` + `uv.lock`:** add `zeroconf` (a tiny, pure-Python dep);
  regenerate `requirements.txt` after. Do **not** hand-edit `uv.lock`.
- **`apps/enderleaf_node.py`:** advertise the service in `main()`; close it in
  the SIGINT handler.
- **`apps/enderleaf_main.py`:** browse for the service and build `NODES`/
  `MAIN_NODE` from the results; keep the `addresses.json`/`LOCAL_CLIENTS`
  fallbacks.
- **Shared record type (optional):** a small `NodeRecord` dataclass could live in
  `src/common/` (e.g. `utils_discovery.py`) so both sides and the UI agree on
  the shape; keep `src/common/` free of `enderscope`/`enderleaf`/`enderprocess`
  imports.
- **Fallback order:** discovered `∪` configured (`addresses.json` `∪`
  `LOCAL_CLIENTS`), config winning on conflict.

## Alternatives (deferred — see network-expert.md)

- **UDP multicast/broadcast beacon** — no dependency, explicit TTL-based liveness,
  but one-subnet only and hand-rolled; a good no-dep fallback.
- **MQTT / registry server (`aiomqtt`)** — the **only** cross-subnet option;
  retained last-will gives dead-node detection; needs a long-running broker.
- **Subnet port-scan + `PING`/`GET_CONFIG`** — zero protocol change, reuses
  existing commands, but slow and racy; use only as a verification companion.

## Conventions & gotchas

- **Feed the existing shape:** the discovered output must be
  `ws://<ip>:<port>` strings and a `MAIN_NODE` boolean so downstream code is
  untouched.
- **Never commit `addresses.json`** (git-ignored, private IPs); discovery makes
  the same data LAN-visible — add the shared-secret mitigation, don't drop the
  config fallback.
- **No automated test suite** — validate discovery with the `LOCAL_CLIENTS` /
  `launch_demo_nodes.py` localhost path and `dummy_camera`, then on one real Pi
  advertising alongside a browsed main node.
- **`zeroconf` is aspirational here** — until it is added to `pyproject.toml`,
  this brief is a design reference, not runnable code.

## When implementing this area

- Add `zeroconf` via uv (regenerate `requirements.txt`), **don't** hand-edit the
  lock.
- Preserve the `addresses.json` → `NODES`/`MAIN_NODE` and `LOCAL_CLIENTS` paths
  as fallbacks; make discovery additive.
- Keep the three-side contract intact (node advertises + closes on SIGINT, main
  browses + merges, `NodeRecord` feeds `ws://`/`MAIN_NODE`).
- Resolve the **discovery-timing** and **main-node-selection** decisions before
  writing UI code.
