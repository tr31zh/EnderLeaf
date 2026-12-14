# Switching from Static Addresses to mDNS / zeroconf Node Discovery

A step-by-step guide to replace the static `addons/conf/addresses.json` node
list with automatic LAN discovery of worker nodes, using the Python
`zeroconf` library (mDNS, the OS-native service-discovery protocol built into
Raspberry Pi OS).

> Design reference: [`.github/agents/mdns-zeroconf-expert.md`](../.github/agents/mdns-zeroconf-expert.md).
> Background on the control fabric this builds on:
> [`.github/agents/network-expert.md`](../.github/agents/network-expert.md).

---

## 0. Goals and non-goals

**Goal.** Let the main node (`apps/enderleaf_main.py`, the Flet UI) find the
worker nodes (`apps/enderleaf_node.py`, the Raspberry-Pi robots) on the LAN
without a hand-maintained IP list.

**Non-goals.**

- No authentication on the websocket (out of scope; add a shared secret in TXT
  only as a cheap mitigation — see §9).
- No cross-subnet discovery — mDNS does not cross subnets/VLANs. If you need
  that, use the MQTT/registry alternative described in the design brief.
- No re-architecting of the control protocol — the websocket `ws://<ip>:8765`
  shape, the `SocketMessage`/`SocketData` protocol, and the SFTP transfer stay
  exactly as they are. Discovery only replaces *how the IP list is built*.

---

## 1. Understand what today's code does

The whole "network" is a static list built **at import time** in
[`apps/enderleaf_main.py`](../apps/enderleaf_main.py) (lines ~64–127):

```python
# Read the static config; fall back to {} if missing/unreadable.
try:
    with open("addons/conf/addresses.json") as file:
        addresses = json.load(file)
except:
    addresses = {}

LOCAL_CLIENTS = False
if LOCAL_CLIENTS is True or not addresses:
    NUM_NODES = 4
    NODES = [f"ws://localhost:{p}" for p in [i + 8760 for i in range(NUM_NODES)]]
    MAIN_NODE = True
else:
    NODES = [f"ws://{ip}:8765" for ip in addresses.get("nodes", [socket.gethostbyname(socket.gethostname())])]
    MAIN_NODE = addresses.get("main_node", False)

ID_COLORS = build_color_steps(step_count=len(NODES))
completion_events = {uri: asyncio.Event() for uri in NODES}
...
node_uis = {k: NodeUi(k, id_color=ID_COLORS[i]) for i, k in enumerate(NODES)}
```

`addresses.json` looks like:

```json
{
  "nodes": ["147.100.144.150", "147.100.144.195"],
  "main_node": true
}
```

### The load-bearing constraint

`NODES`, `MAIN_NODE`, `ID_COLORS`, `completion_events`, and `node_uis` are all
built **at module import time** from that list, and several **module-level UI
controls** (the global page, the node grid, ~lines 1339–1355) reference
`node_uis`/`NODES` directly. That means the clean, low-risk path is to keep the
*same snapshot model* — compute a fixed `NODES`/`MAIN_NODE` set **once, at
startup** — and only move *where it comes from* (discovery instead of a JSON
file). A fully live "add/remove a node panel while the app runs" experience is
a much larger refactor (Phase 3, optional).

**Design principle: discovery produces the exact same `ws://<ip>:<port>`
strings and a `MAIN_NODE` boolean, so nothing downstream changes.**

---

## 2. Add the `zeroconf` dependency

`zeroconf` is **not** currently a dependency. Install it through `uv` (per
`AGENTS.md`, regenerate `requirements.txt`, do **not** hand-edit `uv.lock`).

```bash
uv add zeroconf
# On a Raspberry Pi, use the --system-site-packages venv instead:
# pip install zeroconf
```

Then regenerate the requirements file so it stays in sync:

```bash
uv export --no-hashes --format requirements-txt > requirements.txt
```

Verify it imports in the project environment:

```bash
uv run python -c "import zeroconf; print(zeroconf.__version__)"
```

---

## 3. Agree on the service record

Before writing any code, fix the mDNS contract that both sides must share.

| Field | Value | Notes |
| --- | --- | --- |
| **Service type** | `_enderleaf._tcp.local` | One stable type. |
| **Instance name** | `<node_id>._enderleaf._tcp.local` | `node_id` is a **stable** identifier (hostname or a persisted UUID), *not* random — so a node's UI panel/color/event stays stable across reconnects. |
| **Port** | `8765` | The websocket port. |
| **`addresses`** | the node's **routable IPv4** | SFTP/SSH (`NodeUi.ip`) needs the routable IPv4, *not* an IPv6/link-local address mDNS may return. |

**TXT records** (identity/metadata so the main node can render a panel without a
second round trip):

| TXT key | Meaning |
| --- | --- |
| `id` | stable node identifier |
| `role` | `main` or `worker` (drives `MAIN_NODE` selection — §7) |
| `label` | human-readable name shown on the UI (defaults to `id`) |
| `ws_port` | optional override for non-8765 deployments |
| `secret` | **optional** shared secret; cheap mitigation for unauthenticated discovery (§9) |

Put a shared constant for the service type in `src/common/consts.py` so both
sides agree:

```python
# src/common/consts.py
MDNS_SERVICE_TYPE = "_enderleaf._tcp.local"
MDNS_DEFAULT_PORT = 8765
```

---

## 4. Create a `NodeRecord` type

Give both sides and the UI one canonical shape for a discovered node. Create
`src/common/utils_discovery.py` (keeps `src/common/` free of
`enderscope`/`enderleaf`/`enderprocess` imports, per `AGENTS.md`):

```python
"""Discovery helpers for finding EnderLeaf worker nodes on the LAN."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class NodeRecord:
    """A discovered EnderLeaf node.

    Attributes:
        id (str): Stable node identifier (also the mDNS instance name).
        ip (str): Routable IPv4 address used for the websocket and SFTP.
        ws_port (int): Websocket port. Defaults to 8765.
        role (str): "main" or "worker". Defaults to "worker".
        label (str): Human-readable name for the UI. Defaults to the id.
    """

    id: str
    ip: str
    ws_port: int = 8765
    role: str = "worker"
    label: str = ""

    @property
    def ws_uri(self) -> str:
        """The websocket URI this record feeds into the existing pipeline."""
        return f"ws://{self.ip}:{self.ws_port}"

    @property
    def display(self) -> str:
        """The name shown in the UI, falling back to the stable id."""
        return self.label or self.id
```

---

## 5. Phase 1 — Advertise from the node side

Modify `apps/enderleaf_node.py` so each node registers its mDNS service and
unregisters it on shutdown.

### 5.1 Resolve a stable node id / label / role

The node needs persistent identity. Read it from a small per-node config
(create `addons/conf/node.conf.json`, git-ignored like `addresses.json`):

```json
{
  "id": "pi-1",
  "label": "EnderLeaf #1",
  "role": "worker"
}
```

Load it with a fallback to the hostname so the node still runs with no config:

```python
# apps/enderleaf_node.py
import json
from pathlib import Path

def load_node_identity() -> tuple[str, str, str]:
    """Return the node's (id, label, role), falling back to the hostname.

    Returns:
        tuple: The (id, label, role) triple for this node.
    """
    conf = Path(__file__).resolve().parent.parent.joinpath("addons", "conf", "node.conf.json")
    data = {}
    if conf.is_file():
        try:
            data = json.loads(conf.read_text())
        except json.JSONDecodeError:
            data = {}
    node_id = data.get("id") or socket.gethostname()
    return node_id, data.get("label", node_id), data.get("role", "worker")
```

### 5.2 Get the routable IPv4

mDNS may hand back IPv6/link-local, but SFTP needs the routable IPv4:

```python
def get_local_ipv4() -> str:
    """Return this host's routable IPv4 address.

    Returns:
        str: The primary non-loopback IPv4 address of this host.
    """
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    finally:
        s.close()
```

### 5.3 Register the service in `main()`

Add the `zeroconf` imports at the top, and register/close in `main()`:

```python
from zeroconf import Zeroconf, ServiceInfo
from src.common.consts import MDNS_SERVICE_TYPE, MDNS_DEFAULT_PORT

# in apps/enderleaf_node.py, module scope or top of main():
node_id, node_label, node_role = load_node_identity()
zconf = Zeroconf()
service_info = ServiceInfo(
    type=MDNS_SERVICE_TYPE,
    name=f"{node_id}.{MDNS_SERVICE_TYPE}",
    addresses=[socket.inet_aton(get_local_ipv4())],
    port=MDNS_DEFAULT_PORT,
    properties={
        "id": node_id,
        "role": node_role,
        "label": node_label,
    },
)
zconf.register_service(service_info)
```

Then update `main()` to keep the service alive for the whole run and close it on
SIGINT. Register **after** `controller.start()` and pass the IPv4 explicitly:

```python
async def main():
    """Start the controller, advertise via mDNS, and serve the websocket.

    Args:
        None
    """
    port = int(sys.argv[1]) if len(sys.argv) > 1 else MDNS_DEFAULT_PORT
    host = "0.0.0.0"
    await controller.start()
    async with serve(handler, host, port, max_size=None):
        print(
            f"Node '{node_id}' ({node_role}) running on "
            f"{get_local_ipv4()}:{port} (hostname {socket.gethostname()})",
            flush=True,
        )
        await asyncio.Future()
```

Register the SIGINT handler to also close `zconf` next to `controller.close()`:

```python
def sigint_handler(sig, frame):
    """Handle SIGINT: stop the controller and deregister the mDNS service.

    Args:
        sig (int): The signal number that triggered the handler.
        frame (frame | None): The current stack frame.
    """
    print("\nStopping node")
    controller.close()
    zconf.unregister_service(service_info)
    zconf.close()
    print("Node stopped and mDNS service deregistered")
    sys.exit(0)
```

**Verify on a Pi:**

```bash
# On the node (or any host on the LAN that has avahi/nslookup):
avahi-browse -t _enderleaf._tcp
# Expected: a row for <node_id>._enderleaf._tcp.local on the node's IP:8765.
```

---

## 6. Phase 2 — Discover from the main side (drop-in, keeps current structure)

This is the safe path: it computes a **fixed** `NODES`/`MAIN_NODE` snapshot at
startup (exactly the model the code already uses), just sourced from mDNS
instead of `addresses.json`. Because `node_uis` and the module-level UI still
build from that fixed list, **no downstream code changes**.

### 6.1 Add a discovery function to `src/common/utils_discovery.py`

Use `ServiceBrowser` (a background browser) drained with a short sync wait so it
works in the main node's synchronous import-time context:

```python
import time
from zeroconf import ServiceBrowser, ServiceInfo, Zeroconf


def discover_nodes(timeout: float = 5.0) -> list["NodeRecord"]:
    """Discover EnderLeaf nodes on the LAN via mDNS.

    Runs a background ServiceBrowser and collects ServiceInfo records for
    `timeout` seconds, then returns them as NodeRecords.

    Args:
        timeout (float, optional): Seconds to listen for records. Defaults to 5.

    Returns:
        list[NodeRecord]: The discovered nodes.
    """
    zconf = Zeroconf()
    found: dict[str, NodeRecord] = {}
    try:
        def on_add(info: ServiceInfo):
            """Record a newly announced service."""
            record = _info_to_record(info)
            if record is not None:
                found[record.id] = record

        ServiceBrowser(zconf, MDNS_SERVICE_TYPE, handlers=[on_add])
        deadline = time.time() + timeout
        while time.time() < deadline and not found:
            time.sleep(0.2)
    finally:
        zconf.close()
    return list(found.values())


def _info_to_record(info: ServiceInfo) -> "NodeRecord | None":
    """Convert a zeroconf ServiceInfo into a NodeRecord.

    Args:
        info (ServiceInfo): The mDNS record to convert.

    Returns:
        NodeRecord | None: The node record, or None when no routable IPv4 exists.
    """
    from zeroconf import IPVersion
    # Prefer the routable IPv4; skip records with only IPv6/link-local.
    ip = next(
        (
            ip6.ipv4
            for ip6 in info.addresses_by_version(IPVersion.IPv4)
            if ip6.is_global or ip6.is_link_local is False
        ),
        None,
    )
    if ip is None:
        return None
    props = {k: v.decode() for k, v in info.properties.items()}
    node_id = info.name[: -len(MDNS_SERVICE_TYPE) - 1] or props.get("id", "unknown")
    return NodeRecord(
        id=props.get("id", node_id),
        ip=ip,
        ws_port=int(props.get("ws_port", MDNS_DEFAULT_PORT)),
        role=props.get("role", "worker"),
        label=props.get("label", ""),
    )
```

### 6.2 Wire discovery into the node-config block

In `apps/enderleaf_main.py`, keep the existing config and `LOCAL_CLIENTS` paths,
and **add discovery as an additional source that merges in**. The `addresses.json`
config wins on any conflict, so existing deployments are unaffected:

```python
from src.common.utils_discovery import discover_nodes, NodeRecord
from src.common.consts import MDNS_DEFAULT_PORT

LOCAL_CLIENTS = False
if LOCAL_CLIENTS is True or not addresses:
    # Local/development mode: localhost nodes, this UI is the main node.
    NUM_NODES = 4
    NODES = [f"ws://localhost:{p}" for p in [i + 8760 for i in range(NUM_NODES)]]
    MAIN_NODE = True
else:
    # 1) Start from the static config (existing deployments keep working).
    configured = set(addresses.get("nodes", []))
    main_node = addresses.get("main_node", False)

    # 2) Discover additional nodes on the LAN via mDNS.
    records = discover_nodes(timeout=5.0)

    # 3) Merge: config wins on IP conflict; discovery fills in the rest.
    merged = {ip: rec for ip in configured for rec in [None] if ip}
    ip_to_record = {rec.ip: rec for rec in records}
    for ip in configured:
        ip_to_record.setdefault(ip, NodeRecord(id=ip, ip=ip))
    NODES = [rec.ws_uri for rec in ip_to_record.values()]

    # 4) Decide the main node: config flag, else a discovered role="main".
    if main_node is False:
        main_node = any(rec.role == "main" for rec in records)
    MAIN_NODE = main_node
```

> Tip: prefer keying the merge on a **stable `id`** rather than IP so a node that
> got a new DHCP IP still maps to the same panel/color. The IP-keyed version
> above is the minimal change; keying by `id` is a one-line refinement.

### 6.3 Keep the fallbacks intact

- **`addresses.json` still works** — it's read first and wins conflicts.
- **`LOCAL_CLIENTS` / `launch_demo_nodes.py` still work** — the dev path is
  untouched.
- If **no nodes are found and no config exists**, the loop logs "no nodes found"
  and the UI starts empty rather than crashing:

```python
if not NODES and not addresses:
    log(level=LogLevel.WARNING, message="No nodes discovered via mDNS and no addresses configured")
```

### 6.4 Verify end-to-end (no hardware)

1. Launch two demo nodes locally — note they advertise on loopback, so point the
   test at a real Pi, or temporarily register a localhost service in the demo
   node's `main()`.
2. On the main host: `uv run flet run apps/enderleaf_main.py` and confirm the
   discovered node's panel appears.
3. Cross-check: the panel's IP must match what SFTP connects to (`NodeUi.ip`).
4. Restart a node and confirm its panel reappears within the discovery window.

---

## 7. Main-node selection

Today `main_node` is a per-install boolean in `addresses.json`. With discovery,
choose one of:

- **Option A (recommended, simple):** keep a local `main_node` flag per host in
  its config; discovery only supplies the `NODES` list. §6.2 already does this.
- **Option B (fully dynamic):** every node advertises `role`, and the host sets
  `MAIN_NODE = True` only when *its own* advertised `role == "main"`:

```python
own_role = load_node_identity()[2]  # reuse the node-side loader
MAIN_NODE = own_role == "main"
```

Decide before wiring UI behavior, because `MAIN_NODE` gates the file-transfer
tasks in `main(page)` (`if MAIN_NODE is True: ... transfer_files`).

---

## 8. Phase 3 (optional) — Live add/remove of node panels

Today's UI builds `node_uis` and the module-level node grid at **import time**
from a fixed `NODES`. To add/remove panels while the app runs:

1. Replace the import-time snapshot with a **`ServiceBrowser` that runs as a
   Flet background task** (`page.run_task`), calling `page.update()` on each
   add/remove.
2. Refactor `node_uis`, `completion_events`, `ID_COLORS`, and the node grid
   (the `ft.Row`/grid near lines 1339–1355) from fixed module-level constants
   into **mutable, rebuildable structures** so a browser callback can add a
   `NodeUi` + event and re-render the row.
3. Key everything on the **stable `id`** so a reconnect keeps the panel;
   recompute `ID_COLORS` only when the *set of ids* changes.
4. Use the browser's `on_remove` (mDNS cache expiry) to drop dead-node panels
   automatically.

This is a substantial refactor of the UI layer. **Do Phase 1–2 first**; Phase 3
is a separate, larger effort.

---

## 9. Security note

The websocket has **no authentication** and SFTP uses a shared `ender` user +
`~/.ssh/id_ed25519`. mDNS discovery makes every node's IP/role/label visible to
any host on the LAN. As a cheap mitigation, add a `secret` TXT field and have the
main node reject records whose `secret` does not match a locally configured value:

```python
if props.get("secret") != os.environ.get("ENDERLEAF_SECRET"):
    return None  # drop unauthenticated node
```

Full websocket auth is out of scope for discovery but is the right next step
before exposing this on an untrusted network.

---

## 10. Rollout checklist

- [ ] `uv add zeroconf` + `uv export ... > requirements.txt` (§2).
- [ ] `MDNS_SERVICE_TYPE`/`MDNS_DEFAULT_PORT` constants in `src/common/consts.py` (§3).
- [ ] `NodeRecord` + `discover_nodes` in `src/common/utils_discovery.py` (§4, §6.1).
- [ ] Node advertises + deregisters on SIGINT; `node.conf.json` for identity (§5).
- [ ] Main node merges discovered + configured nodes, config wins (§6.2, §6.3).
- [ ] Main-node selection decision chosen (§7).
- [ ] Verified on a Pi via `avahi-browse` and end-to-end via the UI (§5, §6.4).
- [ ] `addresses.json` and `LOCAL_CLIENTS` fallbacks still work (§6.3).
- [ ] Optional `secret` TXT field added (§9).
- [ ] Live-panel update (Phase 3) planned as a separate effort (§8).

---

## 11. Rollback

Discovery is **additive**. To roll back: revert the `apps/enderleaf_main.py`
config block to the original `addresses.json`-only version, and (optionally)
leave the node-side advertising in place — an unregistered service is harmless
and ignored by anything that no longer browses. Keep `addresses.json` populated
throughout so a rollback is a one-block revert, not a data migration.
