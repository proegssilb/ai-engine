# Placement guarantees

What the placement UI promises, and how each promise is held and checked. This
is a reference for people changing the engine; the UI shows only the outcome.

| Promise | Held by | Checked by |
|---|---|---|
| A weight is where the plan says | The plan compiled to llama.cpp settings | Verifier, after every load (`crates/llama/src/verify.rs`) |
| The RAM tier stays in RAM | OS backstop, plus a driver feature when present | RAM tier status (`crates/worker/src/ram_tier.rs`) |
| The disk tier is a performance floor, not a hold | Nothing: it is the mapped file | Residency (`mincore`) |
| A model's host side is on its socket | CPU affinity, memory policy, strict `mbind` | NUMA report (`crates/worker/src/numa.rs`) |

Each check runs in the worker and reaches the UI in the worker's status.

## Weights are where they were planned

llama.cpp's own log misreports placement (decision D4), so it isn't read. After
loading, the worker evaluates a short batch in a separate context with a
scheduler callback. For every weight a node reads, it records the buffer and
address, and classifies it: inside the model file's mapping (disk tier), inside
one of our pinned allocations (RAM tier), in a GPU buffer (that GPU), or
elsewhere by buffer name. Run-time copies that the scheduler makes (op offload)
are attributed to the weight they copy. The result is compared with the plan;
`misplaced` counts the differences and the UI shows it. A mismatch is a bug.

## The RAM tier stays in RAM

Two layers. The OS-level one is the guarantee: no swap on the machine, the
buffer `mlock`ed, swap forbidden for the worker's cgroup (`memory.swap.max = 0`,
which the daemon arranges through a systemd user scope when it can), or
reserved huge pages (never swapped). Driver features (CUDA host registration)
are used for speed and also keep pages in RAM, but are listed separately and
don't count as the guarantee. When no OS-level hold works, the status says so
and gives the fix for how the engine is running (service, user session,
container, shell). Resident and swapped bytes are measured from `smaps`.

## The disk tier is a performance floor

Weights on the disk tier stay in the memory-mapped model file. The kernel may
drop them from RAM and read them again. Nothing holds them. What is promised is
only that they are never forced out: the status reports how many bytes are in
RAM right now (`mincore`), so a user can see what the tier costs.

## The host socket

On a machine with several sockets (NUMA nodes), a model's **host side** runs on
one socket: its RAM-tier memory, its CPU threads, and host-side allocations
(KV cache and compute buffers on the host). The page cache, including the disk
tier's cached pages, is the kernel's and isn't part of this: it is reported
per socket, never placed. RAM-tier weights are never read from the mapped
file after load (the address check above confirms it), so where the file's
cached pages sit doesn't affect them. The UI's
"RAM 0" and "CPU 0" boxes depend on this being true. llama.cpp doesn't
partition CPU work by node, so a model is never split across sockets.

### Choosing the node

`host_node` on the intent (carried into the plan; absent in older saved
intents, which still load) is the user's choice. When it is unset, the worker
picks:

1. the node of the GPU holding the most of the model's layers (lowest GPU index
   on a tie). With no layer on a GPU, the GPU holding the most of the other
   tensors, e.g. the experts. With nothing on a GPU, a llama.cpp model still
   uses GPU 0, because llama.cpp copies weights there to read large prompts;
2. else, if the model uses no GPU or that GPU's node isn't known, the socket
   with the most free memory.

A GPU's node comes from `/sys/bus/pci/devices/<pci id>/numa_node`; `-1` or a
missing file means it isn't known. Asking for a GPU's PCI id opens a CUDA
context on it, so on the candle backend the worker asks only about the GPU in
step 1, and not at all on a machine with one socket. (llama.cpp's device list
opens one on every GPU it sees.)

Sockets none of whose CPUs the process may use (`taskset`, a cpuset) are
skipped; choosing one with `host_node` makes the load fail. Memory-only nodes (no CPUs, e.g. CXL) can't host a model; they are
never picked, and choosing one is refused. A node that doesn't exist is
refused, by the API when saving and by the worker when loading, with a message
like "socket 1 doesn't exist: this machine has one socket (socket 0)".

### Mechanism

The worker does it unprivileged, itself, before llama.cpp allocates the model
or starts threads:

- **CPU affinity**: `sched_setaffinity` on every existing thread to the node's
  CPUs, intersected with what the process may already use. New threads inherit
  it, and the runtime's thread-start hook reapplies it to threads the async
  runtime creates later. If none of the node's CPUs are allowed (e.g. started
  under `taskset` elsewhere) the load is refused.
- **Memory policy**: `set_mempolicy` with `MPOL_PREFERRED` for the node. It is
  tolerant: a full node spills to another instead of killing the process. It
  covers host-side buffers.
- **RAM tier**: the pinned buffer is `mbind`ed strictly (`MPOL_BIND`) to the
  node before its first touch. This is only done on machines with several
  sockets, so single-socket machines run exactly as before.
- **Threads**: when the config doesn't set a thread count, one per CPU of the
  node.
- llama.cpp's own NUMA strategy (`llama_numa_init`) is never called, so it
  can't fight the affinity.

No cgroup cpuset is used: it isn't delegated to unprivileged users.

For automatic placement, llama.cpp's fit runs before the node is known (it needs
the plan), so the fit's dry run is unpinned; the real load is pinned.

### What is measured

Every status call (cached for two seconds) the worker reports:

- the affinity of every thread: how many CPUs, which sockets they belong to,
  and whether they are all on the chosen one;
- the memory policy that was set and whether it read back;
- the RAM tier's bytes per node, from `move_pages` (without a destination) on
  up to 8192 evenly spaced pages of each buffer (exact when the buffer has no
  more pages than that; an estimate otherwise);
- the model file's cached pages per node (`numa_maps` `file=` lines), for the
  RAM bars only, and the host buffers per node (anonymous memory that isn't
  the RAM tier: KV cache, compute buffers);
- all of the process's mapped memory per node, from `/proc/self/numa_maps`.

### What is claimed for the socket

The RAM tier, the CPU threads and the host buffers. The page cache isn't
claimed: the kernel decides where cached file pages live (they stay on
whichever node first read them, whatever the memory policy says) and may drop
them. Other memory of the process (libraries, other files) isn't claimed either.

### When it isn't where promised

On several sockets, the report turns into plain-language problems, shown in the
placement panel and added to the load warnings, for example "4.1 GB of the RAM
tier is on socket 1, not socket 0", "some threads of this model may run on
socket 1", or that more than a tenth of the host buffers
(and over 256 MiB) are on another socket. Memory that isn't claimed (the page
cache, libraries) is never a problem. Failures of the syscalls themselves are reported the same
way. A load isn't refused for them, except for the cases above. On one socket,
nothing is ever reported as a problem.

### Verification status

- **Single socket** (the development container): the worker pins to node 0's
  CPUs and reports it, a node that doesn't exist is refused, and older saved
  intents load (end-to-end test).
- **Two sockets** (a VM with two virtual NUMA nodes of 4 CPUs and 3.9 GiB each,
  no GPU, Qwen3-0.6B, 2026-11-16): for socket 0 and for socket 1, the threads
  ran only on that socket's CPUs and the whole RAM tier was on that node. The
  host buffers were on that node too, confirmed with `numastat`. Socket 2 was
  refused. A model on a nearly full node still loaded with its RAM tier there:
  the kernel dropped cache to make room.
- **Unit tests** with fake sysfs trees cover choosing a node, parsing cpulists
  and PCI nodes, problem wording and memory per node from `numa_maps`.
- **Not yet exercised:** real multi-socket hardware, and the PCI id lookup on
  real GPUs.

## The candle disk tier is reads we make

Models run by the candle backend (`"backend": "candle"`) treat the disk tier
differently from llama.cpp's mapped file. Routed experts on disk are read by
the engine itself, one range at a time, into a hot-expert cache whose size is
`expert_ram_cache_bytes`. That cache is memory the engine owns: its budget,
residency, hits, misses, evictions and bytes read are exact (placement API:
`stats.expert_cache`), and the host RAM box counts it as ours. Which experts
are resident (GPU or RAM) and which are cold is per expert, per layer
(`loaded.expert_tiers`); the choice comes from the routing profile
(`loaded.routing_profile`), else the lowest expert numbers.

What stays fuzzy: the pages the kernel keeps under those reads. Each read is
followed by a best-effort `posix_fadvise(DONTNEED)`, but the page cache is
still the kernel's, may hold or drop file pages at any time, and is never
counted as model memory. A cold expert read can be served from it or from the
disk; the guarantee is only that our own cache never exceeds its budget.
