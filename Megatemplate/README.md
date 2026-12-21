# Megatemplate

`MegakernelVM` runs a persistent CTA per worker queue. Its controller reads int32 instructions from global memory, prepares the next slot while workers execute the current one, and hands physical shared pages to the next instruction in release order. The backend defines opcode words, data placement and cross-SM publication points.

| Protocol | Entry point |
|---|---|
| Configure slots and pages, encode instructions, pack FIFOs and cache launch views | [instruction](instruction.py) |
| Launch VMGlobals and dispatch opcode handlers through the slot lifecycle | [runtime](runtime.py) |
| Map, wait for and release pages, access slot-private data and record events | [OpContext](pages.py) |
| Publish and acquire global counters, order async copies and issue L2 hints | [sync](sync.py) · [copy](copy.py) |

See the [build skill](../skills/build-megakernel/SKILL.md) for the callback contract and agent interfaces. A backend can reuse the standard five roles or dispatch its own workers. The default two slots share one page pool. Slot-private storage is optional and separately allocated for each live instruction.

## Architecture and storage

Use [copy.py](copy.py) for SM90+ bulk transfers and 4-D tensor maps. Both
H100 and RTX 5090 support these instructions. Select the shape and cache
policy in the operator. Single-line L2 hints also work on SM89.
[arch](arch/) handles barrier differences and SM89 copy groups.

`VMConfig` sets the consumer warp count, instruction slots (2, 4, …) and
`prefetch_role`. The default issuer is the nondependent loader, immediately
before its slot wait. A role can also issue hints at a specific operator phase.
`scratch_bytes=0` removes private scratch. A nonzero maximum is reserved once
per slot. With fixed logical-to-physical page identity, `remap_pages=False`
also removes the page ID table, saving four bytes per page per slot before alignment.
