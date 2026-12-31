"""Catalog of unique forward saves and their views. Never retain an activation here."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch
from torch.multiprocessing.reductions import StorageWeakRef

from ouro.runtime import flash


def key(t):
    # A pointer alone can be recycled by the allocator during the same forward.
    return StorageWeakRef(t.untyped_storage())


@dataclass(frozen=True)
class Save:
    """Original layout of one autograd save, including non-contiguous aliases."""

    slot: int
    shape: tuple
    stride: tuple
    offset: int
    dtype: torch.dtype

    @classmethod
    def capture(cls, t, slot):
        return cls(slot, tuple(t.shape), tuple(t.stride()), t.storage_offset(), t.dtype)

    def restore(self, group, item):
        raw = group.narrow(0, item.start, item.length).view(self.dtype)
        return raw.as_strided(self.shape, self.stride, raw.storage_offset() + self.offset)


@dataclass
class Allocation:
    layer: int
    tag: str
    start: int
    length: int
    example: Save
    saves: int = 1


class Inventory:
    """Assign shared storage to the first saving op. Group by unrolled layer for I/O."""

    def __init__(self, model, loops):
        self.depth = len(model.model.layers)
        self.layers = self.depth * loops
        self.at, self.name = 0, "embedding"
        self.excluded = {key(p): "parameters" for p in model.parameters()}
        self.excluded.update({key(b): "buffers" for b in model.buffers()})
        self.index = {}
        self.skip = Counter()
        self.sizes = Counter()
        self.uses = Counter()
        self.items = []
        self.plan = []
        self.logical = 0

    def enter(self, layer):
        self.at, self.name = layer, "layer_input"

    def tag(self, stage):
        self.name = stage

    def constants(self, *tensors):
        self.excluded.update({key(t): "rope" for t in tensors})

    def output(self, tensor, idx):
        pass

    def pack(self, t):
        identity = key(t)
        reason = self.excluded.get(identity)
        if reason or not t.is_floating_point() or not t.numel() or t.device.type == "meta":
            self.skip[reason or "indices_or_metadata"] += 1
            self.plan.append(None)
            return
        if t.layout != torch.strided or t.is_neg() or t.is_conj():
            raise ValueError("Unhandled tensor view for this Ouro configuration")
        self.logical += t.numel() * t.element_size()
        slot = self.index.get(identity)
        if slot is None:
            slot = self.index[identity] = len(self.items)
            size = t.untyped_storage().nbytes()
            start = self.sizes[self.at]
            self.items.append(Allocation(self.at, self.name, start, size, Save.capture(t, slot)))
            self.sizes[self.at] = start + ((size + 255) // 256) * 256
        else:
            self.items[slot].saves += 1
        self.plan.append(Save.capture(t, slot))
        self.uses[self.items[slot].layer] += 1

    @staticmethod
    def unpack(_):
        raise RuntimeError("Discovery is forward-only")

    @property
    def payload(self):
        return sum(a.length for a in self.items)

    def details(self):
        for item in self.items:
            x = item.example
            tail = item.layer > self.layers
            yield dict(
                group=item.layer,
                loop=0 if tail else (item.layer - 1) // self.depth + 1,
                layer=0 if tail else (item.layer - 1) % self.depth + 1,
                tag=item.tag,
                dtype=str(x.dtype).removeprefix("torch."),
                shape="×".join(map(str, x.shape)) or "scalar",
                stride=",".join(map(str, x.stride)),
                storage_B=item.length,
                references=item.saves,
            )

    def summary(self):
        tags, loops, counts, dtypes = Counter(), Counter(), Counter(), Counter()
        shapes = {}
        for row in self.details():
            k, size = row["tag"], row["storage_B"]
            variant = row["dtype"] + " · " + row["shape"]
            bucket = shapes.setdefault(k, {}).setdefault(variant, dict(count=0, bytes=0, refs=0))
            bucket["count"] += 1
            bucket["bytes"] += size
            bucket["refs"] += row["references"]
            tags[k] += size
            counts[k] += 1
            dtypes[row["dtype"]] += size
            loops[str(row["loop"]) if row["loop"] else "tail"] += size
        return dict(
            saved_B=self.payload,
            indexed_B=self.logical,
            by_tag=tags,
            shapes=shapes,
            by_loop=loops,
            by_dtype=dtypes,
            counts=counts,
            allocations=len(self.items),
            save_calls=sum(self.uses.values()),
            excluded_saves=self.skip,
        )


def discover(model, ids, args, policy):
    """Only the graph layout is needed. It also fits when a resident backward would OOM."""
    book = Inventory(model, args.loops)
    with flash(args), torch.autograd.graph.saved_tensors_hooks(book.pack, book.unpack):
        model(ids, args.loops, head=args.head, policy=policy, watch=book)
    if not book.items or min(book.sizes) < 1:
        raise RuntimeError("Missing or ungrouped activation saves")
    return book
