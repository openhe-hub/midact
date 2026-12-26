"""A small memory-mapped block shared by the episode and the simulator process (no other imports)."""
import mmap
import struct

FIELDS = ("preempt", "steps", "t_step", "opening", "x", "y", "z", "closings", "moving_run", "holding_run",
          "disturb", "disturbed", "wx", "wy")  # number of the scripted disturbance to start (from 1), and of the last one finished
BODIES = ("akita_black_bowl_1_main", "plate_1_main", "cream_cheese_1_main", "wine_bottle_1_main")
FIELDS += tuple(f"{b}.{c}" for b in BODIES for c in "xyz")


class Shared:
    """Named float64 fields; each read or write is a single aligned 8-byte copy."""

    def __init__(self, path: str, create: bool = False):
        size = 8 * len(FIELDS)
        if create:
            with open(path, "wb") as fh:
                fh.write(b"\0" * size)
        self._fh = open(path, "r+b")
        self._mm = mmap.mmap(self._fh.fileno(), size)

    def __getitem__(self, name: str) -> float:
        return struct.unpack_from("d", self._mm, 8 * FIELDS.index(name))[0]

    def __setitem__(self, name: str, value: float) -> None:
        struct.pack_into("d", self._mm, 8 * FIELDS.index(name), float(value))
