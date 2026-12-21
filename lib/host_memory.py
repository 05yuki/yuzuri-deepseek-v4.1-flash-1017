"""Size the Engram cache and HiCache for the launch process's memory limits."""

import ctypes
import os
from pathlib import Path


def bound_nodes():
    # get_mempolicy reports MPOL_BIND even when the cpuset permits more nodes.
    if os.uname().sysname != "Linux":
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    mode = ctypes.c_int(0)
    mask = (ctypes.c_ulong * 16)()
    nr = {"x86_64": 239, "aarch64": 236}.get(os.uname().machine)
    if nr and libc.syscall(nr, ctypes.byref(mode), mask, ctypes.c_ulong(16 * 8 * ctypes.sizeof(ctypes.c_ulong)),
                           ctypes.c_void_p(0), ctypes.c_ulong(0)) == 0 and mode.value == 2:
        bits = 8 * ctypes.sizeof(ctypes.c_ulong)
        return {i * bits + b for i, w in enumerate(mask) for b in range(bits) if w >> b & 1}


def allowed_nodes(status):
    for line in status.splitlines():
        if line.startswith("Mems_allowed_list:"):
            for span in line.split(":", 1)[1].strip().split(","):
                if span:
                    first, _, last = span.partition("-")
                    yield from range(int(first), int(last or first) + 1)
            break


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def mem_kib(path):
    for line in read(path).splitlines():
        if "MemTotal:" in line:
            return int(line.split("MemTotal:")[1].split()[0])
    return 0


def available_gib(nodes, root=Path("/")):
    base = root / "sys/devices/system/node"
    total = sum(mem_kib(base / f"node{n}/meminfo") for n in nodes)
    total = total or mem_kib(root / "proc/meminfo")

    # A parent cgroup can impose a stricter limit than the leaf.
    mount = root / "sys/fs/cgroup"
    for line in read(root / "proc/self/cgroup").splitlines():
        if line.startswith("0::"):
            current = mount / os.path.normpath("/" + line[3:]).lstrip("/")
            while True:
                limit = read(current / "memory.max")
                if limit.isdigit():
                    kib = int(limit) // 1024
                    total = min(total, kib) if total else kib
                if current == mount:
                    break
                current = current.parent
            break
    return total // (1024 * 1024)


def defaults(gib):
    cache = max(1, min(8, gib // 64)) if gib else 8
    return cache, int(not 0 < gib < 320)


if __name__ == "__main__":
    nodes = bound_nodes() or allowed_nodes(read(Path("/proc/self/status")))
    print(*defaults(available_gib(nodes)))
