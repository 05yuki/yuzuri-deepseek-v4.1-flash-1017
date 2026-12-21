import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from lib.host_memory import allowed_nodes, available_gib, defaults


class HostMemoryTest(unittest.TestCase):
    def test_cache_boundaries(self):
        for gib, expected in [(0, (8, 1)), (32, (1, 0)), (256, (4, 0)),
                              (319, (4, 0)), (320, (5, 1)), (1024, (8, 1))]:
            self.assertEqual(defaults(gib), expected)

    def test_node_and_cgroup_limits(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)

            def write(name, text):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)

            write("proc/meminfo", f"MemTotal: {512 << 20} kB")
            self.assertEqual(available_gib([], root), 512)
            nodes = list(allowed_nodes("Name: server\nMems_allowed_list: 0-1,3"))
            self.assertEqual(nodes, [0, 1, 3])
            for n in range(4):
                write(f"sys/devices/system/node/node{n}/meminfo", f"Node {n} MemTotal: {128 << 20} kB")
            self.assertEqual(available_gib(nodes, root), 384)
            write("proc/self/cgroup", "0::/jobs/server")
            write("sys/fs/cgroup/jobs/server/memory.max", "max")
            write("sys/fs/cgroup/jobs/memory.max", str(256 << 30))
            self.assertEqual(available_gib(nodes, root), 256)
            write("sys/fs/cgroup/jobs/server/memory.max", str(128 << 30))
            self.assertEqual(available_gib(nodes, root), 128)
