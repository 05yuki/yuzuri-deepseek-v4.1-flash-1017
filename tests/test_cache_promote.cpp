#include <cassert>
#include "mxfp4-expert-cache.hpp"

int main() {
    setenv("KT_MXFP4_EXPERT_CACHE_GIB", "0.125", 1);
    setenv("KT_MXFP4_CACHE_READERS", "1", 1);
    auto& c = kt_mxc::Cache::get();
    c.init(32, 32, 32);
    int file[6]{};
    uint64_t off[6]{}, sizes[6]{};
    std::vector<size_t> offsets;
    std::vector<uint8_t> data;
    for (int i=0; i<6; ++i) {
        sizes[i] = c.bytes[i];
        offsets.push_back(data.size());
        data.insert(data.end(), c.bytes[i], i+1);
    }
    for (size_t i=0; i<=c.nslots; ++i) c.set_source(0, i, file, off, sizes);
    // A zero-filled regular file backs the initial slot.
    char path[] = "/tmp/yuzuri-cache-XXXXXX";
    int fd = mkstemp(path);
    assert(fd >= 0 && ftruncate(fd, 4096) == 0);
    assert(c.file_index(path) == 0);
    unlink(path);
    close(fd);
    uint64_t old = 0, next = 1;
    assert(c.fill(0, &old, 1, 1) == 1);
    int slot = c.pin(0, old);
    assert(slot >= 0);
    assert(!c.promote(0, old, next, data.data(), data.size(), offsets));
    c.unpin(0, old);
    assert(!c.promote(0, old, next, data.data(), data.size()-1, offsets));
    assert(c.slot_of(0, old) == slot && c.slot_of(0, next) == -1);
    assert(c.promote(0, old, next, data.data(), data.size(), offsets));
    assert(c.slot_of(0, old) == -1 && c.slot_of(0, next) == slot);
    uint8_t* out;
    c.acquire(0, &next, 1, &out, true);
    for (int i=0; i<6; ++i)
        assert(!memcmp(out+c.off[i], data.data()+offsets[i], c.bytes[i]));
    c.release_all();
    for (uint64_t i=2; i<=c.nslots; ++i) {
        c.acquire(0, &i, 1, &out, true);
        c.release_all();
    }
    c.acquire(0, &old, 1, &out, true);
    assert(c.slot_of(0, next) < 0);
    c.release_all();
}
