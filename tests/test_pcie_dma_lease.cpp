// Regression tests for KT_PCIE_HYBRID DMA reference leasing, eviction safety,
// default-OFF gating, and ACTIVE <-> PAUSED -> FATAL state transitions.
//
// Build & run (from repository root after setup.sh applies patches):
//   g++ -std=c++17 -O2 -pthread -Ithird_party/ktransformers/kt-kernel/operators/llamafile \
//       tests/test_pcie_dma_lease.cpp -o build/test_pcie_dma_lease
//   env -u KT_PCIE_HYBRID -u KT_PCIE_PIN -u KT_PCIE_CACHE_PIN ./build/test_pcie_dma_lease

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <list>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "kt_pcie_hybrid.hpp"

namespace {

struct TestCache {
  struct Entry {
    uint8_t* mem[3] = {nullptr, nullptr, nullptr};
    uint8_t* data[3] = {nullptr, nullptr, nullptr};
    size_t bytes = 0;
    int pins = 0;
    std::list<uint64_t>::iterator at;
  };
  std::mutex mu;
  std::unordered_map<uint64_t, Entry> map;
  std::list<uint64_t> lru;
  std::vector<Entry> transient;
  size_t budget = 4096;
  size_t used = 0;

  void insert_resident(uint64_t layer, int64_t id, size_t sz) {
    std::lock_guard<std::mutex> lk(mu);
    uint64_t key = (layer << 32) | (uint64_t)id;
    Entry e;
    e.bytes = sz;
    e.pins = 1;  // forward acquire pin
    for (int t = 0; t < 3; ++t) {
      e.mem[t] = (uint8_t*)std::malloc(64);
      std::memset(e.mem[t], (int)(id + 1), 64);
      e.data[t] = e.mem[t];
    }
    lru.push_front(key);
    e.at = lru.begin();
    map[key] = e;
    used += sz;
  }

  void insert_transient(size_t sz) {
    std::lock_guard<std::mutex> lk(mu);
    Entry e;
    e.bytes = sz;
    for (int t = 0; t < 3; ++t) {
      e.mem[t] = (uint8_t*)std::malloc(64);
      e.data[t] = e.mem[t];
    }
    transient.push_back(e);
  }

  void evict_for(size_t need) {
    std::lock_guard<std::mutex> lk(mu);
    while (used + need > budget && !lru.empty()) {
      bool freed = false;
      for (auto it = lru.end(); it != lru.begin();) {
        --it;
        Entry& e = map[*it];
        if (e.pins > 0) continue;
        for (int t = 0; t < 3; ++t) std::free(e.mem[t]);
        used -= e.bytes;
        map.erase(*it);
        lru.erase(it);
        freed = true;
        break;
      }
      if (!freed) return;
    }
  }

  void forward_release(uint64_t layer, const int64_t* ids, int n) {
    std::lock_guard<std::mutex> lk(mu);
    for (int i = 0; i < n; ++i) {
      auto f = map.find((layer << 32) | (uint64_t)ids[i]);
      if (f != map.end() && f->second.pins > 0) f->second.pins--;
    }
    for (Entry& e : transient)
      for (int t = 0; t < 3; ++t) std::free(e.mem[t]);
    transient.clear();
  }

  int peek_for_dma(uint64_t layer, int64_t id, uintptr_t out[3]) {
    std::lock_guard<std::mutex> lk(mu);
    auto f = map.find((layer << 32) | (uint64_t)id);
    if (f == map.end()) return 0;  // absent or transient
    Entry& e = f->second;
    e.pins++;
    kt_pcie_pin_acq_atomic().fetch_add(1, std::memory_order_relaxed);
    for (int t = 0; t < 3; ++t) out[t] = (uintptr_t)e.data[t];
    return 1;
  }

  void unpin(uint64_t layer, int64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    auto f = map.find((layer << 32) | (uint64_t)id);
    if (f != map.end() && f->second.pins > 0) f->second.pins--;
  }

  int get_pins(uint64_t layer, int64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    auto f = map.find((layer << 32) | (uint64_t)id);
    return f == map.end() ? -1 : f->second.pins;
  }
};

TestCache g_cache;
void cache_unpin_cb(uint64_t layer, int64_t id) { g_cache.unpin(layer, id); }

std::atomic<int> g_next_rc{0};
std::atomic<int> g_poll_rc{0};

int mock_gpu_cb(int, int n_exp, const void* const*, const void* const*, const void* const*,
                const float*, size_t, size_t, size_t, int, int, int, int, int, float,
                const float*, float*) {
  return (n_exp == 0) ? g_poll_rc.load() : g_next_rc.load();
}

KtPcieJob make_dma_job(uint64_t layer, int64_t eid) {
  KtPcieJob j;
  j.device_id = 0;
  j.n_experts = 1;
  uintptr_t ptrs[3] = {};
  int ok = g_cache.peek_for_dma(layer, eid, ptrs);
  assert(ok == 1);
  j.lease.layer_key = layer;
  j.lease.eids[0] = eid;
  j.lease.count = 1;
  j.lease.unpin_fn = &cache_unpin_cb;
  return j;
}

}  // namespace

int main() {
  // 1. Default-ON master gate (staging only) with opt-in pin / cache_pin OFF
  assert(kt_pcie_hybrid_enabled());
  assert(!kt_pcie_pin_enabled());
  assert(!kt_pcie_cache_pin_enabled());
  std::printf("[PASS] 1. default-ON master gate keeps pin and cache_pin opt-in OFF\n");

  // 2. ACTIVE <-> PAUSED transitions
  assert(kt_pcie_register(&mock_gpu_cb, 0) == true);
  assert(kt_pcie_state() == KT_PCIE_ACTIVE);
  assert(kt_pcie_hybrid_fn() == &mock_gpu_cb);
  kt_pcie_pause();
  assert(kt_pcie_state() == KT_PCIE_PAUSED);
  assert(kt_pcie_hybrid_fn() == nullptr);
  assert(kt_pcie_register(&mock_gpu_cb, 0) == true);
  assert(kt_pcie_state() == KT_PCIE_ACTIVE);
  std::printf("[PASS] 2. ACTIVE <-> PAUSED transitions\n");

  auto& w = KtPcieWorker::instance();
  double us = 0.0;

  // 3. Eviction blocked while DMA pin active (pins=2), and STILL blocked after timeout + forward release (pins=1)
  g_cache.insert_resident(0, 10, 4096);
  KtPcieJob j1 = make_dma_job(0, 10);
  assert(g_cache.get_pins(0, 10) == 2);
  g_cache.evict_for(4096);
  assert(g_cache.get_pins(0, 10) == 2);

  g_next_rc.store(-4);
  g_poll_rc.store(-5);
  w.launch(j1);
  assert(w.wait(us) == -4);
  assert(w.has_inflight_lease());

  int64_t id10 = 10;
  g_cache.forward_release(0, &id10, 1);
  assert(g_cache.get_pins(0, 10) == 1);
  g_cache.evict_for(4096);
  assert(g_cache.get_pins(0, 10) == 1);
  std::printf("[PASS] 3. eviction blocked during DMA and after timeout + forward release\n");

  // 4. Consecutive -5 retries keep old pin, release new pin immediately, and allow eviction once GPU completes
  g_cache.insert_resident(0, 11, 2048);
  for (int r = 0; r < 2; ++r) {
    KtPcieJob jr = make_dma_job(0, 11);
    assert(g_cache.get_pins(0, 11) == 2);
    w.launch(jr);
    assert(w.wait(us) == -5);
    assert(g_cache.get_pins(0, 10) == 1);
    assert(g_cache.get_pins(0, 11) == 1);
  }
  g_poll_rc.store(0);
  assert(w.poll_lease(0) == 0);
  assert(!w.has_inflight_lease());
  assert(g_cache.get_pins(0, 10) == 0);
  assert(kt_pcie_pin_acq_atomic().load() == kt_pcie_pin_rel_atomic().load());
  g_cache.evict_for(4096);
  assert(g_cache.get_pins(0, 10) == -1);
  int64_t id11 = 11;
  g_cache.forward_release(0, &id11, 1);
  g_cache.evict_for(4096);
  assert(g_cache.get_pins(0, 11) == -1);
  std::printf("[PASS] 4. consecutive -5 retries have zero pin leak and allow eviction on completion\n");

  // 5. Transient entries under full pinned cache are excluded from DMA and freed cleanly
  g_cache.insert_resident(1, 20, 4096);
  KtPcieJob j20 = make_dma_job(1, 20);
  g_next_rc.store(-4);
  g_poll_rc.store(-5);
  w.launch(j20);
  assert(w.wait(us) == -4);
  g_cache.insert_transient(4096);
  uintptr_t dummy[3] = {};
  assert(g_cache.peek_for_dma(1, 99, dummy) == 0);
  int64_t id20 = 20;
  g_cache.forward_release(1, &id20, 1);
  assert(g_cache.transient.empty());
  assert(g_cache.get_pins(1, 20) == 1);
  g_poll_rc.store(0);
  assert(w.poll_lease(0) == 0);
  assert(kt_pcie_pin_acq_atomic().load() == kt_pcie_pin_rel_atomic().load());
  g_cache.evict_for(4096);
  assert(g_cache.get_pins(1, 20) == -1);
  std::printf("[PASS] 5. transient entries excluded from DMA and freed without corrupting pinned slots\n");

  // 6. Non-fatal -5 without cache lease (256G RAM path) must NOT trigger FATAL
  KtPcieJob j_ram;
  j_ram.device_id = 0;
  j_ram.n_experts = 1;
  g_next_rc.store(-5);
  w.launch(j_ram);
  assert(w.wait(us) == -5);
  assert(kt_pcie_state() == KT_PCIE_ACTIVE);
  std::printf("[PASS] 6. non-fatal -5 on RAM path keeps ACTIVE state\n");

  // 7. Fatal CUDA error (-6) permanently disables Hybrid (blocks Triton re-register) and retains unverified pin
  g_cache.insert_resident(2, 30, 4096);
  KtPcieJob j30 = make_dma_job(2, 30);
  g_next_rc.store(-6);
  w.launch(j30);
  assert(w.wait(us) == -6);
  assert(kt_pcie_state() == KT_PCIE_FATAL);
  assert(kt_pcie_hybrid_fn() == nullptr);
  assert(kt_pcie_register(&mock_gpu_cb, 0) == false);
  kt_pcie_pause();
  assert(kt_pcie_state() == KT_PCIE_FATAL);
  assert(kt_pcie_register(&mock_gpu_cb, 0) == false);
  int64_t id30 = 30;
  g_cache.forward_release(2, &id30, 1);
  g_cache.evict_for(4096);
  assert(g_cache.get_pins(2, 30) == 1);
  assert(kt_pcie_pin_acq_atomic().load() - kt_pcie_pin_rel_atomic().load() == 1);
  std::printf("[PASS] 7. FATAL (-6) permanently blocks re-registration and retains unverified DMA pin\n");

  std::printf("ALL 7/7 PCIe DMA LEASE & STATE-MACHINE TESTS PASSED\n");
  return 0;
}
