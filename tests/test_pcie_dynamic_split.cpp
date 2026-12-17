// Regression tests for KtPcieDynBandit: unbiased (M, n_pending_miss, n_elig) bucketing,
// disjoint sibling prior (zero observation double-counting), effective mean+variance
// including fallbacks, early pruning when g=1 loses, and adoption when g>0 wins.
//
// Build & run (from repository root after setup.sh applies patches):
//   g++ -std=c++17 -O2 -pthread -Ithird_party/ktransformers/kt-kernel/operators/llamafile \
//       tests/test_pcie_dynamic_split.cpp -o build/test_pcie_dynamic_split
//   env -u KT_PCIE_FIXED_SPLIT ./build/test_pcie_dynamic_split

#include <cassert>
#include <cmath>
#include <cstdio>

#include "kt_pcie_hybrid.hpp"

int main() {
  // 1. Disjoint sibling prior must not double-count fine observations
  KtPcieArm coarse, fine;
  for (int i = 0; i < 6; ++i) {
    coarse.record(500.0, false);
    fine.record(500.0, false);
  }
  double mean = 0.0, vom = 0.0, n = 0.0;
  KtPcieDynBandit::blended_stats(coarse, fine, mean, vom, n);
  assert(std::fabs(n - 6.0) < 1e-6);  // n_sib == 0 -> effective n must stay 6, NOT 12!
  assert(std::fabs(mean - 500.0) < 1e-6);
  std::printf("[PASS] 1. disjoint sibling prior has zero double-counting (n=%.1f)\n", n);

  // 2. Effective mean and variance include fallback/timeout penalties
  KtPcieArm arm;
  for (int i = 0; i < 10; ++i) arm.record(400.0, false);
  double v_before = arm.eff_var_of_mean();
  arm.record(10000.0, true);  // fallback spike
  assert(arm.eff_mean() > 1200.0);
  assert(arm.eff_var_of_mean() > v_before * 100.0);
  std::printf("[PASS] 2. fallback/timeout inflates both eff_mean (%.0f) and eff_var_of_mean\n", arm.eff_mean());

  // 3. Fast CPU regime (staging slower than CPU): prunes higher g and converges to g=0
  KtPcieDynBandit b_fast;
  KtPcieFineKey k_fast{0, 16, 16, 16, 5120, 2304, 4, 0, 4};
  int max_g_probed_fast = 0;
  for (int step = 0; step < 80; ++step) {
    int g = b_fast.choose_g(k_fast, 4);
    if (g > max_g_probed_fast) max_g_probed_fast = g;
    double us = (g == 0) ? 500.0 : (500.0 + 600.0 * g);
    b_fast.record(k_fast, g, us, false);
  }
  assert(max_g_probed_fast == 1);  // g=2..4 pruned once g=1 clearly lost!
  assert(b_fast.choose_g(k_fast, 4) == 0);
  std::printf("[PASS] 3. fast-CPU regime prunes g>=2 (max_probed=%d) and selects g=0\n", max_g_probed_fast);

  // 4. Slow CPU / Direct DMA regime: explores and adopts optimal g=2
  KtPcieDynBandit b_slow;
  KtPcieFineKey k_slow{1, 29, 29, 29, 5120, 2304, 6, 0, 6};
  for (int step = 0; step < 120; ++step) {
    int g = b_slow.choose_g(k_slow, 6);
    // CPU takes 400 us/exp, GPU takes 50 + 350*g us -> optimum at g=3 (max(1200, 1100)=1200)
    double t_cpu = (6 - g) * 400.0;
    double t_gpu = (g == 0) ? 0.0 : (50.0 + 350.0 * g);
    double us = (t_cpu > t_gpu ? t_cpu : t_gpu) + ((step % 3) - 1) * 5.0;
    b_slow.record(k_slow, g, us, false);
  }
  int picked = b_slow.choose_g(k_slow, 6);
  assert(picked == 3);
  const auto& cbk = b_slow.coarse_tbl.at(k_slow.coarse());
  assert(cbk.chosen_cnt[3] > cbk.chosen_cnt[0]);
  std::printf("[PASS] 4. slow-CPU regime adopts optimal g=%d (chosen_cnt[3]=%llu)\n",
              picked, (unsigned long long)cbk.chosen_cnt[3]);

  // 5. Distinct (n_pending_miss, n_elig) states never share the same coarse bucket (no selection bias)
  KtPcieFineKey k_m1{0, 16, 16, 16, 5120, 2304, 6, 1, 5};
  KtPcieFineKey k_m5{0, 16, 16, 16, 5120, 2304, 6, 5, 1};
  assert(k_m1.coarse() < k_m5.coarse() || k_m5.coarse() < k_m1.coarse());
  std::printf("[PASS] 5. distinct (n_pending_miss, n_elig) states map to distinct buckets\n");

  std::printf("ALL 5/5 PCIe DYNAMIC SPLIT TESTS PASSED\n");
  return 0;
}
