#!/usr/bin/env bash
# host-prep.sh: the one sudo step before this recipe runs (SGLang + KTransformers + Yuzuri).
#
#   sudo tools/host-prep.sh
#
# docs/requirements.md#host-settings recommends these, set as root.
# None is needed to start: they keep a launch from being slow and from being refused memory, and keep
# one bad GPU access from taking the box down.
# Idempotent: every step writes a file of its own and re-applies it, so running it again
# changes nothing. What it does, and why:
#   1. apt: libnuma-dev libhwloc-dev pkgconf, the headers and the pkg-config file of
#      kt-kernel's CMake build (setup.sh step 2; it finds hwloc only through pkg-config).
#      The lists are refreshed first: a freshly installed host has none. A step that
#      fails here is reported and the host settings below are still applied.
#      With PREBUILT= that build is skipped, and this step can be skipped with it.
#   2. THP for shmem = advise, now and at every boot (/etc/tmpfiles.d): the CPU expert
#      arenas (~330 GiB) want 2 MB pages, and on 4 KB pages pinning them "can take most
#      of an hour at launch". Only memory that asks for huge pages (madvise) gets them,
#      so nothing else on the box changes behaviour. Ubuntu leaves it on never.
#   3. vm.min_free_kbytes = 8388608 (8 GiB, /etc/sysctl.d): without it the CUDA JIT can
#      hit a node-local OOM while the experts fill the nodes. 8 GiB of a 512 GB box stays
#      free for the kernel.
#   4. NVIDIA UVM HMM off (/etc/modprobe.d): the open kernel module (required for
#      Blackwell) on Ubuntu 26.04 serves HMM faults, and during one 120,832-row prefill
#      chunk the GPU touched host memory CUDA had never registered. The driver's fault
#      handler oopsed and the card stayed wedged until the box was rebooted; with HMM off
#      the same access raises a CUDA error instead. The setting is read when nvidia_uvm
#      loads next, so a reboot finishes this step. serve.sh caps a prefill chunk at
#      DSV41_MAX_CHUNK=32768 rows for the same reason.
# Not done: swap off. Yuzuri warns "swap is on: swapoff before a streamed-prefill launch"
# and the recipe prefers it, but the one risk swap carries here, pressure on a NUMA node
# pushing the server's memory to swap while another node still has room, does not apply to
# a one-node host. The box this recipe was deployed on (one RTX PRO 6000 96 GB) ran live
# with its 8 GiB of swap untouched, and nothing here changes it.
#
# Undo:
#   sudo rm /etc/tmpfiles.d/yuzuri-dsv41-thp.conf /etc/sysctl.d/90-yuzuri-dsv41.conf
#   sudo rm /etc/modprobe.d/yuzuri-dsv41-nohmm.conf   # and load nvidia_uvm again, or reboot
#   echo never | sudo tee /sys/kernel/mm/transparent_hugepage/shmem_enabled
#   sudo sysctl -w vm.min_free_kbytes=<what the box had: 91437 on a 512 GB Ubuntu box>
#   # the three apt packages can stay
set -Eeuo pipefail
[[ $EUID -eq 0 ]] || { echo "run it with sudo" >&2; exit 1; }

echo "== 1. build headers"
apt-get update -qq || true
apt-get install -y libnuma-dev libhwloc-dev pkgconf ||
  echo "the install failed: setup.sh step 2 needs these headers" >&2

echo "== 2. THP shmem_enabled = advise"
echo 'w /sys/kernel/mm/transparent_hugepage/shmem_enabled - - - - advise' > /etc/tmpfiles.d/yuzuri-dsv41-thp.conf
echo advise > /sys/kernel/mm/transparent_hugepage/shmem_enabled

echo "== 3. vm.min_free_kbytes = 8388608"
echo 'vm.min_free_kbytes = 8388608' > /etc/sysctl.d/90-yuzuri-dsv41.conf
sysctl -p /etc/sysctl.d/90-yuzuri-dsv41.conf

echo "== 4. NVIDIA UVM HMM off"
cat > /etc/modprobe.d/yuzuri-dsv41-nohmm.conf <<'CONF'
# DeepSeek-V4.1-Flash-1017 host prep, written by tools/host-prep.sh. Read when nvidia_uvm
# loads next: after a reboot, or after the module is reloaded with nothing using the GPU.
#
# The open kernel module on Ubuntu 26.04 serves HMM faults. During one 120,832-row prefill
# chunk the GPU touched host memory that CUDA had never registered and the driver's fault
# handler oopsed: the card was wedged at 100 % until the box was rebooted. With HMM off the
# same access raises a CUDA error instead, and nothing in this recipe asks for HMM on
# purpose.
options nvidia_uvm uvm_disable_hmm=1
CONF

echo "== now"
dpkg -l libnuma-dev libhwloc-dev pkgconf 2>/dev/null | grep '^ii' | awk '{print $2, $3}' || true
echo "shmem_enabled: $(cat /sys/kernel/mm/transparent_hugepage/shmem_enabled)"
sysctl vm.min_free_kbytes
# what the loaded module answers with now; the file above is what a later load reads
hmm=/sys/module/nvidia_uvm/parameters/uvm_disable_hmm
if [[ -r "$hmm" ]]; then
  echo "uvm_disable_hmm: $(cat "$hmm") (the recipe wants Y; reboot if this says N)"
else
  echo "uvm_disable_hmm: nvidia_uvm is not loaded, so the next load reads the file above"
fi
