// --vram-reserve-mib keeps VRAM free for other programs on a single AMD card
// (no GPU).
//
// The flag is documented for every backend ("VRAM in MiB the engine leaves free
// for other programs"), the CUDA backend folds it into its model load, and the
// server tells AMD desktop users to set it (desktop_vram_note, docs/AMD_HIP.md:
// "./setup.sh --vram-reserve-mib 3072"), but the HIP backend used it only for
// the dual-GPU expert budget: on one card the flag was parsed and dropped, so
// the expert plan filled the VRAM it was meant to keep free.
// honoured_reserve_bytes() is the rule now used before the HIP plan
// (ink_hip_backend.hip.cpp).
#include "ink_batch.h"

#include <cstdio>

using namespace ink2;

namespace {
int failed = 0;
#define CHECK(x)                                                               \
  do {                                                                         \
    if (!(x)) {                                                                \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);        \
      ++failed;                                                                \
    }                                                                          \
  } while (0)
constexpr size_t MiB = 1ull << 20;
constexpr size_t GiB = 1ull << 30;
constexpr size_t kCard =
    512 * MiB; // query_device_memory's own reserve on a discrete card
constexpr size_t kUma = 1024 * MiB; // and on unified memory
} // namespace

int main() {
  // Unset (-1) and 0 leave the engine's own reserve: a start without the flag
  // plans exactly what it planned before, and 0 never shrinks the floor (CUDA's
  // max() rule gives the same answer).
  CHECK(honoured_reserve_bytes(kCard, -1) == kCard);
  CHECK(honoured_reserve_bytes(kCard, 0) == kCard);
  CHECK(honoured_reserve_bytes(kUma, -1) == kUma);
  CHECK(honoured_reserve_bytes(kUma, 0) == kUma);
  // A smaller value than the floor does not shrink it either (the desktop
  // advice asks for 3072).
  CHECK(honoured_reserve_bytes(kCard, 256) == kCard);
  CHECK(honoured_reserve_bytes(kUma, 700) == kUma);
  // A larger one is taken as asked, on both memory kinds.
  CHECK(honoured_reserve_bytes(kCard, 3072) == 3072 * MiB);
  CHECK(honoured_reserve_bytes(kUma, 3072) == 3072 * MiB);
  CHECK(honoured_reserve_bytes(kCard, 14336) == 14336 * MiB);

  // What the user sees: the plan gives up exactly the extra reserve, and no
  // more.  A 16 GiB card, a 2 GiB trunk, a 1 GiB K/V window and the 768 MiB
  // margin, as the HIP backend prices them.
  const size_t card = 16 * GiB, trunk = 2 * GiB, kv = 1 * GiB,
               scratch = 64 * MiB, margin = 768 * MiB;
  const size_t before =
      plan_expert_vram_budget(card, kCard, trunk, kv, scratch, margin);
  const size_t after = plan_expert_vram_budget(
      card, honoured_reserve_bytes(kCard, 3072), trunk, kv, scratch, margin);
  CHECK(before - after == 3072 * MiB - kCard);
  CHECK(after >
        8 * GiB); // the model still fits most of its experts on the card
  // Never a wrapped-around size, even when the reserve is larger than the card.
  CHECK(plan_expert_vram_budget(card, honoured_reserve_bytes(kCard, 32768),
                                trunk, kv, scratch, margin) == 0);

  if (failed) {
    std::fprintf(stderr, "%d checks failed\n", failed);
    return 1;
  }
  std::printf("ink_reserve_flag_test OK\n");
  return 0;
}
