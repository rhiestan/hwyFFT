#include "src/target.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>

#include "hwy/targets.h"

namespace hwyfft {
namespace {

bool EqualsIgnoreCase(const char* a, const char* b) {
  for (; *a != '\0' && *b != '\0'; ++a, ++b) {
    if (tolower(static_cast<unsigned char>(*a)) !=
        tolower(static_cast<unsigned char>(*b))) {
      return false;
    }
  }
  return *a == *b;
}

int64_t FindTarget(int64_t compiled) {
  const int64_t available = hwy::SupportedTargets() & compiled;
  const char* name = getenv("HWYFFT_TARGET");
  // Better targets have lower bits.
  if (name == nullptr || *name == '\0') return available & -available;
  for (int64_t bits = available; bits != 0; bits &= bits - 1) {
    const int64_t target = bits & -bits;
    if (EqualsIgnoreCase(hwy::TargetName(target), name)) return target;
  }
  fprintf(stderr, "hwyFFT: HWYFFT_TARGET=%s is not available\n", name);
  return 0;
}

}  // namespace

int64_t ChooseTarget(int64_t compiled) {
  static const int64_t target = FindTarget(compiled);
  return target;
}

}  // namespace hwyfft
