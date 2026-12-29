#include "src/memory.h"

#include <stdint.h>

#include <algorithm>

#include "hwy/aligned_allocator.h"

namespace hwyfft {

void* AllocateBytes(size_t bytes) {
  // Leaves room for the padding that Highway adds.
  if (bytes > SIZE_MAX / 4) return nullptr;
  return hwy::AllocateAlignedBytes(std::max<size_t>(bytes, 1), nullptr,
                                   nullptr);
}

void* AllocateItems(size_t count, size_t size) {
  if (count > SIZE_MAX / size) return nullptr;
  return AllocateBytes(count * size);
}

void FreeBytes(void* p) { hwy::FreeAlignedBytes(p, nullptr, nullptr); }

ScratchPool::ScratchPool(size_t bytes) : bytes_(std::max(bytes, sizeof(Node))) {
  void* first = AllocateBytes(bytes_);
  if (first == nullptr) throw std::bad_alloc();
  free_ = new (first) Node{nullptr};
}

ScratchPool::~ScratchPool() {
  while (free_ != nullptr) {
    Node* next = free_->next;
    FreeBytes(free_);
    free_ = next;
  }
}

void* ScratchPool::Acquire() noexcept {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (free_ != nullptr) return std::exchange(free_, free_->next);
  }
  if (void* buffer = AllocateBytes(bytes_)) return buffer;
  std::unique_lock<std::mutex> lock(mutex_);
  released_.wait(lock, [this] { return free_ != nullptr; });
  return std::exchange(free_, free_->next);
}

void ScratchPool::Release(void* buffer) noexcept {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    free_ = new (buffer) Node{free_};
  }
  released_.notify_one();
}

}  // namespace hwyfft
