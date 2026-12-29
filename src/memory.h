// Aligned arrays, and the scratch memory of plans.
#ifndef HWYFFT_SRC_MEMORY_H_
#define HWYFFT_SRC_MEMORY_H_

#include <stddef.h>

#include <condition_variable>
#include <mutex>
#include <new>
#include <utility>

namespace hwyfft {

// Memory aligned for SIMD, or nullptr if there is not enough. Never throws.
void* AllocateBytes(size_t bytes);
// `count` elements of `size` bytes; nullptr also if the product overflows.
void* AllocateItems(size_t count, size_t size);
void FreeBytes(void* p);

// A fixed-size, aligned array of numbers, initially uninitialized. Throws
// std::bad_alloc if there is not enough memory.
template <typename T>
class AlignedArray {
 public:
  AlignedArray() = default;
  explicit AlignedArray(size_t size) : size_(size) {
    if (size == 0) return;
    data_ = static_cast<T*>(AllocateItems(size, sizeof(T)));
    if (data_ == nullptr) throw std::bad_alloc();
  }
  AlignedArray(AlignedArray&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)),
        size_(std::exchange(other.size_, 0)) {}
  AlignedArray& operator=(AlignedArray&& other) noexcept {
    std::swap(data_, other.data_);
    std::swap(size_, other.size_);
    return *this;
  }
  ~AlignedArray() { FreeBytes(data_); }

  T* data() { return data_; }
  const T* data() const { return data_; }
  size_t size() const { return size_; }
  T& operator[](size_t i) { return data_[i]; }
  const T& operator[](size_t i) const { return data_[i]; }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

// The scratch buffers of one plan. Every execution needs one buffer, so a
// plan used by k threads at once ends up with k of them. They are kept until
// the plan is destroyed.
//
// The first buffer is allocated with the plan. If another one is needed and
// there is not enough memory, Acquire waits until a buffer is released:
// executing a plan cannot fail.
class ScratchPool {
 public:
  // Throws std::bad_alloc if there is no memory for the first buffer.
  explicit ScratchPool(size_t bytes);
  ~ScratchPool();
  ScratchPool(const ScratchPool&) = delete;
  ScratchPool& operator=(const ScratchPool&) = delete;

  void* Acquire() noexcept;
  void Release(void* buffer) noexcept;

 private:
  // The free buffers form a linked list, stored in the buffers themselves.
  struct Node {
    Node* next;
  };

  const size_t bytes_;
  std::mutex mutex_;
  std::condition_variable released_;
  Node* free_ = nullptr;
};

}  // namespace hwyfft

#endif  // HWYFFT_SRC_MEMORY_H_
