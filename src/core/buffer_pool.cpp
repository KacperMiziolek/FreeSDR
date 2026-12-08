#include "sdr/core/buffer_pool.hpp"
#include <cassert>
#include <cstdlib>

namespace sdr::core {

template <typename T>
T* BufferPool::ControlBlockAllocator<T>::allocate(size_t n) {
    if (core) {
        return static_cast<T*>(core->allocate_control_block(n * sizeof(T)));
    }
    return static_cast<T*>(std::malloc(n * sizeof(T)));
}

template <typename T>
void BufferPool::ControlBlockAllocator<T>::deallocate(T* p, size_t n) noexcept {
    if (core) {
        core->deallocate_control_block(p, n * sizeof(T));
    } else {
        std::free(p);
    }
}

void BufferPool::PoolCore::recycle(SampleBlock* block) noexcept {
    if (!block) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex);
    block->next_free = free_head;
    free_head = block;
}

void* BufferPool::PoolCore::allocate_control_block(size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    assert(bytes <= sizeof(ControlBlockSlot::storage) && "Requested control block size exceeds slot storage!");
    if (!free_cb_head) {
        return std::malloc(bytes);
    }
    ControlBlockSlot* slot = free_cb_head;
    free_cb_head = slot->next;
    return static_cast<void*>(slot);
}

void BufferPool::PoolCore::deallocate_control_block(void* ptr, size_t) noexcept {
    if (!ptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex);
    auto* slot = static_cast<ControlBlockSlot*>(ptr);
    slot->next = free_cb_head;
    free_cb_head = slot;
}

void BufferPool::BlockDeleter::operator()(SampleBlock* block) const noexcept {
    if (core) {
        core->recycle(block);
    }
}

BufferPool::BufferPool(size_t initial_blocks, size_t block_capacity)
    : core_(std::make_shared<PoolCore>()) {

    assert(initial_blocks > 0 && "BufferPool must have at least 1 initial block");
    assert(block_capacity > 0 && "BufferPool block capacity must be positive");

    core_->storage.reserve(initial_blocks);
    for (size_t i = 0; i < initial_blocks; ++i) {
        auto block = std::make_unique<SampleBlock>();
        block->data.resize(block_capacity);
        block->size = 0;
        block->sequence_number = 0;
        block->is_discontinuity = false;

        block->next_free = core_->free_head;
        core_->free_head = block.get();
        core_->storage.push_back(std::move(block));
    }

    const size_t cb_slots = initial_blocks * 2;
    core_->cb_storage.resize(cb_slots);
    for (size_t i = 0; i < cb_slots; ++i) {
        core_->cb_storage[i].next = core_->free_cb_head;
        core_->free_cb_head = &core_->cb_storage[i];
    }
}

SampleBlockPtr BufferPool::acquire() {
    SampleBlock* block = nullptr;
    {
        std::lock_guard<std::mutex> lock(core_->mutex);
        if (!core_->free_head) {
            return nullptr;
        }
        block = core_->free_head;
        core_->free_head = block->next_free;
        block->next_free = nullptr;
    }

    block->size = 0;
    block->sequence_number = 0;
    block->timestamp = std::chrono::steady_clock::now();
    block->is_discontinuity = false;
    block->sample_format = SampleFormat::Uint8Interleaved;

    return SampleBlockPtr(block, BlockDeleter{core_}, ControlBlockAllocator<void>{core_});
}

} // namespace sdr::core
