#pragma once

#include <array>
#include <cstddef>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

#include "section_store.h"

namespace renderer::scene {

class CommittedSceneSlotTable;

// Non-owning read-only view over either the mutable store's contiguous slots or
// a committed generation's structurally shared immutable records. Product frame
// code consumes this type so publication does not have to rematerialize every
// unchanged NativeSectionProxySlot into a contiguous vector.
class NativeSectionProxySlotView {
public:
    class const_iterator {
    public:
        using iterator_category = std::forward_iterator_tag;
        using value_type = NativeSectionProxySlot;
        using difference_type = std::ptrdiff_t;
        using pointer = const NativeSectionProxySlot*;
        using reference = const NativeSectionProxySlot&;

        reference operator*() const;
        pointer operator->() const;
        const_iterator& operator++() noexcept;
        const_iterator operator++(int) noexcept;
        bool operator==(const const_iterator&) const = default;

    private:
        friend class NativeSectionProxySlotView;

        const_iterator(
            const std::vector<NativeSectionProxySlot>* contiguous,
            const CommittedSceneSlotTable* shared,
            std::size_t index) noexcept
            : contiguous_(contiguous), shared_(shared), index_(index) {}

        const std::vector<NativeSectionProxySlot>* contiguous_ = nullptr;
        const CommittedSceneSlotTable* shared_ = nullptr;
        std::size_t index_ = 0;
    };

    NativeSectionProxySlotView() = default;
    NativeSectionProxySlotView(std::nullptr_t) noexcept {}
    NativeSectionProxySlotView(
        const std::vector<NativeSectionProxySlot>& slots) noexcept
        : contiguous_(&slots) {}
    NativeSectionProxySlotView(
        const std::vector<NativeSectionProxySlot>* slots) noexcept
        : contiguous_(slots) {}
    NativeSectionProxySlotView(
        const CommittedSceneSlotTable& slots) noexcept
        : shared_(&slots) {}
    NativeSectionProxySlotView(
        const CommittedSceneSlotTable* slots) noexcept
        : shared_(slots) {}

    bool valid() const noexcept {
        return contiguous_ != nullptr || shared_ != nullptr;
    }
    explicit operator bool() const noexcept { return valid(); }
    std::size_t size() const noexcept;
    bool empty() const noexcept { return size() == 0; }
    const NativeSectionProxySlot& operator[](std::size_t index) const;
    const NativeSectionProxySlot& at(std::size_t index) const;
    const_iterator begin() const noexcept {
        return const_iterator(contiguous_, shared_, 0);
    }
    const_iterator end() const noexcept {
        return const_iterator(contiguous_, shared_, size());
    }

private:
    const std::vector<NativeSectionProxySlot>* contiguous_ = nullptr;
    const CommittedSceneSlotTable* shared_ = nullptr;
};

// Owning immutable slot table for one committed scene generation: records in
// fixed chunks, each chunk shared with every generation that did not change
// it. A publication copies the chunk pointers and only the chunks holding a
// changed record, so it costs O(changed slots * chunk size + slots / chunk
// size); unchanged records stay shared with every in-flight frame.
class CommittedSceneSlotTable {
public:
    using Record = std::shared_ptr<const NativeSectionProxySlot>;
    using const_iterator = NativeSectionProxySlotView::const_iterator;
    static constexpr std::size_t kChunkRecords = 64;

    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    const NativeSectionProxySlot& operator[](std::size_t index) const {
        return *(*chunks_[index / kChunkRecords])[index % kChunkRecords];
    }
    const NativeSectionProxySlot& at(std::size_t index) const {
        return *record(index);
    }
    const Record& record(std::size_t index) const {
        if (index >= size_) {
            throw std::out_of_range("committed-scene-slot-table-index");
        }
        return (*chunks_[index / kChunkRecords])[index % kChunkRecords];
    }
    NativeSectionProxySlotView view() const noexcept {
        return NativeSectionProxySlotView(*this);
    }
    const_iterator begin() const noexcept { return view().begin(); }
    const_iterator end() const noexcept { return view().end(); }

private:
    friend class CommittedSceneGenerationOwner;
    using Chunk = std::array<Record, kChunkRecords>;

    std::vector<std::shared_ptr<const Chunk>> chunks_;
    std::size_t size_ = 0;
};

inline std::size_t NativeSectionProxySlotView::size() const noexcept {
    if (contiguous_ != nullptr) {
        return contiguous_->size();
    }
    return shared_ != nullptr ? shared_->size() : 0;
}

inline const NativeSectionProxySlot& NativeSectionProxySlotView::operator[](
    const std::size_t index) const {
    return contiguous_ != nullptr ? (*contiguous_)[index] : (*shared_)[index];
}

inline const NativeSectionProxySlot& NativeSectionProxySlotView::at(
    const std::size_t index) const {
    if (!valid()) {
        throw std::out_of_range("native-section-proxy-slot-view-empty");
    }
    return contiguous_ != nullptr ? contiguous_->at(index) : shared_->at(index);
}

inline NativeSectionProxySlotView::const_iterator::reference
NativeSectionProxySlotView::const_iterator::operator*() const {
    return contiguous_ != nullptr
        ? (*contiguous_)[index_]
        : (*shared_)[index_];
}

inline NativeSectionProxySlotView::const_iterator::pointer
NativeSectionProxySlotView::const_iterator::operator->() const {
    return &operator*();
}

inline NativeSectionProxySlotView::const_iterator&
NativeSectionProxySlotView::const_iterator::operator++() noexcept {
    ++index_;
    return *this;
}

inline NativeSectionProxySlotView::const_iterator
NativeSectionProxySlotView::const_iterator::operator++(int) noexcept {
    const_iterator previous = *this;
    ++(*this);
    return previous;
}

}  // namespace renderer::scene
