#pragma once

#include <cstdint>
#include <limits>
#include <vector>

// Fully associative sector LRU for sequential CPU trace replay. An entry is
// resident when it has a link, or is the sole entry at the head of the list.
class SectorCache {
public:
    SectorCache(uint32_t sectors, uint32_t capacity) : links_(sectors), capacity_(capacity) {}

    bool touch(uint32_t sector) {
        if (capacity_ == 0) return false;
        if (head_ == sector) return true;

        Link& link = links_[sector];
        const bool hit = link.previous != end;
        if (hit) {
            links_[link.previous].next = link.next;
            if (link.next != end) links_[link.next].previous = link.previous;
            else tail_ = link.previous;
        } else if (size_ == capacity_) {
            const uint32_t evicted = tail_;
            tail_ = links_[evicted].previous;
            if (tail_ != end) links_[tail_].next = end;
            else head_ = end;
            links_[evicted] = {};
        } else {
            ++size_;
        }

        link = {end, head_};
        if (head_ != end) links_[head_].previous = sector;
        else tail_ = sector;
        head_ = sector;
        return hit;
    }

private:
    static constexpr uint32_t end = std::numeric_limits<uint32_t>::max();
    struct Link {
        uint32_t previous = end;
        uint32_t next = end;
    };
    std::vector<Link> links_;
    uint32_t capacity_;
    uint32_t size_ = 0;
    uint32_t head_ = end;
    uint32_t tail_ = end;
};
