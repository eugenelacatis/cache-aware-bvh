#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

#include "bvh_format.h"

namespace packed_triangle_detail {

// Keep shared blocks sector-aligned. A nearby standalone leaf can start in
// the last sector without reading an extra sector if its residue fits.
template <class Place>
std::size_t fillSiblingBlockTails(const std::vector<std::size_t>& sizes,
                                 const std::vector<std::size_t>& rawSharedSizes, std::size_t windowSize,
                                 Place place, std::vector<std::size_t>& offsets, std::size_t& bytes) {
    auto reserved = sizes;
    std::vector<std::size_t> followers(sizes.size(), sizes.size());
    std::vector<std::size_t> window;
    std::vector<std::size_t> groups;
    window.reserve(windowSize);
    groups.reserve(windowSize);
    std::size_t fills = 0;

    auto fillWindow = [&] {
        auto padding = [&](std::size_t group) { return sizes[group] - rawSharedSizes[group]; };
        // Fill the tightest gaps first, preserving the original order on ties.
        std::stable_sort(groups.begin(), groups.end(),
                         [&](std::size_t a, std::size_t b) { return padding(a) < padding(b); });
        for (const auto group : groups) {
            std::size_t follower = sizes.size();
            std::size_t bestResidue = 0;
            std::size_t bestDistance = sizes.size();
            for (const auto leaf : window) {
                if (rawSharedSizes[leaf] || !reserved[leaf]) continue;
                const auto residue = sizes[leaf] % kSectorBytes;
                if (!residue || residue > padding(group)) continue;
                const auto distance = leaf > group ? leaf - group : group - leaf;
                if (residue > bestResidue || (residue == bestResidue && distance < bestDistance)) {
                    follower = leaf;
                    bestResidue = residue;
                    bestDistance = distance;
                }
            }
            if (follower == sizes.size()) continue;
            const auto used = rawSharedSizes[group] + sizes[follower];
            reserved[group] = (used + kSectorBytes - 1) / kSectorBytes * kSectorBytes;
            reserved[follower] = 0;
            followers[group] = follower;
            ++fills;
        }
        window.clear();
        groups.clear();
    };

    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i]) continue;
        window.push_back(i);
        if (rawSharedSizes[i] && rawSharedSizes[i] < sizes[i]) groups.push_back(i);
        if (window.size() == windowSize) fillWindow();
    }
    fillWindow();
    if (!fills) return 0;

    std::size_t packedBytes = 0;
    auto placed = place(reserved, packedBytes);
    if (packedBytes >= bytes) return 0;
    for (std::size_t i = 0; i < followers.size(); ++i) {
        if (followers[i] != sizes.size()) placed[followers[i]] = placed[i] + rawSharedSizes[i];
    }
    offsets.swap(placed);
    bytes = packedBytes;
    return fills;
}

}  // namespace packed_triangle_detail
