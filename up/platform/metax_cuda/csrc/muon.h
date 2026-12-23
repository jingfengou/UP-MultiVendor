#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace up_metax {

struct MuonList {
    static constexpr int capacity = 64;
    static constexpr int tile = 2048;
    struct Entry {
        uint16_t* dst;
        const uint16_t* src;
        int length, columns, rows;
    } entries[capacity];
    int starts[capacity + 1];
    int count;
};

void muon_poly(const MuonList& list, float factor, bool add, cudaStream_t stream);

}  // namespace up_metax
