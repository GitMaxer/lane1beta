/* Detached Lane 1 research prototype, original C99; no SDK dependency. */
#ifndef LANE_ORDERED_TILE_H
#define LANE_ORDERED_TILE_H
#include <stddef.h>
#include <stdint.h>

#define LANE_TILE_MAX_SOURCE 1024u
#define LANE_TILE_MAX_K 4u
#define LANE_TILE_MAX_DEST 64u
#define LANE_TILE_MAX_INCOMING 2048u

enum lane_tile_status {
    LANE_TILE_OK=0, LANE_TILE_GEOMETRY=1, LANE_TILE_ADDRESS=2,
    LANE_TILE_TOPOLOGY=3, LANE_TILE_NONFINITE=4, LANE_TILE_WEIGHT=5,
    LANE_TILE_OVERFLOW=6
};
/*
 * One zone, arbitrary contiguous destination tile, B=1.
 * offsets[dest_n+1] (uint16) index incoming ordinals and tile weights.
 * ordinals are ORIGINAL LOCAL source*K+slot, increasing per destination.
 * Every original slot must occur at most once within this tile; duplicates
 * of destination/source via different slots remain distinct. Host binds
 * target map, owner, topology generation/digest and complete tile coverage.
 * Caller owns disjoint, aligned, live buffers and qualified IEEE FP32
 * round-to-nearest/even gradual-underflow environment. C cannot prove a
 * numeric pointer refers to mapped physical memory; validate before transport.
 * Output unchanged on every reported refusal, including finite-input overflow.
 * On-device FP environment, packet ordering and DMA are NOT tested here.
 */
int lane_project_tile(uint16_t source_n, uint16_t k,
                      uint16_t dest_start, uint16_t dest_n,
                      const float *source, size_t source_len,
                      const uint16_t *offsets, size_t offsets_len,
                      const uint16_t *ordinals, size_t ordinals_len,
                      const float *weights, size_t weights_len,
                      float *output, size_t output_len);

#ifdef LANE_HOST_HARNESS
/* Host-only qualification checks and process CPU timings, not in PE kernel. */
int lane_host_fp32_environment(void);
double lane_bench_tile(uint32_t repeats, uint16_t source_n, uint16_t k,
                       uint16_t dest_start, uint16_t dest_n,
                       const float *source, size_t source_len,
                       const uint16_t *offsets, size_t offsets_len,
                       const uint16_t *ordinals, size_t ordinals_len,
                       const float *weights, size_t weights_len,
                       float *output, size_t output_len);
#endif
#endif
