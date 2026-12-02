#ifndef POLLEN_EDF_NATIVE_H
#define POLLEN_EDF_NATIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef POLLEN_EDF_EXPORTS
#define POLLEN_EDF_API __declspec(dllexport)
#else
#define POLLEN_EDF_API __declspec(dllimport)
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define POLLEN_EDF_ABI_V1 1u

enum PollenEdfStatus {
    POLLEN_EDF_OK = 0, POLLEN_EDF_INVALID = 1, POLLEN_EDF_FAILED = 2,
    POLLEN_EDF_CANCELLED = 3, POLLEN_EDF_BUSY = 4
};

enum PollenEdfStage {
    POLLEN_READ, POLLEN_HASH, POLLEN_DECODE, POLLEN_GRAYSCALE, POLLEN_COARSE_SCORE,
    POLLEN_COARSE_SELECTION, POLLEN_COARSE_WEIGHTS, POLLEN_STRUCTURE,
    POLLEN_FINE_SCORE, POLLEN_FINE_WEIGHTS, POLLEN_PYRAMID, POLLEN_ACCUMULATE,
    POLLEN_RECONSTRUCT, POLLEN_ENCODE, POLLEN_WRITE, POLLEN_STAGE_COUNT
};

typedef struct {
    const char *path_utf8;     /* JPEG or PNG. */
    const char *sha256_hex; /* NULL or exactly 64 hexadecimal digits. */
} PollenEdfFrameV1;

/* Invoked on the calling thread. Return nonzero to cancel at a stage boundary. */
typedef int (__cdecl *PollenEdfProgressV1)(void *user, const char *phase_utf8);

typedef struct {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t threads;           /* 1..128, subject to the memory budget. */
    uint32_t tile_size;         /* Multiple of 32 in [128, 768]. */
    uint32_t diagnostics;       /* 0 or 1, focus and detail diagnostics. */
    uint32_t reserved;          /* Set to zero. */
    uint64_t memory_budget;     /* Bytes, or zero for the automatic budget. */
    const PollenEdfFrameV1 *frames;
    uint32_t frame_count;
    const char *output_dir_utf8; /* Existing empty directory. */
    PollenEdfProgressV1 progress;
    void *user;
} PollenEdfRequestV1;

typedef struct {
    uint32_t struct_size;
    uint32_t width, height, coarse_width, coarse_height;
    uint32_t input_workers, tile_workers;
    uint32_t tiles;
    uint64_t estimated_memory, peak_rss_bytes, rss_after_bytes, input_bytes, native_scored_pixel_planes;
    uint64_t eligible_native_pixels, modified_detail_pixels;
    double worker_seconds, cpu_seconds, ingestion_wall_seconds, selection_wall_seconds, tile_wall_seconds;
    double phase_seconds[POLLEN_STAGE_COUNT]; /* Sum of elapsed task times for each phase. */
} PollenEdfResultV1;

/* Returned strings have process lifetime. */
POLLEN_EDF_API uint32_t __cdecl pollen_edf_abi_version(void);
POLLEN_EDF_API const char *__cdecl pollen_edf_build_info(void);

/*
 * Synchronous and serial per DLL. Caller owns every pointer and buffer.
 * Set both struct_size fields to sizeof the corresponding V1 struct.
 * On success the engine writes fused.png and optional PNG maps. The error
 * buffer receives a NUL-terminated diagnostic on failure if capacity > 0.
 */
POLLEN_EDF_API int __cdecl pollen_edf_fuse_v1(const PollenEdfRequestV1 *request,
    PollenEdfResultV1 *result, char *error_utf8, size_t capacity);

#ifdef __cplusplus
}
#endif
#endif
