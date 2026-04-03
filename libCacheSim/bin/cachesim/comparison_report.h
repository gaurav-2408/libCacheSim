#pragma once

#include <inttypes.h>

#ifdef __cplusplus
extern "C" {
#endif

void append_three_lcache_comparison(const char *ofilepath, const char *trace_path,
                                    const char *cache_name, uint64_t cache_size,
                                    uint64_t n_req, uint64_t n_req_byte,
                                    uint64_t n_miss, uint64_t n_miss_byte,
                                    double runtime_sec,
                                    double throughput_mqps);

#ifdef __cplusplus
}
#endif
