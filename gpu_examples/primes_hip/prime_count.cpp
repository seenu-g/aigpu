// Count primes on the GPU, one thread per number, by trial division.
//
// Build:  hipcc -O3 --offload-arch=gfx1151 prime_count.cpp -o prime_count
// Run:    ./prime_count                          (0 to 10,000,000)
//         ./prime_count 1000000000 1100000000    (much heavier)
//         ./prime_count --info                   (describe the GPU)
// orchestrator.py runs many copies of this program; see worker.py.
//
// Thread i answers one question: "is (first + i) prime?" All threads share one
// result in GPU memory, so a plain "count = count + 1" would lose updates when
// two threads did it together. Atomic operations make each update safe.
//
// What to notice: threads do very different amounts of work. An even number
// exits at once, while a prime near 1 billion needs about 16,000 divisions. The
// GPU runs threads in groups (wavefronts) that move in lockstep, so a group is
// only finished when its slowest thread is. That waste is called divergence.

#include <hip/hip_runtime.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Stop with a clear message if any HIP call fails.
#define HIP_CHECK(call)                                                  \
    do {                                                                 \
        hipError_t err = (call);                                         \
        if (err != hipSuccess) {                                         \
            fprintf(stderr, "HIP error at line %d: %s\n", __LINE__,      \
                    hipGetErrorString(err));                             \
            exit(1);                                                     \
        }                                                                \
    } while (0)

// Keeps first + i, and d * d below, inside 32 bits. 32-bit division is much
// faster than 64-bit division on a GPU.
const uint64_t MAX_END = 4000000000ULL;

// Numbers per kernel launch. Short launches avoid GPU timeouts.
const uint32_t BATCH = 4u * 1024 * 1024;

struct Result {
    uint32_t count;
    uint32_t smallest;
    uint32_t largest;
};

__device__ bool isPrime(uint32_t n) {
    if (n < 2) return false;
    if (n % 2 == 0) return n == 2;
    for (uint32_t d = 3; d * d <= n; d += 2) {
        if (n % d == 0) return false;
    }
    return true;
}

__global__ void countPrimes(uint32_t first, uint32_t count, Result* result) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    // The grid is rounded up to whole blocks, so the last block may have spare threads.
    if (i >= count) return;

    uint32_t n = first + i;
    if (isPrime(n)) {
        atomicAdd(&result->count, 1u);
        atomicMin(&result->smallest, n);
        atomicMax(&result->largest, n);
    }
}

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    hipDeviceProp_t prop;
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    if (argc > 1 && strcmp(argv[1], "--info") == 0) {
        printf("INFO %d %s\n", prop.multiProcessorCount, prop.name);
        return 0;
    }

    uint64_t start = argc > 1 ? strtoull(argv[1], nullptr, 10) : 0;
    uint64_t end = argc > 2 ? strtoull(argv[2], nullptr, 10) : 10000000;
    int blockSize = argc > 3 ? atoi(argv[3]) : 256;  // threads per block

    if (start > end || end > MAX_END || blockSize < 1 || blockSize > 1024) {
        fprintf(stderr, "Usage: %s [start] [end] [block_size]\n"
                        "Needs start <= end <= %llu and block_size 1 to 1024\n",
                argv[0], (unsigned long long)MAX_END);
        return 1;
    }

    printf("GPU: %s, %d compute units\n", prop.name, prop.multiProcessorCount);

    Result h_result = {0, UINT32_MAX, 0};  // h_ = host (CPU) memory
    Result* d_result = nullptr;            // d_ = device (GPU) memory
    HIP_CHECK(hipMalloc(&d_result, sizeof(Result)));
    HIP_CHECK(hipMemcpy(d_result, &h_result, sizeof(Result), hipMemcpyHostToDevice));

    auto t0 = std::chrono::steady_clock::now();
    for (uint64_t first = start; first <= end; first += BATCH) {
        uint64_t left = end - first + 1;
        uint32_t count = left < BATCH ? (uint32_t)left : BATCH;
        int blocks = (count + blockSize - 1) / blockSize;  // round up
        countPrimes<<<blocks, blockSize>>>((uint32_t)first, count, d_result);
        HIP_CHECK(hipGetLastError());
        // A launch returns immediately, so wait here for the GPU to finish.
        HIP_CHECK(hipDeviceSynchronize());
    }
    double seconds = secondsSince(t0);

    HIP_CHECK(hipMemcpy(&h_result, d_result, sizeof(Result), hipMemcpyDeviceToHost));
    HIP_CHECK(hipFree(d_result));

    uint64_t primes = h_result.count;
    if (primes == 0) h_result.smallest = 0;

    printf("Primes from %llu to %llu: %llu\n", (unsigned long long)start,
           (unsigned long long)end, (unsigned long long)primes);
    printf("GPU time: %.3f s\n", seconds);
    // worker.py reads this line: count, first prime, last prime, seconds.
    printf("RESULT %llu %u %u %.3f\n", (unsigned long long)primes,
           h_result.smallest, h_result.largest, seconds);

    // Known answers, checked against the sieve in prime_example.py.
    const uint64_t known[][3] = {
        {0, 10000000, 664579},
        {1000000000, 1100000000, 4814936},
        {2000000000, 2100000000, 4664239},
    };
    for (auto& k : known) {
        if (k[0] == start && k[1] == end) {
            bool ok = primes == k[2];
            printf("Check: %s (expected %llu)\n", ok ? "PASS" : "FAIL",
                   (unsigned long long)k[2]);
            return ok ? 0 : 1;
        }
    }
    printf("Check: no known answer stored for this range\n");
    return 0;
}

