// Can a READ-ONLY file mapping be page-locked with 2 MiB THP and DMA'd from directly on Linux?
//
// On Windows/WDDM, cudaDevAttrHostRegisterReadOnlySupported = 0, forcing a read-write mapping
// and 4 KiB PTEs. On Linux/NixOS with NVIDIA's native kernel module:
//   1. open(O_RDONLY) + mmap(PROT_READ, MAP_SHARED) keeps pages clean in the OS page cache
//   2. madvise(MADV_HUGEPAGE) backs experts.hot with 2 MiB Transparent Huge Pages (512x fewer IOTLB entries)
//   3. cudaHostRegister(..., cudaHostRegisterPortable | cudaHostRegisterReadOnly) locks pages for
//      direct 1-pass PCIe DMA into VRAM with zero staging memcpy.
//
// Build: nvcc -O3 -arch=sm_120 scratchpad/pinmap.cu -o scratchpad/pinmap
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cuda_runtime.h>

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: pinmap <GiB> <path-to-a-large-file>\n");
        return 1;
    }
    const char* path = argv[2];
    size_t want = (size_t)(atof(argv[1]) * (double)(1ull << 30)) & ~4095ull;

    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { perror("open O_RDONLY failed"); return 1; }

    struct stat st{};
    if (fstat(fd, &st) == 0 && (size_t)st.st_size < want) {
        want = (size_t)st.st_size & ~4095ull;
    }

    void* base = mmap(nullptr, want, PROT_READ, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) { perror("mmap PROT_READ failed"); close(fd); return 1; }
#ifdef MADV_HUGEPAGE
    (void)madvise(base, want, MADV_HUGEPAGE);
#endif
    (void)posix_fadvise(fd, 0, (off_t)want, POSIX_FADV_SEQUENTIAL);
    printf("mapped %.2f GiB read-only at %p (MADV_HUGEPAGE requested)\n", want / 1073741824.0, base);

    auto t0 = std::chrono::steady_clock::now();
    volatile unsigned char sink = 0;
    for (size_t o = 0; o < want; o += 4096) sink ^= ((const unsigned char*)base)[o];
    (void)sink;
    printf("prefaulted in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    t0 = std::chrono::steady_clock::now();
    const char* mode = "cudaHostRegisterPortable | cudaHostRegisterReadOnly";
    cudaError_t e = cudaHostRegister(base, want, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        mode = "cudaHostRegisterPortable";
        e = cudaHostRegister(base, want, cudaHostRegisterPortable);
    }
    double reg = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (e != cudaSuccess) {
        printf("cudaHostRegister FAILED: %s (check 'ulimit -l' == unlimited)\n", cudaGetErrorString(e));
        munmap(base, want);
        close(fd);
        return 2;
    }
    printf("cudaHostRegister (%s) OK in %.2f s\n", mode, reg);

    void* dev = nullptr;
    if (cudaMalloc(&dev, 256ull << 20) != cudaSuccess) {
        printf("cudaMalloc failed\n");
        cudaHostUnregister(base);
        munmap(base, want);
        close(fd);
        return 3;
    }
    const size_t SZ = 626 * 1024;
    t0 = std::chrono::steady_clock::now();
    long long n = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.0) {
        for (int r = 0; r < 32; r++) {
            size_t off = ((n + r) * 7919 * SZ) % (want - SZ);
            cudaMemcpyAsync((char*)dev + ((n + r) % 256) * SZ, (const char*)base + off, SZ,
                            cudaMemcpyHostToDevice, cudaStreamPerThread);
        }
        cudaStreamSynchronize(cudaStreamPerThread);
        n += 32;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("DMA from read-only registered file mapping: %.2f GB/s\n", n * (double)SZ / dt / 1e9);

    cudaFree(dev);
    cudaHostUnregister(base);
    munmap(base, want);
    close(fd);
    return 0;
}
