// Account for explicit disposal of a granted FIFO tail after the original VM exits.
#pragma once
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>
#include <cerrno>
#include <cstdint>
#include <chrono>
#include <stdexcept>
#include <string>

namespace privacy {
struct KeptFifo {
    int fd;
    explicit KeptFifo(const std::string& path) : fd(open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC)) {
        if (fd < 0) throw std::runtime_error("cannot retain own FIFO tail");
    }
    ~KeptFifo() { if (fd >= 0) close(fd); }
    KeptFifo(const KeptFifo&) = delete;
    KeptFifo& operator=(const KeptFifo&) = delete;
};

inline uint64_t discard_granted_padding(int fd, uint64_t vm_bytes, uint64_t minimum_vm_bytes,
                                      uint64_t granted_bytes, uint64_t seeks) {
    if (seeks || vm_bytes < minimum_vm_bytes || vm_bytes > granted_bytes)
        throw std::runtime_error("actual VM read/seek count outside granted logical buffers");
    uint64_t discarded = 0;
    char buffer[4096];
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    for (;;) {
        // Read until actual writer EOF; even one byte beyond the grant is rejected.
        ssize_t n = read(fd, buffer, sizeof(buffer));
        if (n > 0) {
            discarded += uint64_t(n);
            if (discarded > granted_bytes - vm_bytes)
                throw std::runtime_error("FIFO exceeds the one-use grant");
        } else if (n == 0) {
            if (discarded != granted_bytes - vm_bytes)
                throw std::runtime_error("FIFO grant ended before exact tail disposal");
            return discarded;
        } else if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            throw std::runtime_error("FIFO padding read failed");
        }
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("FIFO padding writer EOF deadline");
        if (n < 0) {
            struct pollfd wait {fd, POLLIN | POLLHUP, 0};
            poll(&wait, 1, 20);
        }
    }
}
}
