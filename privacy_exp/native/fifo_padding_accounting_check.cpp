// New regression for the observed T52 tail accounting failure; public bytes only.
#include "fifo_padding_accounting.hpp"
#include <iostream>
#include <vector>

void check(uint64_t vm, uint64_t minimum, uint64_t grant, int tail, uint64_t seeks, bool accepted) {
    int fds[2];
    if (pipe2(fds, O_NONBLOCK | O_CLOEXEC)) throw std::runtime_error("pipe setup");
    std::vector<char> data(tail, 'P');
    if (tail && write(fds[1], data.data(), data.size()) != tail) throw std::runtime_error("public fixture write");
    close(fds[1]);
    bool passed = false;
    try { passed = privacy::discard_granted_padding(fds[0], vm, minimum, grant, seeks) == uint64_t(tail); }
    catch (const std::runtime_error&) {}
    close(fds[0]);
    if (passed != accepted) throw std::runtime_error("FIFO accounting regression");
}

int main() {
    // Recorded failure: actual read 11,105,662; whole grant 11,106,786.
    const uint64_t minimum = 18 + ((231348ULL * 3 + 100) / 101) * 101 * 16;
    check(11105662, minimum, 11106786, 1124, 0, true);
    check(11106786, minimum, 11106786, 0, 0, true);
    check(11105662, minimum, 11106786, 1123, 0, false);
    check(11105662, minimum, 11106786, 1125, 0, false);
    check(minimum - 1, minimum, 11106786, 0, 0, false);
    check(11106787, minimum, 11106786, 0, 0, false);
    check(11105662, minimum, 11106786, 1124, 1, false);
    std::cout << "{\"PASS\":true,\"cases\":7,\"formal_material_used\":false,\"crypto_executed\":false}\n";
}
