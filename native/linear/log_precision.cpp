// Change diagnostic formatting only. No protocol/counter/transport interposition.
#include <iostream>
namespace { struct ExactLogPrecision {
    ExactLogPrecision() { std::cerr.precision(17); }
} exact_log_precision; }
