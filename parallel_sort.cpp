/*
parallel_sort.cpp
Parallel sorting via libstdc++ parallel STL — much faster than the
hand-rolled qsort+merge pipeline. Inlined integer compare, multi-way
merge, OpenMP-backed under the hood.

CPT S 350 — Francis Njoku

Compile:
    g++ -O3 -fopenmp -shared -fPIC -o parallel_sort.so parallel_sort.cpp
*/

#include <parallel/algorithm>
#include <omp.h>
#include <cstdlib>
#include <cstring>

extern "C" {

/* int64 path — primary, matches existing ABI. */
void parallel_sort(long long* arr, int n, int n_threads) {
    if (n <= 0 || n_threads <= 0) return;
    omp_set_num_threads(n_threads);
    __gnu_parallel::sort(arr, arr + n);
}

/* int32 path — narrower, useful when caller pre-converts. */
void parallel_sort32(int* arr, int n, int n_threads) {
    if (n <= 0 || n_threads <= 0) return;
    omp_set_num_threads(n_threads);
    __gnu_parallel::sort(arr, arr + n);
}

}
