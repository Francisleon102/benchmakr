/*
parallel_sort.c
OpenMP parallel sorting — called from Python via ctypes.
CPT S 350 — Francis Njoku

Compile:
    gcc -O3 -fopenmp -shared -fPIC -o parallel_sort.so parallel_sort.c

Strategy: divide array into chunks equal to thread count,
sort each chunk in parallel with OpenMP, then merge.
*/

#include <stdlib.h>
#include <string.h>
#include <omp.h>

/* ── Comparison for qsort ──────────────────────────────────────── */
static int cmp_int(const void* a, const void* b) {
    long long x = *(long long*)a;
    long long y = *(long long*)b;
    return (x > y) - (x < y);
}

/* ── Merge two sorted subarrays into out ───────────────────────── */
static void merge(long long* left,  int left_n,
                  long long* right, int right_n,
                  long long* out) {
    int i = 0, j = 0, k = 0;
    while (i < left_n && j < right_n) {
        if (left[i] <= right[j]) out[k++] = left[i++];
        else                     out[k++] = right[j++];
    }
    while (i < left_n)  out[k++] = left[i++];
    while (j < right_n) out[k++] = right[j++];
}

/*
parallel_sort:
    arr     — input/output array (sorted in place)
    n       — number of elements
    n_threads — number of OpenMP threads to use
*/
void parallel_sort(long long* arr, int n, int n_threads) {
    if (n <= 0 || n_threads <= 0) return;
    if (n_threads > n) n_threads = n;

    /* Allocate temp buffer for merge phase */
    long long* tmp = (long long*)malloc(n * sizeof(long long));
    if (!tmp) {
        /* fallback to serial if malloc fails */
        qsort(arr, n, sizeof(long long), cmp_int);
        return;
    }

    int chunk = n / n_threads;

    /* Phase 1: sort each chunk in parallel */
    #pragma omp parallel for num_threads(n_threads) schedule(static)
    for (int t = 0; t < n_threads; t++) {
        int start = t * chunk;
        int end   = (t == n_threads - 1) ? n : start + chunk;
        qsort(arr + start, end - start, sizeof(long long), cmp_int);
    }

    /* Phase 2: pairwise merge tree.
       Within each level the pairwise merges are independent — run them
       in parallel across threads. Levels themselves are sequential
       (inherent serial fraction shrinks as 1/2 each level). */
    int active = n_threads;
    long long* src = arr;
    long long* dst = tmp;

    int* starts = (int*)malloc((n_threads + 1) * sizeof(int));
    for (int t = 0; t <= n_threads; t++)
        starts[t] = (t < n_threads) ? t * chunk : n;
    starts[n_threads] = n;

    while (active > 1) {
        int n_pairs  = active / 2;
        int has_odd  = active % 2;
        int new_active = n_pairs + has_odd;

        int* new_starts = (int*)malloc((new_active + 1) * sizeof(int));
        new_starts[0] = 0;
        for (int i = 0; i < n_pairs; i++)
            new_starts[i + 1] = starts[2*i + 2];
        if (has_odd)
            new_starts[new_active] = starts[active];

        /* All pairwise merges at this level run concurrently.
           Each merge writes to a disjoint region of dst — no false sharing
           at this granularity (segments are MB-scale). */
        #pragma omp parallel for num_threads(n_threads) schedule(dynamic)
        for (int i = 0; i < n_pairs; i++) {
            int s1 = starts[2*i],     e1 = starts[2*i + 1];
            int s2 = starts[2*i + 1], e2 = starts[2*i + 2];
            merge(src + s1, e1 - s1,
                  src + s2, e2 - s2,
                  dst + s1);
        }
        if (has_odd) {
            int s = starts[active - 1];
            memcpy(dst + s, src + s,
                   (starts[active] - s) * sizeof(long long));
        }

        long long* swap = src; src = dst; dst = swap;
        free(starts);
        starts = new_starts;
        active = new_active;
    }

    /* copy back to arr if result ended up in tmp */
    if (src != arr) memcpy(arr, src, n * sizeof(long long));

    free(tmp);
    free(starts);
}
