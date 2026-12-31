// Five-point Dirichlet matrix. Independent band elimination, then CSC solves.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    int *ptr, *row;
    double *val;
} Csc;

static Csc triangle(int n, int side, const double *band, int lower) {
    Csc t = {calloc(n+1, sizeof(int)), malloc((size_t)n*side*sizeof(int)),
             malloc((size_t)n*side*sizeof(double))};
    if (!t.ptr || !t.row || !t.val) exit(2);
    int pos = 0;
    for (int j = 0; j < n; ++j) {
        int start = lower ? j+1 : (j < side ? 0 : j-side);
        int end = lower ? (j+side < n ? j+side+1 : n) : j;
        for (int i = start; i < end; ++i) {
            double v = band[i*(2*side+1)+side+j-i];
            if (v != 0) {
                t.row[pos] = i;
                t.val[pos++] = v;
            }
        }
        t.ptr[j+1] = pos;
    }
    return t;
}

static uint64_t now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec*1000000000 + ts.tv_nsec;
}

static void solve(int n, Csc l, Csc u, const double *diag, double *x) {
    for (int j = 0; j < n; ++j) {
        double v = x[j];
        for (int k = l.ptr[j]; k < l.ptr[j+1]; ++k)
            x[l.row[k]] -= l.val[k]*v;
    }
    for (int j = n-1; j >= 0; --j) {
        double v = (x[j] /= diag[j]);
        if (!isfinite(v)) exit(3);
        for (int k = u.ptr[j]; k < u.ptr[j+1]; ++k)
            x[u.row[k]] -= u.val[k]*v;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) return 1;
    int s = atoi(argv[1]), runs = atoi(argv[2]), batch = atoi(argv[3]);
    if (s < 2 || s > 512 || runs < 1 || runs > 10000 || batch < 1) return 1;
    int n = s*s, stride = 2*s+1;
    double *a = calloc((size_t)n*stride, sizeof(double));
    double *diag = malloc(n*sizeof(double)), *rhs = malloc(n*sizeof(double));
    double *x = malloc(n*sizeof(double));
    if (!a || !diag || !rhs || !x) return 2;
    for (int i = 0; i < n; ++i) {
        int r = i/s, c = i%s, k = i*stride+s;
        a[k] = 4;
        if (r) a[k-s] = -1;
        if (r+1 < s) a[k+s] = -1;
        if (c) a[k-1] = -1;
        if (c+1 < s) a[k+1] = -1;
        rhs[i] = 2*((r+1)*(s-r)+(c+1)*(s-c));
    }
    // SPD, so natural elimination needs no row interchanges.
    for (int k = 0; k < n; ++k) {
        int end = k+s < n ? k+s+1 : n;
        diag[k] = a[k*stride+s];
        for (int i = k+1; i < end; ++i) {
            double *row = a+i*stride+s-i;
            double m = (row[k] /= diag[k]);
            for (int j = k+1; j < end; ++j)
                row[j] -= m*a[k*stride+s+j-k];
        }
    }
    Csc l = triangle(n,s,a,1), u = triangle(n,s,a,0);
    free(a);
    for (int run = -2; run < runs; ++run) {
        uint64_t start = now();
        for (int b = 0; b < batch; ++b) {
            memcpy(x,rhs,n*sizeof(double));
            solve(n,l,u,diag,x);
            __asm__ volatile("" : : "r"(x) : "memory");
        }
        uint64_t elapsed = now()-start;
        if (run >= 0) printf("%llu\n",(unsigned long long)elapsed);
    }
    printf("%d\n",l.ptr[n]+u.ptr[n]+2*n);
    for (int i = 0; i < n; ++i) printf("%.17e\n",x[i]);
    free(l.ptr); free(l.row); free(l.val);
    free(u.ptr); free(u.row); free(u.val);
    free(diag); free(rhs); free(x);
    return 0;
}
