// Public metric definition. Risk columns are stored contiguously (row-major models x patients).
#include <stdint.h>
#include <math.h>
void cindex_many(int n, int models, const double *time, const double *event,
                 const double *risk, double *out) {
    for (int k = 0; k < models; ++k) {
        const double *r = risk + (int64_t) k*n;
        int64_t total = 0, points = 0;
        for (int i = 0; i < n; ++i) {
            if (event[i] == 0) continue;
            for (int j = 0; j < n; ++j) {
                if (time[i] < time[j] || (time[i] == time[j] && event[j] == 0)) {
                    total++;
                    points += 2*(r[i] > r[j]) + (r[i] == r[j]);
                }
            }
        }
        out[k] = total ? (double)points/(2*total) : NAN;
    }
}
