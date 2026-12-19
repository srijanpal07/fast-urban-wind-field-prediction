// Sequential CPU reference ("gold") for GroupNorm: two passes, double precision.
#include "groupnorm.h"

#include <cmath>

void groupnorm_cpu(const float* x, const float* weight, const float* bias,
                   float* y, float* mean, float* rstd,
                   int N, int C, int HW, int G, float eps) {
    const int Cg = C / G;
    const long long L = static_cast<long long>(Cg) * HW;
    for (int n = 0; n < N; ++n) {
        for (int g = 0; g < G; ++g) {
            const long long off = (static_cast<long long>(n) * C + static_cast<long long>(g) * Cg) * HW;
            const float* xs = x + off;
            float* ys = y + off;

            double sum = 0.0;
            for (long long i = 0; i < L; ++i) sum += xs[i];
            const double m = sum / static_cast<double>(L);

            double ss = 0.0;
            for (long long i = 0; i < L; ++i) {
                const double d = xs[i] - m;
                ss += d * d;
            }
            const double var = ss / static_cast<double>(L);
            const double r = 1.0 / std::sqrt(var + eps);

            for (int k = 0; k < Cg; ++k) {
                const int c = g * Cg + k;
                const double w = weight ? weight[c] : 1.0;
                const double b = bias ? bias[c] : 0.0;
                for (int j = 0; j < HW; ++j) {
                    const long long i = static_cast<long long>(k) * HW + j;
                    ys[i] = static_cast<float>((xs[i] - m) * r * w + b);
                }
            }
            if (mean) mean[n * G + g] = static_cast<float>(m);
            if (rstd) rstd[n * G + g] = static_cast<float>(r);
        }
    }
}
