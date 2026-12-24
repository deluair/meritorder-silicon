/*
 * meritorder_c.c — Matched pure scalar C baseline (-O3 -fno-tree-vectorize -fno-slp-vectorize)
 *
 * Implements the exact same algorithm, validation, exit codes, aliasing guard,
 * timer boundaries, and MORDOUT1 output format as dist/meritorder_arm64.
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#define MORD_MAGIC    0x3130303044524F4DULL
#define MORDOUT_MAGIC 0x3154554F44524F4DULL
#define MORD_VERSION  1U
#define MAX_G         100000U
#define MAX_H         1000000U
#define MAX_TAU       256U
#define MAX_SHOCK     256U
#define MAX_FUELS     6U
#define FUEL_COAL     2U
#define FUEL_GAS      3U
#define N_METRICS     16U

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL);
}

static inline uint64_t read_timer_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\nmrs %0, CNTVCT_EL0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_timer_freq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, CNTFRQ_EL0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline uint64_t ticks_to_ns_safe(uint64_t ticks, uint64_t freq) {
    if (freq == 0) return 0;
    uint64_t q = ticks / freq;
    uint64_t r = ticks - q * freq;
    return q * 1000000000ULL + (r * 1000000000ULL) / freq;
}

/* Deterministic stable InsertionSort(16) + Bottom-Up MergeSort on index array */
static void stable_sort_indices(uint32_t *idx, uint32_t *tmp, const double *mc, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) idx[i] = i;

    const uint32_t RUN = 16U;
    for (uint32_t start = 0; start < n; start += RUN) {
        uint32_t end = start + RUN;
        if (end > n) end = n;
        for (uint32_t i = start + 1; i < end; i++) {
            uint32_t key_idx = idx[i];
            double key_val = mc[key_idx];
            uint32_t j = i;
            while (j > start && mc[idx[j - 1]] > key_val) {
                idx[j] = idx[j - 1];
                j--;
            }
            idx[j] = key_idx;
        }
    }

    uint32_t *src = idx;
    uint32_t *dst = tmp;
    for (uint32_t width = RUN; width < n; width <<= 1) {
        for (uint32_t left = 0; left < n; left += (width << 1)) {
            uint32_t mid = left + width;
            if (mid > n) mid = n;
            uint32_t right = left + (width << 1);
            if (right > n) right = n;

            uint32_t i = left, j = mid, k = left;
            while (i < mid && j < right) {
                if (mc[src[i]] <= mc[src[j]]) {
                    dst[k++] = src[i++];
                } else {
                    dst[k++] = src[j++];
                }
            }
            while (i < mid) dst[k++] = src[i++];
            while (j < right) dst[k++] = src[j++];
        }
        uint32_t *swap = src;
        src = dst;
        dst = swap;
    }
    if (src != idx) {
        memcpy(idx, src, (size_t)n * sizeof(uint32_t));
    }
}

/* Exact branchless lower_bound on cum_k[1..G] returning first i in 0..G-1 with cum_k[i+1] >= q */
static inline uint32_t bsearch_cum(const double *cum_k1, uint32_t g_cnt, double q) {
    uint32_t lo = 0;
    uint32_t hi = g_cnt - 1;
    while (lo < hi) {
        uint32_t mid = lo + ((hi - lo) >> 1);
        int less = (cum_k1[mid] < q);
        lo = less ? (mid + 1) : lo;
        hi = less ? hi : mid;
    }
    return lo;
}

static int write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, len);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        p += (size_t)w;
        len -= (size_t)w;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;
    const char *in_path = argv[1];
    const char *out_path = argv[2];

    int fd = open(in_path, O_RDONLY);
    if (fd < 0) return 2;
    struct stat st_in;
    if (fstat(fd, &st_in) != 0 || st_in.st_size < 128) {
        close(fd);
        return 2;
    }
    size_t fsize = (size_t)st_in.st_size;
    const uint8_t *raw = (const uint8_t *)mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (raw == MAP_FAILED) return 2;

    /* Check aliasing before O_TRUNC */
    if (strcmp(in_path, out_path) == 0) {
        munmap((void *)raw, fsize);
        return 4;
    }
    struct stat st_out;
    if (stat(out_path, &st_out) == 0 && st_out.st_dev == st_in.st_dev && st_out.st_ino == st_in.st_ino) {
        munmap((void *)raw, fsize);
        return 4;
    }

    uint64_t magic = 0;
    uint32_t version = 0, G = 0, H = 0, n_tau = 0, n_shock = 0, n_fuels = 0;
    double voll = 0.0, dk = 0.0, firm_share = 0.0;
    double base_fp[MAX_FUELS];
    memcpy(&magic, raw + 0, 8);
    memcpy(&version, raw + 8, 4);
    memcpy(&G, raw + 12, 4);
    memcpy(&H, raw + 16, 4);
    memcpy(&n_tau, raw + 20, 4);
    memcpy(&n_shock, raw + 24, 4);
    memcpy(&n_fuels, raw + 28, 4);
    memcpy(&voll, raw + 32, 8);
    memcpy(&dk, raw + 40, 8);
    memcpy(&firm_share, raw + 48, 8);
    memcpy(base_fp, raw + 64, sizeof(base_fp));

    if (magic != MORD_MAGIC || version != MORD_VERSION ||
        G == 0 || G > MAX_G || H == 0 || H > MAX_H ||
        n_tau == 0 || n_tau > MAX_TAU || n_shock == 0 || n_shock > MAX_SHOCK ||
        n_fuels == 0 || n_fuels > MAX_FUELS) {
        return 3;
    }
    if (!is_finite_f64(voll) || !(voll > 0.0) ||
        !is_finite_f64(dk) || !(dk > 0.0) ||
        !is_finite_f64(firm_share) || firm_share < 0.0 || firm_share > 1.0) {
        return 3;
    }
    for (uint32_t f = 0; f < MAX_FUELS; f++) {
        if (!is_finite_f64(base_fp[f]) || base_fp[f] < 0.0) return 3;
    }

    uint64_t fid_bytes = ((uint64_t)(G + 1U) & ~1ULL) * 4ULL;
    uint64_t expected = 128ULL + 32ULL * (uint64_t)G + fid_bytes +
                        16ULL * (uint64_t)H + 8ULL * (uint64_t)n_tau + 16ULL * (uint64_t)n_shock;
    if ((uint64_t)fsize != expected) return 3;

    size_t off = 128;
    const double *cap = (const double *)(raw + off); off += 8ULL * G;
    const double *hr = (const double *)(raw + off); off += 8ULL * G;
    const double *vom = (const double *)(raw + off); off += 8ULL * G;
    const double *co2 = (const double *)(raw + off); off += 8ULL * G;
    const uint32_t *fid = (const uint32_t *)(raw + off); off += (size_t)fid_bytes;
    const double *dem = (const double *)(raw + off); off += 8ULL * H;
    const double *vre = (const double *)(raw + off); off += 8ULL * H;
    const double *tau_grid = (const double *)(raw + off); off += 8ULL * n_tau;
    const double *gas_mult = (const double *)(raw + off); off += 8ULL * n_shock;
    const double *vre_mult = (const double *)(raw + off);

    /* Strict NaN + +/-Inf + domain validation */
    for (uint32_t i = 0; i < G; i++) {
        if (!is_finite_f64(cap[i]) || !(cap[i] > 0.0) ||
            !is_finite_f64(hr[i]) || hr[i] < 0.0 ||
            !is_finite_f64(vom[i]) || vom[i] < 0.0 ||
            !is_finite_f64(co2[i]) || co2[i] < 0.0 ||
            fid[i] >= n_fuels) {
            return 7;
        }
    }
    double total_gross_demand = 0.0;
    for (uint32_t t = 0; t < H; t++) {
        if (!is_finite_f64(dem[t]) || dem[t] < 0.0 ||
            !is_finite_f64(vre[t]) || vre[t] < 0.0) {
            return 7;
        }
        total_gross_demand += dem[t];
    }
    for (uint32_t a = 0; a < n_tau; a++) {
        if (!is_finite_f64(tau_grid[a]) || tau_grid[a] < 0.0) return 7;
    }
    for (uint32_t b = 0; b < n_shock; b++) {
        if (!is_finite_f64(gas_mult[b]) || gas_mult[b] < 0.0 ||
            !is_finite_f64(vre_mult[b]) || vre_mult[b] < 0.0) {
            return 7;
        }
    }

    /* Allocate scratchpad + output buffer via mmap */
    uint64_t g1 = (uint64_t)G + 1ULL;
    size_t scratch_bytes = (size_t)(12ULL * g1 * 8ULL + 2ULL * g1 * 4ULL + 3ULL * ((uint64_t)H + 2ULL) * 8ULL + 4096ULL);
    uint8_t *scratch = (uint8_t *)mmap(NULL, scratch_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (scratch == MAP_FAILED) return 6;

    size_t sc_off = 0;
    double *mc0 = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *mc = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *s_mc = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *s_co2 = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *s_is_coal = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *s_is_gas = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *cum_k = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *cum_c = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *cum_e = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *cum_coal = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *cum_gas = (double *)(scratch + sc_off); sc_off += g1 * 8ULL;
    double *q_net = (double *)(scratch + sc_off); sc_off += ((uint64_t)H + 2ULL) * 8ULL;
    double *q_plus = (double *)(scratch + sc_off); sc_off += ((uint64_t)H + 2ULL) * 8ULL;
    double *vre_srv = (double *)(scratch + sc_off); sc_off += ((uint64_t)H + 2ULL) * 8ULL;
    uint32_t *idx_arr = (uint32_t *)(scratch + sc_off); sc_off += ((uint64_t)G + 1ULL) * 4ULL;
    uint32_t *tmp_arr = (uint32_t *)(scratch + sc_off);

    uint64_t n_scen = (uint64_t)n_tau * (uint64_t)n_shock;
    size_t out_bytes = (size_t)(64ULL + n_scen * N_METRICS * 8ULL + 16ULL * H + 24ULL * G);
    uint8_t *out_buf = (uint8_t *)mmap(NULL, out_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (out_buf == MAP_FAILED) return 6;

    double *out_scen = (double *)(out_buf + 64);
    double *out_h_price = out_scen + n_scen * N_METRICS;
    double *out_h_lerner = out_h_price + H;
    double *out_s_cum = out_h_lerner + H;
    double *out_s_mc = out_s_cum + G;
    double *out_s_fid = out_s_mc + G;

    double inv_h = 1.0 / (double)H;
    double inv_dk = 1.0 / dk;
    double inv_1e6 = 1e-6;
    double inv_1e3 = 1e-3;

    /* ---------------- TIMED COMPUTE CORE ---------------- */
    uint64_t t0 = read_timer_ticks();

    for (uint32_t b = 0; b < n_shock; b++) {
        double fp[MAX_FUELS];
        for (uint32_t f = 0; f < MAX_FUELS; f++) fp[f] = base_fp[f];
        fp[FUEL_GAS] *= gas_mult[b];

        for (uint32_t i = 0; i < G; i++) {
            mc0[i] = hr[i] * fp[fid[i]] + vom[i];
        }

        double vm = vre_mult[b];
        for (uint32_t t = 0; t < H; t++) {
            double vs = vm * vre[t];
            double q = dem[t] - vs;
            if (q < 0.0) q = 0.0;
            q_net[t] = q;
            q_plus[t] = q + dk;
            vre_srv[t] = (vs < dem[t]) ? vs : dem[t];
        }

        for (uint32_t a = 0; a < n_tau; a++) {
            double tau = tau_grid[a];
            for (uint32_t i = 0; i < G; i++) {
                mc[i] = mc0[i] + tau * co2[i];
            }

            stable_sort_indices(idx_arr, tmp_arr, mc, G);

            cum_k[0] = 0.0;
            cum_c[0] = 0.0;
            cum_e[0] = 0.0;
            cum_coal[0] = 0.0;
            cum_gas[0] = 0.0;
            double rk = 0.0, rc = 0.0, re = 0.0, rcoal = 0.0, rgas = 0.0;
            for (uint32_t i = 0; i < G; i++) {
                uint32_t u = idx_arr[i];
                double k_u = cap[u];
                double m_u = mc[u];
                double e_u = co2[u];
                uint32_t fu = fid[u];
                double ic = (fu == FUEL_COAL) ? 1.0 : 0.0;
                double ig = (fu == FUEL_GAS) ? 1.0 : 0.0;
                s_mc[i] = m_u;
                s_co2[i] = e_u;
                s_is_coal[i] = ic;
                s_is_gas[i] = ig;
                rk += k_u;
                rc += k_u * m_u;
                re += k_u * e_u;
                rcoal += k_u * ic;
                rgas += k_u * ig;
                cum_k[i + 1] = rk;
                cum_c[i + 1] = rc;
                cum_e[i + 1] = re;
                cum_coal[i + 1] = rcoal;
                cum_gas[i + 1] = rgas;
            }
            double s_max = cum_k[G];
            const double *cum_k1 = cum_k + 1;

            double sum_p = 0.0, sum_pay = 0.0, peak_p = 0.0;
            double sum_cost = 0.0, sum_co2 = 0.0, sum_ps = 0.0;
            double sum_vre_rev = 0.0, sum_unmet = 0.0, scar_cnt = 0.0;
            double sum_slope = 0.0, sum_lerner = 0.0, peak_lerner = 0.0;
            double sum_coal = 0.0, sum_gas = 0.0, sum_srv = 0.0;
            int save_base = (a == 0 && b == 0);

            for (uint32_t t = 0; t < H; t++) {
                double q = q_net[t];
                double qp = q_plus[t];
                double dt = dem[t];
                double p = 0.0, cost = 0.0, em = 0.0, srv = 0.0, unm = 0.0, cmw = 0.0, gmw = 0.0;

                if (q > 0.0) {
                    if (q > s_max) {
                        p = voll;
                        cost = cum_c[G];
                        em = cum_e[G];
                        srv = s_max;
                        unm = q - s_max;
                        cmw = cum_coal[G];
                        gmw = cum_gas[G];
                        scar_cnt += 1.0;
                    } else {
                        uint32_t idx = bsearch_cum(cum_k1, G, q);
                        double delta = q - cum_k[idx];
                        p = s_mc[idx];
                        cost = cum_c[idx] + delta * p;
                        em = cum_e[idx] + delta * s_co2[idx];
                        srv = q;
                        cmw = cum_coal[idx] + delta * s_is_coal[idx];
                        gmw = cum_gas[idx] + delta * s_is_gas[idx];
                    }
                }

                double pp = 0.0;
                if (qp > 0.0) {
                    if (qp > s_max) {
                        pp = voll;
                    } else {
                        uint32_t idxp = bsearch_cum(cum_k1, G, qp);
                        pp = s_mc[idxp];
                    }
                }

                double slope = (pp - p) * inv_dk;
                double lerner = 0.0;
                if (p > 0.0 && q > 0.0) {
                    lerner = (firm_share * q * slope) / p;
                    if (lerner > 1.0) lerner = 1.0;
                }

                double pay = p * dt;
                double ps = p * srv - cost;
                sum_p += p;
                sum_pay += pay;
                if (p > peak_p) peak_p = p;
                sum_cost += cost;
                sum_co2 += em;
                sum_ps += ps;
                sum_vre_rev += p * vre_srv[t];
                sum_unmet += unm;
                sum_slope += slope;
                sum_lerner += lerner;
                if (lerner > peak_lerner) peak_lerner = lerner;
                sum_coal += cmw;
                sum_gas += gmw;
                sum_srv += srv;

                if (save_base) {
                    out_h_price[t] = p;
                    out_h_lerner[t] = lerner;
                }
            }

            if (save_base) {
                for (uint32_t i = 0; i < G; i++) {
                    out_s_cum[i] = cum_k[i + 1];
                    out_s_mc[i] = s_mc[i];
                    out_s_fid[i] = (double)fid[idx_arr[i]];
                }
            }

            double *dst = out_scen + ((uint64_t)a * n_shock + b) * N_METRICS;
            dst[0] = sum_p * inv_h;
            dst[1] = (total_gross_demand > 0.0) ? (sum_pay / total_gross_demand) : 0.0;
            dst[2] = peak_p;
            dst[3] = sum_cost * inv_1e6;
            dst[4] = sum_co2 * inv_1e6;
            dst[5] = sum_ps * inv_1e6;
            dst[6] = sum_pay * inv_1e6;
            dst[7] = sum_vre_rev * inv_1e6;
            dst[8] = sum_unmet * inv_1e3;
            dst[9] = scar_cnt;
            dst[10] = (sum_slope * inv_h) * 1000.0;
            dst[11] = sum_lerner * inv_h;
            dst[12] = peak_lerner;
            dst[13] = sum_coal * inv_1e6;
            dst[14] = sum_gas * inv_1e6;
            dst[15] = sum_srv * inv_1e6;
        }
    }

    uint64_t t1 = read_timer_ticks();
    uint64_t freq = read_timer_freq();
    uint64_t ticks = t1 - t0;
    uint64_t compute_ns = ticks_to_ns_safe(ticks, freq);

    uint64_t out_magic = MORDOUT_MAGIC;
    uint32_t zero32 = 0;
    uint64_t zero64 = 0;
    memcpy(out_buf + 0, &out_magic, 8);
    memcpy(out_buf + 8, &version, 4);
    memcpy(out_buf + 12, &G, 4);
    memcpy(out_buf + 16, &H, 4);
    memcpy(out_buf + 20, &n_tau, 4);
    memcpy(out_buf + 24, &n_shock, 4);
    memcpy(out_buf + 28, &zero32, 4);
    memcpy(out_buf + 32, &ticks, 8);
    memcpy(out_buf + 40, &freq, 8);
    memcpy(out_buf + 48, &compute_ns, 8);
    memcpy(out_buf + 56, &zero64, 8);

    int ofd = open(out_path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (ofd < 0) return 4;
    if (write_all(ofd, out_buf, out_bytes) != 0) {
        close(ofd);
        return 5;
    }
    close(ofd);

    printf("MORD_C_SCALAR ok G=%u H=%u S=%llu ticks=%llu freq=%llu ns=%llu\n",
           G, H, (unsigned long long)n_scen,
           (unsigned long long)ticks, (unsigned long long)freq, (unsigned long long)compute_ns);
    return 0;
}
