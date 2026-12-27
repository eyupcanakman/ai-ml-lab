// ESP32 (WROOM-32) inference for the network-expert model: 5 layers, dim 64, 4 fetch layers.
// The device holds the small weights (int8, flash) and computes everything; for each token and each
// fetch layer it picks 64 expert ids (product keys), sends them (fetch_send) and reads the up/down rows
// back (fetch_recv). Without NET the rows come from the flash data file; with NET (ESP_NET=1 build) each
// layer is one TCP request to the row server. In one-request mode (cfg route_from >= 0) all fetch layers
// are routed at block route_from and their requests leave together; each reply is read only when its
// layer needs it, so the rows travel while the chip computes.
// Output on the serial port: one line per token, then RESULT (match against the NumPy reference) and DONE.
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "esp_timer.h"
#include "esp_cpu.h"
#include "esp_private/esp_clk.h"
#ifdef NET
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#ifndef SERVER_IP
#define SERVER_IP "192.168.0.100"  // example, set to your row server's address
#endif
static EventGroupHandle_t net_ev;
static int net_sock = -1;
#ifdef NET_UDP
static int usock = -1;
#define UDP_QUIET_MS 15  // an incomplete layer with no datagram for this long gets its missing chunks re-requested
#define CH (1320 / RB)   // rows per reply datagram: 10 of 132 bytes (8-bit rows) or 19 of 68 (4-bit), + 8-byte header
#endif
static void net_event(void *a, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && (id == WIFI_EVENT_STA_START || id == WIFI_EVENT_STA_DISCONNECTED)) esp_wifi_connect();
    else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) xEventGroupSetBits(net_ev, 1);
}
// joins the WiFi saved in NVS by the wifitest firmware (never compiled in or printed), power save off
static int net_up(void) {
    nvs_flash_init();
    nvs_handle_t hh; char ssid[33], pass[65]; size_t a = 33, b = 65;
    if (nvs_open("wifi", NVS_READONLY, &hh) != ESP_OK || nvs_get_str(hh, "ssid", ssid, &a) != ESP_OK ||
        nvs_get_str(hh, "pass", pass, &b) != ESP_OK) { printf("ERROR no saved wifi\n"); return 0; }
    nvs_close(hh);
    net_ev = xEventGroupCreate();
    esp_netif_init(); esp_event_loop_create_default(); esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT(); esp_wifi_init(&cfg);
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, net_event, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, net_event, NULL);
    wifi_config_t wc = {0};
    memcpy(wc.sta.ssid, ssid, strlen(ssid)); memcpy(wc.sta.password, pass, strlen(pass));
    esp_wifi_set_mode(WIFI_MODE_STA); esp_wifi_set_config(WIFI_IF_STA, &wc); esp_wifi_start();
    if (!(xEventGroupWaitBits(net_ev, 1, 0, 1, pdMS_TO_TICKS(30000)) & 1)) { printf("ERROR no wifi\n"); return 0; }
    esp_wifi_set_ps(WIFI_PS_NONE);
    wifi_ap_record_t ap; esp_wifi_sta_get_ap_info(&ap);
    net_sock = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in sa = {.sin_family = AF_INET, .sin_port = htons(9500)};
    inet_pton(AF_INET, SERVER_IP, &sa.sin_addr);
    if (connect(net_sock, (struct sockaddr *)&sa, sizeof sa)) { printf("ERROR connect\n"); return 0; }
    int one = 1; setsockopt(net_sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    printf("network: wifi rssi %d dBm, power save off, row server " SERVER_IP ":9500\n", ap.rssi);
#ifdef NET_UDP
    usock = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in ua = {.sin_family = AF_INET, .sin_port = htons(9501)};
    inet_pton(AF_INET, SERVER_IP, &ua.sin_addr);
    if (usock < 0 || connect(usock, (struct sockaddr *)&ua, sizeof ua)) { printf("ERROR udp\n"); return 0; }
    struct timeval tv = {.tv_sec = 0, .tv_usec = 2000};
    setsockopt(usock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    printf("one-request replies over UDP :9501 (resend after %d ms without data)\n", UDP_QUIET_MS);
#endif
    return 1;
}
#endif

// cycle counters per part of the work (240 MHz: 240,000 cycles = 1 ms)
enum { T_ATT, T_FFN, T_RQ, T_RK, T_RG, T_FETCH, T_EXP, T_HEAD, T_N };
static const char *TNAME[T_N] = {"attention", "dense feed-forward", "routing: query", "routing: subkeys", "routing: grid top-k",
                                 "row lookup", "expert math", "output head"};
static uint64_t tcyc[T_N];
static uint32_t tmark;
#define TSTART() (tmark = esp_cpu_get_cycle_count())
#define TSTOP(k) (tcyc[k] += (uint32_t)(esp_cpu_get_cycle_count() - tmark))

#ifdef G2  // Goal 2 build: wide models, many experts per layer (costs static RAM, so not in the Goal 1 build)
#define DMAX 256   // max model width (read from the data file: dim, heads, kv heads)
#define LMAX 16    // max layers
#define KMAX 512   // max experts per fetch
#else
#define DMAX 128
#define LMAX 8
#define KMAX 256
#endif
static int D, NH, NKV, HD;
#define W 128      // KV ring window
#define HMAX 512   // max dense FFN hidden
#define V 512
#define PKSUB 256
#define PKDIM 32
#define TOPK 32

typedef struct { char name[24]; uint32_t off, bytes; } ent_t;
static const uint8_t *base;
static const ent_t *tab;
static uint32_t nent;

static const void *blk(const char *n, uint32_t *bytes) {
    for (uint32_t i = 0; i < nent; i++)
        if (strcmp(tab[i].name, n) == 0) {
            if (bytes) *bytes = tab[i].bytes;
            return base + tab[i].off;
        }
    printf("ERROR missing block %s\n", n);
    abort();
}
static const void *blk_opt(const char *n, uint32_t *bytes) {  // NULL when the block is absent
    for (uint32_t i = 0; i < nent; i++)
        if (strcmp(tab[i].name, n) == 0) { if (bytes) *bytes = tab[i].bytes; return base + tab[i].off; }
    return NULL;
}
static const void *blkf(const char *fmt, int l, uint32_t *bytes) {
    char n[24];
    snprintf(n, sizeof n, fmt, l);
    return blk(n, bytes);
}

typedef struct { const int8_t *q; const float *s; const float *f; int rows, cols; } q8_t;  // f: fp32 rows (fp32 builds), else int8 q + scale s
static q8_t q8(const char *fmt, int l, int cols) {
    char n[24];
    uint32_t b;
    q8_t m;
    snprintf(n, sizeof n, fmt, l);
    size_t k = strlen(n);
    m.cols = cols; m.q = NULL; m.s = NULL;
    strcpy(n + k, ".f");
    m.f = blk_opt(n, &b);
    if (m.f) { m.rows = b / (4 * cols); return m; }
    strcpy(n + k, ".q");
    m.q = blk(n, &b);
    m.rows = b / cols;
    strcpy(n + k, ".s");
    m.s = blk(n, NULL);
    return m;
}
static void matvec(const q8_t *m, const float *x, float *y) {
    if (m->f) {
        for (int r = 0; r < m->rows; r++) {
            const float *row = m->f + r * m->cols;
            float a0 = 0, a1 = 0, a2 = 0, a3 = 0;  // 4 accumulators, like ESP32_LLM's kernel
            int j = 0;
            for (; j + 3 < m->cols; j += 4) { a0 += row[j] * x[j]; a1 += row[j + 1] * x[j + 1]; a2 += row[j + 2] * x[j + 2]; a3 += row[j + 3] * x[j + 3]; }
            for (; j < m->cols; j++) a0 += row[j] * x[j];
            y[r] = (a0 + a1) + (a2 + a3);
        }
        return;
    }
    for (int r = 0; r < m->rows; r++) {
        const int8_t *row = m->q + r * m->cols;
        float acc = 0;
        for (int j = 0; j < m->cols; j++) acc += row[j] * x[j];
        y[r] = acc * m->s[r];
    }
}
static float h2f(uint16_t h) {  // fp16 -> fp32 (scales are normal positive numbers)
    uint32_t s = (h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, f;
    if (e == 0) {
        if (m == 0) f = s;
        else { float v = m / 16777216.0f; return s ? -v : v; }
    } else f = s | ((e + 112) << 23) | (m << 13);
    float r;
    memcpy(&r, &f, 4);
    return r;
}
static void rmsnorm(const float *x, const float *w, float *o) {
    float ss = 0;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    float r = 1.0f / sqrtf(ss / D + 1e-5f);
    for (int i = 0; i < D; i++) o[i] = x[i] * r * w[i];
}

// ---------------- model ----------------
static int RB = 132;  // bytes per expert row on the wire: 2*dim+4 (8-bit: dim int8 + fp16 scale, up and down) or dim+4 (4-bit)
static int R4;        // 4-bit rows
static int L, HID, FK, fmask, RF = -2;  // RF >= 0: every fetch layer routes from the state entering block RF
static uint32_t *r_ids; static float *r_sc;  // routed ids and grid scores, FK per layer (one-request mode)
typedef struct {
    q8_t wq, wk, wv, wo, w1, w2, w3, query;
    const float *an, *fn, *keys, *temp;
    const int8_t *keys8; const float *ks;                  // int8 subkeys + per-row scale (when present)
    int keysw;                                             // keys8 sits in IRAM: read it as 32-bit words only
    const uint32_t *ids; int nids;                       // stored rows (simulator)
    const int8_t *upq, *dnq; const uint16_t *ups, *dns;
} layer_t;
static layer_t ly[LMAX];
static q8_t emb;
static const float *fnorm;
static float *kc[LMAX], *vc[LMAX];
// KV16 (cfg kv_bf16 = 1): the cache holds bfloat16 (top 16 bits of the float, round to nearest even),
// half the RAM (8 KB per layer instead of 16 for the 4x64 model); always in DRAM (IRAM takes no 16-bit access)
static int KV16;
static uint16_t *kc16[LMAX], *vc16[LMAX];
// KV16 == 2: int8 cache, one fp32 scale per position and kv head (max|row| / 127, 1 for a zero row)
static int8_t *kc8[LMAX], *vc8[LMAX]; static float *ks8[LMAX], *vs8[LMAX];
static void kvq8(const float *x, int8_t *q, float *sc) {
    float m = 0;
    for (int d = 0; d < HD; d++) { float a = fabsf(x[d]); if (a > m) m = a; }
    float s = m / 127.0f; if (s == 0) s = 1;
    for (int d = 0; d < HD; d++) { float r = rintf(x[d] / s); q[d] = (int8_t)(r > 127 ? 127 : r < -127 ? -127 : r); }
    *sc = s;
}
static inline float bf2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
static inline uint16_t f2bf(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return u >> 16; }
// the cache may sit in IRAM, which takes 32-bit integer loads/stores but not the FPU's float loads:
// move the bits through an integer register
static inline float kvld(const float *p) { uint32_t u = *(const volatile uint32_t *)p; float f; __builtin_memcpy(&f, &u, 4); return f; }
static inline void kvst(float *p, float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); *(volatile uint32_t *)p = u; }

// fetched rows for one layer (the 66-byte wire format: 64 int8 + fp16 scale, up and down)
static int8_t *f_upq, *f_dnq;  // FK x D each, allocated only for models with fetch layers
static float f_ups[KMAX], f_dns[KMAX];
static const uint8_t *f_pk;  // 4-bit rows over the network: the expert math reads the packed reply directly
static int misses;
static int64_t fetch_us;

#ifdef NET
// networked build: one TCP round trip to the row server per fetch layer (request: u8 op=1, u8 bank,
// u16 n, n x u32 ids; reply: n x 132-byte records = up 64 int8 + fp16 scale, down 64 int8 + fp16 scale)
static uint8_t *net_buf;  // replies: FK rows (one layer), or every fetch layer's rows in one-request mode
static int net_rd(void *buf, int n) {
    int got = 0;
    while (got < n) {
        int r = recv(net_sock, (char *)buf + got, n - got, 0);
        if (r <= 0) { printf("ERROR recv %d errno %d after %d of %d bytes\n", r, errno, got, n); return -1; }
        got += r;
    }
    return got;
}
static int net_bad;
// the request goes out as soon as the ids are known; the reply waits in the socket until fetch_recv
#ifdef NET_UDP
static void udp_req(int l, uint16_t first, const uint32_t *ids, int n);
static volatile int rx_want;
#endif
static void fetch_send(int l, const uint32_t *ids, int n) {
#ifdef NET_UDP
    if (RF >= 0) { rx_want |= 1 << __builtin_popcount(fmask & ((1 << l) - 1)); udp_req(l, 0, ids, n); return; }
#endif
    static uint32_t req[1 + KMAX];
    uint8_t *h = (uint8_t *)req; h[0] = 1; h[1] = l - 1; h[2] = n & 255; h[3] = n >> 8;
    memcpy(req + 1, ids, 4 * n);
    int len = 4 + 4 * n, sent = 0;
    while (sent < len) {
        int r = send(net_sock, (char *)req + sent, len - sent, 0);
        if (r <= 0) { printf("ERROR send errno %d\n", errno); net_bad = 1; return; }
        sent += r;
    }
}
// one-request mode: a receive task on the other core reads the replies as they arrive (left unread,
// several replies stalled the board's TCP receive and the server's send timed out), all of this
// token's layers back to back into net_buf; fetch_recv waits until its layer's bytes are in.
// The model's compute stays on one core.
static volatile int rx_got, rx_want, rx_err;
static volatile int64_t rx_t0, rx_t1;   // this token: reading armed, last byte in
static int rx_n, rx_min = 1 << 30, rx_max, rx_bin[5]; static int64_t rx_sum;  // full-reply times (us)
static TaskHandle_t rx_task;
#ifdef NET_UDP
// request: u8 op=4, u8 bank, u16 n, u16 seq, u16 first, n x u32 ids; reply datagrams: u16 seq, u8 bank, u8 0,
// u16 first, u16 cnt, cnt x 132-byte rows (rows first .. first+cnt-1 of that request)
static volatile uint16_t u_seq;
static volatile uint64_t u_have[8];   // per fetch-layer ordinal: bit c = chunk c (rows c*CH ..) is in
static int u_ordl[LMAX], u_nord, u_resends, u_sendfail, u_sendfail_err, u_pk, u_dup, u_stale;
static volatile int64_t u_last;       // last datagram sent or received: the resend timer counts from here
static int64_t u_wait[8]; static int u_waitn[8];  // per fetch-layer ordinal: total wait, tokens that waited
static void udp_req(int l, uint16_t first, const uint32_t *ids, int n) {
    static uint32_t req[3 + KMAX];
    uint8_t *h = (uint8_t *)req;
    h[0] = 4; h[1] = l - 1; h[2] = n & 255; h[3] = n >> 8; h[4] = u_seq & 255; h[5] = u_seq >> 8; h[6] = first & 255; h[7] = first >> 8;
    memcpy(req + 2, ids, 4 * n);
    u_last = esp_timer_get_time();
    if (send(usock, req, 8 + 4 * n, 0) != 8 + 4 * n) { u_sendfail++; u_sendfail_err = errno; }  // the resend timer retries
}
static void rx_loop(void *a) {
    static uint8_t pkt[1500];
    int nch = (FK + CH - 1) / CH;
    uint64_t full = nch >= 64 ? ~0ull : (1ull << nch) - 1;
    for (;;) {
        int r = recv(usock, pkt, sizeof pkt, 0);
        int64_t now = esp_timer_get_time();
        if (r >= 8) {
            uint16_t sq = pkt[0] | pkt[1] << 8, first = pkt[4] | pkt[5] << 8, cnt = pkt[6] | pkt[7] << 8;
            int l = pkt[2] + 1, ord = __builtin_popcount(fmask & ((1 << l) - 1));
            u_pk++;
            if (sq != u_seq || r != 8 + cnt * RB || first % CH || first + cnt > FK) { u_stale++; continue; }  // stale or malformed
            if (u_have[ord] >> (first / CH) & 1ull) u_dup++;
            memcpy(net_buf + (ord * FK + first) * RB, pkt + 8, cnt * RB);
            u_have[ord] |= 1ull << (first / CH);
            u_last = now;
            int all = 1;
            for (int o = 0; o < u_nord; o++) all &= u_have[o] == full;
            if (all) rx_t1 = now;
            continue;
        }
        if (now - u_last < UDP_QUIET_MS * 1000) continue;
        u_last = now;
        for (int o = 0; o < u_nord; o++) {  // re-request the missing chunks of layers already requested
            if (u_have[o] == full || !(rx_want & (1 << o))) continue;
            int l = u_ordl[o];
            for (int c = 0; c < nch; c++)
                if (!(u_have[o] >> c & 1ull)) {
                    int f = c * CH, n = FK - f < CH ? FK - f : CH;
                    udp_req(l, f, r_ids + l * FK + f, n);
                    u_resends++;
                }
        }
    }
}
static void rx_begin(int bytes) {
    (void)bytes;
    if (!rx_task) {
        u_nord = 0;
        for (int l = 0; l < L; l++) if (fmask & (1 << l)) u_ordl[u_nord++] = l;
        xTaskCreatePinnedToCore(rx_loop, "rx", 4096, NULL, 5, &rx_task, 1);
    }
    if (rx_t0) {
        int t = (int)(rx_t1 - rx_t0);
        rx_n++; rx_sum += t; if (t < rx_min) rx_min = t; if (t > rx_max) rx_max = t;
        rx_bin[t < 20000 ? 0 : t < 30000 ? 1 : t < 50000 ? 2 : t < 100000 ? 3 : 4]++;
    }
    rx_want = 0;  // bit o: layer ordinal o has been requested this token
    for (int o = 0; o < 8; o++) u_have[o] = 0;
    u_seq++;
    rx_t0 = esp_timer_get_time();
}
#else
static void rx_loop(void *a) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        while (rx_got < rx_want && !rx_err) {
            int r = recv(net_sock, (char *)net_buf + rx_got, rx_want - rx_got, 0);
            if (r <= 0) { rx_err = errno ? errno : -1; break; }
            rx_got += r;
        }
        rx_t1 = esp_timer_get_time();
    }
}
static void rx_begin(int bytes) {  // called right after this token's requests went out
    if (!rx_task) xTaskCreatePinnedToCore(rx_loop, "rx", 3072, NULL, 5, &rx_task, 1);
    if (rx_t0) {
        int t = (int)(rx_t1 - rx_t0);
        rx_n++; rx_sum += t; if (t < rx_min) rx_min = t; if (t > rx_max) rx_max = t;
        rx_bin[t < 20000 ? 0 : t < 30000 ? 1 : t < 50000 ? 2 : t < 100000 ? 3 : 4]++;
    }
    rx_got = 0; rx_want = bytes; rx_t0 = esp_timer_get_time();
    xTaskNotifyGive(rx_task);
}
#endif
static void fetch_recv(int l, const uint32_t *ids, int n) {
    int64_t t0 = esp_timer_get_time();
    const uint8_t *base = net_buf;
#ifdef NET_UDP
    if (RF >= 0) {
        int ord = __builtin_popcount(fmask & ((1 << l) - 1)), nch = (n + CH - 1) / CH;
        uint64_t full = nch >= 64 ? ~0ull : (1ull << nch) - 1;
        base = net_buf + ord * n * RB;
        int64_t w0 = esp_timer_get_time();
        if (u_have[ord] != full) u_waitn[ord]++;
        while (u_have[ord] != full) {
            if (esp_timer_get_time() - t0 > 3000000) { printf("ERROR network (udp layer %d incomplete)\n", l); net_bad = 1; break; }
            taskYIELD();
        }
        u_wait[ord] += esp_timer_get_time() - w0;
    } else
#endif
    if (RF >= 0) {
        int ord = __builtin_popcount(fmask & ((1 << l) - 1));  // this layer's place in the reply stream
        base = net_buf + ord * n * RB;
        while (rx_got < (ord + 1) * n * RB && !rx_err && !net_bad) taskYIELD();
        if (rx_err || net_bad) { printf("ERROR network (recv errno %d)\n", rx_err); net_bad = 1; misses += n; memset(net_buf, 0, n * RB); base = net_buf; }
    } else if (net_bad || net_rd(net_buf, n * RB) < 0) {
        printf("ERROR network\n"); net_bad = 1; misses += n; memset(net_buf, 0, n * RB);
    }
    for (int k = 0; k < n; k++) {
        const uint8_t *r = base + k * RB; uint16_t su, sd;
        if (R4) {  // 4-bit rows: two values per byte, low nibble first, two's complement (-7..7)
            const int hb = D / 2;  // packed bytes per half; up scale at hb, down bytes at hb + 2, down scale at D + 2
            if (k == 0) f_pk = base;  // left packed; only the scales are read here
            if (f_pk) { memcpy(&su, r + hb, 2); memcpy(&sd, r + D + 2, 2); f_ups[k] = h2f(su); f_dns[k] = h2f(sd); continue; }
            for (int d = 0; d < hb; d++) {
                uint8_t bu = r[d], bd = r[hb + 2 + d];
                f_upq[k * D + 2 * d] = (int8_t)(bu << 4) >> 4; f_upq[k * D + 2 * d + 1] = (int8_t)bu >> 4;
                f_dnq[k * D + 2 * d] = (int8_t)(bd << 4) >> 4; f_dnq[k * D + 2 * d + 1] = (int8_t)bd >> 4;
            }
            memcpy(&su, r + hb, 2); memcpy(&sd, r + D + 2, 2);
        } else {
            memcpy(f_upq + k * D, r, D); memcpy(&su, r + D, 2);
            memcpy(f_dnq + k * D, r + D + 2, D); memcpy(&sd, r + 2 * D + 2, 2);
        }
        f_ups[k] = h2f(su); f_dns[k] = h2f(sd);
    }
    fetch_us += esp_timer_get_time() - t0;
}
#else
static void fetch_send(int l, const uint32_t *ids, int n) { (void)l; (void)ids; (void)n; }
static void rx_begin(int bytes) { (void)bytes; }
static void fetch_recv(int l, const uint32_t *ids, int n) {
    int64_t t0 = esp_timer_get_time();
    layer_t *y = &ly[l];
    for (int k = 0; k < n; k++) {
        int lo = 0, hi = y->nids - 1, at = -1;
        while (lo <= hi) {
            int mid = (lo + hi) / 2;
            if (y->ids[mid] == ids[k]) { at = mid; break; }
            if (y->ids[mid] < ids[k]) lo = mid + 1; else hi = mid - 1;
        }
        if (at < 0) {  // routing picked an expert the reference did not: no row stored
            misses++;
            memset(f_upq + k * D, 0, D); memset(f_dnq + k * D, 0, D); f_ups[k] = f_dns[k] = 0;
            continue;
        }
        memcpy(f_upq + k * D, y->upq + at * D, D);
        memcpy(f_dnq + k * D, y->dnq + at * D, D);
        f_ups[k] = h2f(y->ups[at]);
        f_dns[k] = h2f(y->dns[at]);
    }
    fetch_us += esp_timer_get_time() - t0;
}
#endif

// insert (v, i) into a descending list of cap entries; ties keep the earlier index first
static void topins(float *vals, int *idx, int *cnt, int cap, float v, int i) {
    if (*cnt == cap && !(v > vals[cap - 1])) return;
    int p = *cnt < cap ? *cnt : cap - 1;
    while (p > 0 && vals[p - 1] < v) { vals[p] = vals[p - 1]; idx[p] = idx[p - 1]; p--; }
    vals[p] = v; idx[p] = i;
    if (*cnt < cap) (*cnt)++;
}

// product-key routing of fetch layer l from vector x: FK expert ids and their grid scores
static void route(int l, const float *x, uint32_t *ids, float *sc) {
    layer_t *y = &ly[l];
    float q[2 * PKDIM], v[2][TOPK];
    int i[2][TOPK], gi[KMAX], cnt;
    TSTART();
    matvec(&y->query, x, q);
    TSTOP(T_RQ);
    TSTART();
    for (int h = 0; h < 2; h++) {
        float *qh = q + h * PKDIM, n = 0;
        for (int d = 0; d < PKDIM; d++) n += qh[d] * qh[d];
        n = sqrtf(n);
        float f = y->temp[0] / (n > 1e-12f ? n : 1e-12f);
        for (int d = 0; d < PKDIM; d++) qh[d] *= f;
        cnt = 0;
        if (y->keys8 && y->keysw)
            for (int k = 0; k < PKSUB; k++) {  // IRAM takes 32-bit loads only: 4 keys per load
                const volatile uint32_t *kw = (const volatile uint32_t *)(y->keys8 + (h * PKSUB + k) * PKDIM);
                float s = 0;
                for (int d = 0; d < PKDIM; d += 4) {
                    uint32_t w = kw[d / 4];
                    s += qh[d] * (int8_t)w + qh[d + 1] * (int8_t)(w >> 8) + qh[d + 2] * (int8_t)(w >> 16) + qh[d + 3] * (int8_t)(w >> 24);
                }
                topins(v[h], i[h], &cnt, TOPK, s * y->ks[h * PKSUB + k], k);
            }
        else if (y->keys8)
            for (int k = 0; k < PKSUB; k++) {
                const int8_t *kk = y->keys8 + (h * PKSUB + k) * PKDIM;
                float s = 0;
                for (int d = 0; d < PKDIM; d++) s += qh[d] * kk[d];
                topins(v[h], i[h], &cnt, TOPK, s * y->ks[h * PKSUB + k], k);
            }
        else
            for (int k = 0; k < PKSUB; k++) {
                const float *kk = y->keys + (h * PKSUB + k) * PKDIM;
                float s = 0;
                for (int d = 0; d < PKDIM; d++) s += qh[d] * kk[d];
                topins(v[h], i[h], &cnt, TOPK, s, k);
            }
    }
    TSTOP(T_RK);
    TSTART();
    // top FK of the TOPK x TOPK grid sums v0[a] + v1[b]. Both lists are sorted descending, so best-first:
    // pop the largest cell (ties: smaller index a*TOPK+b first, the reference's stable order), push its
    // right and lower neighbours. Same picks and order as scanning all cells, FK pops instead of TOPK^2.
    {
        static float hv[2 * KMAX + 2]; static int hi[2 * KMAX + 2];
        static uint32_t seen[TOPK * TOPK / 32];
        int hn = 0;
        memset(seen, 0, sizeof seen);
#define HBETTER(x, y) (hv[x] > hv[y] || (hv[x] == hv[y] && hi[x] < hi[y]))
#define HSWAP(x, y) { float tv = hv[x]; hv[x] = hv[y]; hv[y] = tv; int ti = hi[x]; hi[x] = hi[y]; hi[y] = ti; }
#define HPUSH(val, idx) { int c = hn++; hv[c] = (val); hi[c] = (idx); seen[(idx) >> 5] |= 1u << ((idx) & 31); \
                          while (c && HBETTER(c, (c - 1) / 2)) { HSWAP(c, (c - 1) / 2); c = (c - 1) / 2; } }
        HPUSH(v[0][0] + v[1][0], 0);
        for (int k = 0; k < FK; k++) {
            int g = hi[0]; sc[k] = hv[0]; gi[k] = g;
            hn--; hv[0] = hv[hn]; hi[0] = hi[hn];
            for (int c = 0;;) {  // sift down
                int a = 2 * c + 1, b = a + 1, m = c;
                if (a < hn && HBETTER(a, m)) m = a;
                if (b < hn && HBETTER(b, m)) m = b;
                if (m == c) break;
                HSWAP(c, m); c = m;
            }
            int ga = g / TOPK, gb = g % TOPK;
            if (ga + 1 < TOPK && !(seen[(g + TOPK) >> 5] >> ((g + TOPK) & 31) & 1)) HPUSH(v[0][ga + 1] + v[1][gb], g + TOPK);
            if (gb + 1 < TOPK && !(seen[(g + 1) >> 5] >> ((g + 1) & 31) & 1)) HPUSH(v[0][ga] + v[1][gb + 1], g + 1);
        }
#undef HBETTER
#undef HSWAP
#undef HPUSH
    }
    for (int k = 0; k < FK; k++) ids[k] = i[0][gi[k] / TOPK] * PKSUB + i[1][gi[k] % TOPK];
    TSTOP(T_RG);
}

#ifdef NET_UDP
// Streaming fetch (one trip per layer, 4-bit rows, RF < 0): the compute core sends this layer's request and
// folds each reply datagram's rows into the expert sum as it arrives, strictly in expert order (k = 0, 1, ...)
// so the arithmetic is the reference's. Chunks that arrive ahead of order wait in a small ring; when the ring
// is full they are dropped and re-requested. No reply buffer: RAM no longer grows with the experts fetched.
#define RING 8
static uint8_t (*s_ring)[1336], *s_scratch; static int s_slot[RING];  // heap, streaming mode only
static float *s_g, *s_sc; static uint32_t *s_ids;  // slot -> chunk index held, -1 = free
static int s_drops, s_resends, s_dup, s_stale, s_pk; static int64_t s_wait_us, s_tok_us; static uint64_t s_cons_cyc;
static void stream_consume(const uint8_t *rows, int first, int cnt, const float *x, const float *g, float gsum, float *out) {
    const int hb = D / 2;
    uint32_t c0 = esp_cpu_get_cycle_count();
    for (int j = 0; j < cnt; j++) {
        const uint8_t *r = rows + j * RB; int k = first + j; uint16_t su, sd;
        memcpy(&su, r + hb, 2); memcpy(&sd, r + D + 2, 2);
        float hsum = 0;
        for (int d = 0; d < hb; d++) {
            uint8_t b = r[d];
            hsum += ((int8_t)(b << 4) >> 4) * x[2 * d];
            hsum += ((int8_t)b >> 4) * x[2 * d + 1];
        }
        float hh = hsum * h2f(su);
        float a = 0.5f * hh * (1.0f + erff(hh * 0.70710678f)) * (g[k] / gsum) * h2f(sd);
        for (int d = 0; d < hb; d++) {
            uint8_t b = r[hb + 2 + d];
            out[2 * d] += a * ((int8_t)(b << 4) >> 4);
            out[2 * d + 1] += a * ((int8_t)b >> 4);
        }
    }
    s_cons_cyc += (uint32_t)(esp_cpu_get_cycle_count() - c0);
}
#define HAVE(c) (have[(c) >> 5] >> ((c) & 31) & 1u)
static void stream_req(int l, const uint32_t *ids, int f, int n) {  // ids f .. f+n-1, split into datagrams of <= 300 ids
    const int per = 300 / CH * CH;
    for (int o = 0; o < n; o += per) udp_req(l, f + o, ids + f + o, n - o < per ? n - o : per);
}
static void fetch_stream(int l, const float *x, float *out) {
    float *g = s_g, *sc = s_sc; uint32_t *ids = s_ids;
    route(l, x, ids, sc);
    TSTART();
    float mx = sc[0], gsum = 0;
    for (int k = 0; k < FK; k++) { g[k] = expf(sc[k] - mx); gsum += g[k]; }
    memset(out, 0, D * sizeof(float));
    const int nch = (FK + CH - 1) / CH;
    uint32_t have[KMAX / 32] = {0}; int next = 0;
    for (int i = 0; i < RING; i++) s_slot[i] = -1;
    u_seq++;
    int64_t t0 = esp_timer_get_time(), last = t0;
    uint64_t cons0 = s_cons_cyc;
    stream_req(l, ids, 0, FK);  // the server splits each request's reply into datagrams of CH rows
    while (next < nch) {
        int slot = -1;
        for (int i = 0; i < RING; i++) if (s_slot[i] < 0) { slot = i; break; }
        uint8_t *pkt = slot >= 0 ? s_ring[slot] : s_scratch;  // ring full: receive into scratch (kept only if it is the next chunk)
        int r = recv(usock, pkt, 1336, 0);
        int64_t now = esp_timer_get_time();
        if (r >= 8) {
            uint16_t sq = pkt[0] | pkt[1] << 8, first = pkt[4] | pkt[5] << 8, cnt = pkt[6] | pkt[7] << 8;
            s_pk++;
            if (sq != u_seq || pkt[2] + 1 != l || r != 8 + cnt * RB || first % CH || first + cnt > FK) { s_stale++; continue; }
            int c = first / CH;
            last = now;
            if (c < next || HAVE(c)) { s_dup++; continue; }
            if (c != next && slot < 0) { s_drops++; continue; }  // ring full and not the chunk we need: re-requested later
            have[c >> 5] |= 1u << (c & 31);
            if (c != next) { s_slot[slot] = c; continue; }
            stream_consume(pkt + 8, first, cnt, x, g, gsum, out); next++;
            for (int found = 1; found && next < nch;) {  // drain held chunks that are now in order
                found = 0;
                for (int i = 0; i < RING; i++) if (s_slot[i] == next) {
                    const uint8_t *q = s_ring[i];
                    stream_consume(q + 8, next * CH, q[6] | q[7] << 8, x, g, gsum, out);
                    s_slot[i] = -1; next++; found = 1; break;
                }
            }
            continue;
        }
        if (now - t0 > 3000000) { printf("ERROR network (stream layer %d: %d of %d chunks)\n", l, next, nch); net_bad = 1; break; }
        if (now - last < UDP_QUIET_MS * 1000) continue;
        last = now;
        for (int c = next; c < nch; c++)
            if (!HAVE(c)) { int f = c * CH; udp_req(l, f, ids + f, FK - f < CH ? FK - f : CH); s_resends++; }
    }
    int64_t dt = esp_timer_get_time() - t0;
    s_tok_us += dt; s_wait_us += dt - (int64_t)((s_cons_cyc - cons0) / 240);
    TSTOP(T_FETCH);
}
#endif
static void fetch_ffn(int l, const float *x, float *out) {
#ifdef NET_UDP
    if (RF < 0 && R4) { fetch_stream(l, x, out); return; }
#endif
    float g[KMAX], scb[KMAX], *sc = scb;
    uint32_t idb[KMAX], *ids = idb;
    if (RF >= 0) { ids = r_ids + l * FK; sc = r_sc + l * FK; }  // routed (and requested) at block RF
    else { route(l, x, ids, sc); fetch_send(l, ids, FK); }
    TSTART();
    fetch_recv(l, ids, FK);  // waits only for whatever of this layer's reply has not arrived yet
    TSTOP(T_FETCH);
    TSTART();
    float mx = sc[0], sum = 0;
    for (int k = 0; k < FK; k++) { g[k] = expf(sc[k] - mx); sum += g[k]; }
    memset(out, 0, D * sizeof(float));
    if (f_pk) {  // same numbers and summation order as the unpacked loop below
        for (int k = 0; k < FK; k++) {
            const uint8_t *r = f_pk + k * RB;
            const int hb = D / 2;
            float hsum = 0;
            for (int d = 0; d < hb; d++) {
                uint8_t b = r[d];
                hsum += ((int8_t)(b << 4) >> 4) * x[2 * d];
                hsum += ((int8_t)b >> 4) * x[2 * d + 1];
            }
            float hh = hsum * f_ups[k];
            float a = 0.5f * hh * (1.0f + erff(hh * 0.70710678f)) * (g[k] / sum) * f_dns[k];
            for (int d = 0; d < hb; d++) {
                uint8_t b = r[hb + 2 + d];
                out[2 * d] += a * ((int8_t)(b << 4) >> 4);
                out[2 * d + 1] += a * ((int8_t)b >> 4);
            }
        }
        f_pk = NULL;
        TSTOP(T_EXP);
        return;
    }
    for (int k = 0; k < FK; k++) {
        float hsum = 0;
        for (int d = 0; d < D; d++) hsum += f_upq[k * D + d] * x[d];
        float hh = hsum * f_ups[k];
        float a = 0.5f * hh * (1.0f + erff(hh * 0.70710678f)) * (g[k] / sum) * f_dns[k];
        for (int d = 0; d < D; d++) out[d] += a * f_dnq[k * D + d];
    }
    TSTOP(T_EXP);
}

static int step(int tok, int pos) {
    static float x[DMAX], h[DMAX], q[DMAX], k[DMAX], vv[DMAX], o[DMAX], t[DMAX], a[HMAX], b[HMAX], lg[V];
    static float att[W];
    for (int d = 0; d < D; d++) x[d] = emb.f ? emb.f[tok * D + d] : emb.q[tok * D + d] * emb.s[tok];
    int n = pos + 1 < W ? pos + 1 : W;
    for (int l = 0; l < L; l++) {
        layer_t *y = &ly[l];
        if (l == RF && fmask) {  // one request: route every fetch layer now, each request leaves at once
            float ss = 0;
            for (int d = 0; d < D; d++) ss += x[d] * x[d];
            ss = 1.0f / sqrtf(ss / D + 1e-5f);
            for (int d = 0; d < D; d++) h[d] = x[d] * ss;
            rx_begin(__builtin_popcount(fmask) * FK * RB);  // start reading before the first reply can arrive
            for (int j = 0; j < L; j++)
                if (fmask & (1 << j)) { route(j, h, r_ids + j * FK, r_sc + j * FK); fetch_send(j, r_ids + j * FK, FK); }
        }
        TSTART();
        rmsnorm(x, y->an, h);
        matvec(&y->wq, h, q);
        matvec(&y->wk, h, k);
        matvec(&y->wv, h, vv);
        for (int hh = 0; hh < NH + NKV; hh++) {  // RoPE on the query heads, then the key heads
            float *z = hh < NH ? q + hh * HD : k + (hh - NH) * HD;
            for (int p = 0; p < HD / 2; p++) {
                float fr = 1.0f / powf(10000.0f, (2.0f * p) / HD), an = pos * fr;
                float c = cosf(an), s = sinf(an), e = z[2 * p], od = z[2 * p + 1];
                z[2 * p] = e * c - od * s;
                z[2 * p + 1] = e * s + od * c;
            }
        }
        // float-by-float copy: the cache may sit in IRAM, which allows only 32-bit access (no memcpy)
        if (KV16 == 2)
            for (int kv = 0, o = (pos % W) * NKV; kv < NKV; kv++) {
                kvq8(k + kv * HD, kc8[l] + (o + kv) * HD, ks8[l] + o + kv);
                kvq8(vv + kv * HD, vc8[l] + (o + kv) * HD, vs8[l] + o + kv);
            }
        else if (KV16)
            for (int j = 0, o = (pos % W) * NKV * HD; j < NKV * HD; j++) { kc16[l][o + j] = f2bf(k[j]); vc16[l][o + j] = f2bf(vv[j]); }
        else
            for (int j = 0, o = (pos % W) * NKV * HD; j < NKV * HD; j++) { kvst(kc[l] + o + j, k[j]); kvst(vc[l] + o + j, vv[j]); }
        for (int hh = 0; hh < NH; hh++) {
            int kv = hh / (NH / NKV);
            float mx = -1e30f, sum = 0;
            if (KV16 == 2) {
                for (int j = 0; j < n; j++) {
                    int sl = ((pos - j) % W) * NKV + kv;
                    const int8_t *kr = kc8[l] + sl * HD;
                    float s = 0;
                    for (int d = 0; d < HD; d++) s += kr[d] * q[hh * HD + d];
                    att[j] = s * ks8[l][sl] / sqrtf((float)HD);
                    if (att[j] > mx) mx = att[j];
                }
                for (int j = 0; j < n; j++) { att[j] = expf(att[j] - mx); sum += att[j]; }
                for (int j = 0; j < n; j++) att[j] *= vs8[l][((pos - j) % W) * NKV + kv];  // fold the value scales in
                for (int d = 0; d < HD; d++) {
                    float acc = 0;
                    for (int j = 0; j < n; j++) acc += att[j] * vc8[l][(((pos - j) % W) * NKV + kv) * HD + d];
                    o[hh * HD + d] = acc / sum;
                }
                continue;
            }
            if (KV16) {
                for (int j = 0; j < n; j++) {
                    const uint16_t *kr = kc16[l] + ((pos - j) % W) * NKV * HD + kv * HD;
                    float s = 0;
                    for (int d = 0; d < HD; d++) s += bf2f(kr[d]) * q[hh * HD + d];
                    att[j] = s / sqrtf((float)HD);
                    if (att[j] > mx) mx = att[j];
                }
                for (int j = 0; j < n; j++) { att[j] = expf(att[j] - mx); sum += att[j]; }
                for (int d = 0; d < HD; d++) {
                    float acc = 0;
                    for (int j = 0; j < n; j++) acc += att[j] * bf2f(vc16[l][((pos - j) % W) * NKV * HD + kv * HD + d]);
                    o[hh * HD + d] = acc / sum;
                }
                continue;
            }
            for (int j = 0; j < n; j++) {
                const float *kr = kc[l] + ((pos - j) % W) * NKV * HD + kv * HD;
                float s = 0;
                for (int d = 0; d < HD; d++) s += kvld(kr + d) * q[hh * HD + d];
                att[j] = s / sqrtf((float)HD);
                if (att[j] > mx) mx = att[j];
            }
            for (int j = 0; j < n; j++) { att[j] = expf(att[j] - mx); sum += att[j]; }
            for (int d = 0; d < HD; d++) {
                float acc = 0;
                for (int j = 0; j < n; j++) acc += att[j] * kvld(vc[l] + ((pos - j) % W) * NKV * HD + kv * HD + d);
                o[hh * HD + d] = acc / sum;
            }
        }
        matvec(&y->wo, o, t);
        for (int d = 0; d < D; d++) x[d] += t[d];
        rmsnorm(x, y->fn, h);
        TSTOP(T_ATT);
        if (fmask & (1 << l)) {
            fetch_ffn(l, h, t);
        } else {
            TSTART();
            matvec(&y->w1, h, a);
            matvec(&y->w3, h, b);
            for (int j = 0; j < HID; j++) a[j] = a[j] / (1.0f + expf(-a[j])) * b[j];
            matvec(&y->w2, a, t);
            TSTOP(T_FFN);
        }
        for (int d = 0; d < D; d++) x[d] += t[d];
    }
    TSTART();
    rmsnorm(x, fnorm, h);
    matvec(&emb, h, lg);  // tied output head
    int best = 0;
    for (int j = 1; j < V; j++) if (lg[j] > lg[best]) best = j;
    TSTOP(T_HEAD);
    return best;
}

// llama2.c tokenizer.bin: int max_len, then per token: float score, int len, bytes
static const uint8_t *vpiece[V];
static int vlen[V];
static void vocab_init(void) {
    const uint8_t *p = blk("vocab", NULL);
    p += 4;
    for (int i = 0; i < V; i++) {
        int len;
        memcpy(&len, p + 4, 4);
        vpiece[i] = p + 8;
        vlen[i] = len;
        p += 8 + len;
    }
}
static void put_piece(int prev, int tok) {
    const char *s = (const char *)vpiece[tok];
    int len = vlen[tok];
    unsigned int byte;
    if (prev == 1 && len && s[0] == ' ') { s++; len--; }
    if (len == 6 && sscanf(s, "<0x%02X>", &byte) == 1) { putchar(byte == '\n' ? ' ' : byte); return; }
    printf("%.*s", len, s);
}

void app_main(void) {
#ifdef NET
    if (!net_up()) return;
#endif
    const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, 0x40, "model");
    esp_partition_mmap_handle_t mh;
    if (!part || esp_partition_mmap(part, 0, part->size, ESP_PARTITION_MMAP_DATA, (const void **)&base, &mh) != ESP_OK) {
        printf("ERROR model partition\n");
        return;
    }
    if (memcmp(base, "ESPM", 4)) { printf("ERROR bad magic\n"); return; }
    memcpy(&nent, base + 4, 4);
    tab = (const ent_t *)(base + 8);
    uint32_t cfgb;
    const int32_t *cfg = blk("cfg", &cfgb);
    if (cfgb / 4 > 11) RF = cfg[11];
    if (cfgb / 4 > 12) KV16 = cfg[12];
    if (cfgb / 4 > 13 && cfg[13] == 4) R4 = 1;
    if (RF >= 0 && (cfg[10] & ((1 << RF) - 1))) { printf("ERROR route_from must not be after a fetch layer\n"); return; }
    D = cfg[0]; L = cfg[1]; NH = cfg[2]; NKV = cfg[3]; HD = D / NH; HID = cfg[5]; FK = cfg[9]; fmask = cfg[10];
    RB = R4 ? D + 4 : 2 * D + 4;
    if (D > DMAX || L > LMAX || HID > HMAX || cfg[4] != V || FK > KMAX) { printf("ERROR model shape not supported\n"); return; }
#ifdef NET_UDP
    if (RF >= 0 && __builtin_popcount(fmask) > 8) { printf("ERROR one-request mode takes at most 8 fetch layers\n"); return; }
#endif
    printf("model: dim %d layers %d heads %d kv heads %d hidden %d fetch_k %d fetch layers mask 0x%x, %u blocks\n",
           D, L, NH, NKV, HID, FK, fmask, (unsigned)nent);
    if (R4) printf("expert rows: 4-bit, %d bytes each on the wire\n", RB);
    if (KV16 == 2) printf("KV cache: int8 (%d KB)\n", L * W * NKV * (HD + 4) * 2 / 1024);
    else if (KV16) printf("KV cache: bfloat16 (%d KB)\n", L * W * NKV * HD * 4 / 1024);
    emb = q8("emb", 0, D);
    fnorm = blk("norm", NULL);
    for (int l = 0; l < L; l++) {
        layer_t *y = &ly[l];
        y->wq = q8("l%d.wq", l, D); y->wk = q8("l%d.wk", l, D); y->wv = q8("l%d.wv", l, D);
        y->wo = q8("l%d.wo", l, D);
        y->an = blkf("l%d.an", l, NULL); y->fn = blkf("l%d.fn", l, NULL);
        if (fmask & (1 << l)) {
            uint32_t b;
            y->query = q8("l%d.query", l, D);
            {
                char nm[24];
                snprintf(nm, sizeof nm, "l%d.keys.q", l); y->keys8 = blk_opt(nm, NULL);
                snprintf(nm, sizeof nm, "l%d.keys.s", l); y->ks = blk_opt(nm, NULL);
                if (!y->keys8) y->keys = blkf("l%d.keys", l, NULL);
            }
            y->temp = blkf("l%d.temp", l, NULL);
            y->ids = blkf("l%d.ids", l, &b);
            y->nids = b / 4;
            y->upq = blkf("l%d.up.q", l, NULL); y->ups = blkf("l%d.up.s", l, NULL);
            y->dnq = blkf("l%d.down.q", l, NULL); y->dns = blkf("l%d.down.s", l, NULL);
        } else {
            y->w1 = q8("l%d.w1", l, D); y->w3 = q8("l%d.w3", l, D); y->w2 = q8("l%d.w2", l, HID);
        }
        // DRAM first; when it runs out (wide models), use the 32-bit-only IRAM heap
        if (KV16 == 2) {
            kc8[l] = heap_caps_malloc(W * NKV * HD, MALLOC_CAP_8BIT); vc8[l] = heap_caps_malloc(W * NKV * HD, MALLOC_CAP_8BIT);
            ks8[l] = heap_caps_malloc(W * NKV * 4, MALLOC_CAP_8BIT); vs8[l] = heap_caps_malloc(W * NKV * 4, MALLOC_CAP_8BIT);
            if (!kc8[l] || !vc8[l] || !ks8[l] || !vs8[l]) { printf("ERROR out of RAM for the KV cache\n"); return; }
            continue;
        }
        if (KV16) {
            kc16[l] = heap_caps_malloc(W * NKV * HD * 2, MALLOC_CAP_8BIT);
            vc16[l] = heap_caps_malloc(W * NKV * HD * 2, MALLOC_CAP_8BIT);
            if (!kc16[l] || !vc16[l]) { printf("ERROR out of RAM for the KV cache\n"); return; }
            continue;
        }
        size_t kvb = W * NKV * HD * sizeof(float);
        kc[l] = heap_caps_malloc(kvb, MALLOC_CAP_8BIT);
        if (!kc[l]) kc[l] = heap_caps_malloc(kvb, MALLOC_CAP_32BIT);
        vc[l] = heap_caps_malloc(kvb, MALLOC_CAP_8BIT);
        if (!vc[l]) vc[l] = heap_caps_malloc(kvb, MALLOC_CAP_32BIT);
        if (!kc[l] || !vc[l]) { printf("ERROR out of RAM for the KV cache\n"); return; }
    }
    if (fmask) {
        // unpacked rows: not needed when 4-bit network rows are read packed (fetch_recv always takes that path)
        int unpacked = 1;
#ifdef NET
        if (R4) unpacked = 0;
#endif
        if (unpacked) { f_upq = heap_caps_malloc(FK * D, MALLOC_CAP_8BIT); f_dnq = heap_caps_malloc(FK * D, MALLOC_CAP_8BIT); }
        if (RF >= 0) { r_ids = heap_caps_malloc(L * FK * 4, MALLOC_CAP_8BIT); r_sc = heap_caps_malloc(L * FK * 4, MALLOC_CAP_8BIT); }
        if ((unpacked && (!f_upq || !f_dnq)) || (RF >= 0 && (!r_ids || !r_sc)) || FK > KMAX) { printf("ERROR out of RAM for the expert rows\n"); return; }
#ifdef NET
        int need_buf = 1;
#ifdef NET_UDP
        if (RF < 0 && R4) need_buf = 0;  // streaming fetch: rows are folded in as they arrive
#endif
        if (need_buf) {
            net_buf = heap_caps_malloc((RF >= 0 ? __builtin_popcount(fmask) : 1) * FK * RB, MALLOC_CAP_8BIT);
            if (!net_buf) { printf("ERROR out of RAM for the reply buffer\n"); return; }
        } else {
#ifdef NET_UDP
            s_ring = heap_caps_malloc(RING * 1336, MALLOC_CAP_8BIT); s_scratch = heap_caps_malloc(1336, MALLOC_CAP_8BIT);
            s_g = heap_caps_malloc(FK * 4, MALLOC_CAP_8BIT); s_sc = heap_caps_malloc(FK * 4, MALLOC_CAP_8BIT); s_ids = heap_caps_malloc(FK * 4, MALLOC_CAP_8BIT);
            if (!s_ring || !s_scratch || !s_g || !s_sc || !s_ids) { printf("ERROR out of RAM for the stream buffers\n"); return; }
#endif
            printf("streaming fetch: one trip per fetch layer, rows folded in on arrival\n");
        }
#endif
        if (RF >= 0) printf("one-request routing: all fetch layers route from the state entering block %d\n", RF);
    }
    // int8 subkeys into RAM while a reserve stays free (WiFi buffers in the networked build): reading them
    // from flash every token was about 40% of the subkey time (6.65 -> 3.90 ms for 4 layers with all in RAM)
    {
#ifdef NET
        const size_t keep = 32 * 1024;
#else
        const size_t keep = 16 * 1024;
#endif
        int nram = 0, nk = 0, niram = 0;
        for (int l = 0; l < L; l++) {
            layer_t *y = &ly[l];
            if (!(fmask & (1 << l)) || !y->keys8) continue;
            nk++;
            size_t kb = 2 * PKSUB * PKDIM;
            int8_t *kr = heap_caps_get_free_size(MALLOC_CAP_8BIT) >= kb + keep ? heap_caps_malloc(kb, MALLOC_CAP_8BIT) : NULL;
            if (kr) { memcpy(kr, y->keys8, kb); y->keys8 = kr; nram++; continue; }
            // no DRAM to spare: the 32-bit-only IRAM heap (unused otherwise), filled and read as words
            uint32_t *kw = heap_caps_malloc(kb, MALLOC_CAP_EXEC);
            if (!kw) continue;
            // part of the IRAM heap is shared with DRAM: keep this copy only if the DRAM reserve is still intact
            if (heap_caps_get_free_size(MALLOC_CAP_8BIT) < keep) { heap_caps_free(kw); continue; }
            const uint8_t *src = (const uint8_t *)y->keys8;
            for (size_t o = 0; o < kb; o += 4) {
                uint32_t w; memcpy(&w, src + o, 4); ((volatile uint32_t *)kw)[o / 4] = w;
            }
            y->keys8 = (const int8_t *)kw; y->keysw = 1; nram++; niram++;
        }
        if (nk) printf("subkeys in RAM for %d of %d fetch layers (%d of them in IRAM)\n", nram, nk, niram);
        printf("heap: 8-bit %u, 32-bit-only (IRAM) %u, largest IRAM block %u\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT),
               (unsigned)(heap_caps_get_free_size(MALLOC_CAP_32BIT) - heap_caps_get_free_size(MALLOC_CAP_8BIT)),
               (unsigned)heap_caps_get_largest_free_block(MALLOC_CAP_EXEC));
    }
    vocab_init();
    printf("free heap after setup: %u bytes\n", (unsigned)heap_caps_get_free_size(MALLOC_CAP_8BIT));

    uint32_t nb;
    const int32_t *exp_tok = blk("tokens", &nb);
    int ntok = nb / 4, np = *(const int32_t *)blk("nprompt", NULL), match = 0, gen = 0, firstdiff = -1;
    int tok = exp_tok[0], next;
    int64_t t0 = esp_timer_get_time();
    printf("TEXT ");
    for (int pos = 0; pos < ntok - 1; pos++) {
        next = step(tok, pos);
        if (pos + 1 < np) next = exp_tok[pos + 1];  // still reading the prompt
        else {
            gen++;
            if (next == exp_tok[pos + 1]) match++;
            else if (firstdiff < 0) firstdiff = pos + 1;
        }
        put_piece(tok, next);
        fflush(stdout);
        tok = next;
    }
    int64_t us = esp_timer_get_time() - t0;
    printf("\nRESULT generated %d, match with reference %d/%d, first difference at position %d (-1 = none), missing rows %d\n",
           gen, match, gen, firstdiff, misses);
    printf("TIMING %d steps in %.2f s = %.2f tok/s (chip clock; a simulator's clock is not real time; row lookup part %.2f s)\n", ntok - 1,
           us / 1e6, (ntok - 1) / (us / 1e6), fetch_us / 1e6);
    uint64_t all = 0;
    for (int k = 0; k < T_N; k++) all += tcyc[k];
    printf("PROFILE per token (average over %d steps, CPU %d MHz):\n", ntok - 1, (int)(esp_clk_cpu_freq() / 1000000));
    for (int k = 0; k < T_N; k++)
        printf("  %-20s %7.2f ms  %5.1f%%\n", TNAME[k], tcyc[k] / 240000.0 / (ntok - 1), 100.0 * tcyc[k] / all);
    printf("  %-20s %7.2f ms\n", "sum", all / 240000.0 / (ntok - 1));
#ifdef NET_UDP
    if (RF < 0 && R4 && s_pk)
        printf("STREAM per token: fetch layers total %.2f ms, of which waiting %.2f ms and expert math %.2f ms | datagrams %d, re-requests %d, ring drops %d, duplicates %d, stale %d\n",
               s_tok_us / 1000.0 / (ntok - 1), s_wait_us / 1000.0 / (ntok - 1), (s_tok_us - s_wait_us) / 1000.0 / (ntok - 1), s_pk, s_resends, s_drops, s_dup, s_stale);
#endif
#ifdef NET
    if (rx_n)  // time from arming the reader (just before the first request) to the last reply byte
#ifdef NET_UDP
        printf("UDP wait per fetch layer (ms per token, tokens that waited): %.2f (%d), %.2f (%d), %.2f (%d), %.2f (%d)\n",
               u_wait[0] / 1000.0 / rx_n, u_waitn[0], u_wait[1] / 1000.0 / rx_n, u_waitn[1], u_wait[2] / 1000.0 / rx_n, u_waitn[2],
               u_wait[3] / 1000.0 / rx_n, u_waitn[3]),
        printf("UDP chunk re-requests %d, failed sends %d (last errno %d), datagrams in %d, duplicates %d, stale %d\n",
               u_resends, u_sendfail, u_sendfail_err, u_pk, u_dup, u_stale),
#endif
        printf("REPLY %d tokens: mean %.1f ms min %.1f max %.1f | <20 ms %d, 20-30 %d, 30-50 %d, 50-100 %d, >=100 %d\n", rx_n,
               rx_sum / 1000.0 / rx_n, rx_min / 1000.0, rx_max / 1000.0, rx_bin[0], rx_bin[1], rx_bin[2], rx_bin[3], rx_bin[4]);
#endif
    printf("DONE\n");
}
