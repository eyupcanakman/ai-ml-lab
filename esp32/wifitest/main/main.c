// WiFi round-trip test for the network expert model.
// The WiFi name and password are typed over USB serial once ("WIFI <ssid>\t<pass>\n") and kept in NVS;
// they are never compiled in or printed. Power saving is off. The board then talks to the row server
// (SERVER_IP:9500) and times: tiny ping-pong, 64-row and 32-row lookups (real rows from the bank),
// and a 1 MB bulk download.
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_timer.h"
#include "nvs_flash.h"
#include "driver/uart.h"
#include "lwip/sockets.h"
#include "lwip/netdb.h"

#ifndef SERVER_IP
#define SERVER_IP "192.168.0.100"  // example, set to your row server's address
#endif
#define PORT 9500
static EventGroupHandle_t ev;
#define GOT_IP BIT0

static void on_event(void *a, esp_event_base_t base, int32_t id, void *data) {
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) esp_wifi_connect();
    else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) { printf("wifi disconnected, retrying\n"); esp_wifi_connect(); }
    else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data; printf("got ip " IPSTR "\n", IP2STR(&e->ip_info.ip)); xEventGroupSetBits(ev, GOT_IP);
    }
}

static int read_line(char *buf, int n, int timeout_ms) {
    int k = 0; int64_t t0 = esp_timer_get_time();
    while (k < n - 1) {
        uint8_t c; int r = uart_read_bytes(UART_NUM_0, &c, 1, pdMS_TO_TICKS(100));
        if (r == 1) { if (c == '\n' || c == '\r') { if (k) break; else continue; } buf[k++] = c; }
        if (timeout_ms > 0 && (esp_timer_get_time() - t0) / 1000 > timeout_ms) break;
    }
    buf[k] = 0; return k;
}

static int creds(char *ssid, char *pass) {
    nvs_handle_t h; size_t a = 33, b = 65;
    if (nvs_open("wifi", NVS_READWRITE, &h) != ESP_OK) return 0;
    int ok = nvs_get_str(h, "ssid", ssid, &a) == ESP_OK && nvs_get_str(h, "pass", pass, &b) == ESP_OK;
    if (!ok) {
        printf("NEED_WIFI\n");
        char line[128];
        while (1) {
            read_line(line, sizeof line, 0);
            char *tab = strchr(line, '\t');
            if (strncmp(line, "WIFI ", 5) == 0 && tab) {
                *tab = 0; { size_t a2 = strlen(line + 5), b2 = strlen(tab + 1); if (a2 > 32) a2 = 32; if (b2 > 64) b2 = 64; memcpy(ssid, line + 5, a2); ssid[a2] = 0; memcpy(pass, tab + 1, b2); pass[b2] = 0; }
                nvs_set_str(h, "ssid", ssid); nvs_set_str(h, "pass", pass); nvs_commit(h);
                printf("WIFI_SAVED\n"); ok = 1; break;
            }
        }
    }
    nvs_close(h);
    return ok;
}

static int rd(int s, void *buf, int n) {
    int got = 0;
    while (got < n) { int r = recv(s, (char *)buf + got, n - got, 0); if (r <= 0) return -1; got += r; }
    return got;
}

static int cmp(const void *a, const void *b) { int64_t x = *(int64_t *)a, y = *(int64_t *)b; return x < y ? -1 : x > y; }

static void report(const char *name, int64_t *t, int n) {
    qsort(t, n, sizeof *t, cmp);
    int64_t sum = 0; for (int i = 0; i < n; i++) sum += t[i];
    printf("RESULT %-22s n %4d  mean %7.2f ms  p10 %6.2f  median %6.2f  p90 %6.2f  p99 %6.2f  max %7.2f\n", name, n,
           sum / 1000.0 / n, t[n / 10] / 1000.0, t[n / 2] / 1000.0, t[n * 9 / 10] / 1000.0, t[n * 99 / 100] / 1000.0, t[n - 1] / 1000.0);
}

// request: u8 op, u8 layer, u16 n, then n u32 ids (op 1) ; op 2 = echo n bytes ; op 3 = send n KB
static void lookup_test(int s, const char *name, int nrows, int reps, int64_t *t, uint8_t *buf) {
    uint32_t req[1 + 256];
    for (int r = 0; r < reps; r++) {
        uint8_t *h = (uint8_t *)req; h[0] = 1; h[1] = r % 4; h[2] = nrows & 255; h[3] = nrows >> 8;
        for (int i = 0; i < nrows; i++) req[1 + i] = esp_random() & 65535;
        int64_t t0 = esp_timer_get_time();
        send(s, req, 4 + 4 * nrows, 0);
        if (rd(s, buf, nrows * 132) < 0) { printf("ERROR recv\n"); return; }
        t[r] = esp_timer_get_time() - t0;
    }
    report(name, t, reps);
}

void app_main(void) {
    uart_driver_install(UART_NUM_0, 1024, 0, 0, NULL, 0);
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) { nvs_flash_erase(); nvs_flash_init(); }
    static char ssid[33], pass[65];
    creds(ssid, pass);

    ev = xEventGroupCreate();
    esp_netif_init(); esp_event_loop_create_default(); esp_netif_create_default_wifi_sta();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT(); esp_wifi_init(&cfg);
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_event, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_event, NULL);
    wifi_config_t wc = {0};
    memcpy(wc.sta.ssid, ssid, strlen(ssid)); memcpy(wc.sta.password, pass, strlen(pass));
    esp_wifi_set_mode(WIFI_MODE_STA); esp_wifi_set_config(WIFI_IF_STA, &wc); esp_wifi_start();
    printf("connecting to the saved network\n");
    if (!(xEventGroupWaitBits(ev, GOT_IP, 0, 1, pdMS_TO_TICKS(30000)) & GOT_IP)) { printf("ERROR no wifi\n"); return; }
    esp_wifi_set_ps(WIFI_PS_NONE);
    wifi_ap_record_t ap; esp_wifi_sta_get_ap_info(&ap);
    printf("rssi %d dBm, channel %d, power save off\n", ap.rssi, ap.primary);

    int s = socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(PORT)};
    inet_pton(AF_INET, SERVER_IP, &a.sin_addr);
    if (connect(s, (struct sockaddr *)&a, sizeof a)) { printf("ERROR connect " SERVER_IP "\n"); return; }
    int one = 1; setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    printf("connected to " SERVER_IP ":%d\n", PORT);

    static int64_t t[1000]; static uint8_t buf[256 * 132];
    // warm-up
    for (int r = 0; r < 20; r++) { uint8_t q[4] = {2, 0, 4, 0}; uint8_t pad[4]; send(s, q, 4, 0); send(s, pad, 4, 0); rd(s, buf, 4); }
    for (int r = 0; r < 500; r++) {
        uint8_t q[8] = {2, 0, 4, 0, 1, 2, 3, 4};
        int64_t t0 = esp_timer_get_time(); send(s, q, 8, 0); rd(s, buf, 4); t[r] = esp_timer_get_time() - t0;
    }
    report("ping 4 B", t, 500);
    lookup_test(s, "lookup 64 rows 8.4 KB", 64, 1000, t, buf);
    lookup_test(s, "lookup 32 rows 4.2 KB", 32, 1000, t, buf);
    lookup_test(s, "lookup 128 rows 16.9 KB", 128, 500, t, buf);
    for (int r = 0; r < 5; r++) {
        uint8_t q[4] = {3, 0, 0, 4};  // 1024 KB
        int64_t t0 = esp_timer_get_time(); send(s, q, 4, 0);
        if (rd(s, buf, 0) < 0) break;
        int got = 0; while (got < 1024 * 1024) { int k = recv(s, buf, sizeof buf, 0); if (k <= 0) break; got += k; }
        double ms = (esp_timer_get_time() - t0) / 1000.0;
        printf("RESULT bulk 1 MB            %.1f ms = %.2f Mbit/s\n", ms, 8.0 * got / ms / 1000.0);
    }
    close(s);
    printf("DONE\n");
}
