// ============================================================================
// uart_axi_bridge.c - Zynq PS UART0 <-> PL AXI-Lite command bridge
// ============================================================================
// Bare-metal (Vitis/SDK) app for ZedBoard-style bring-up.
//
// Features:
// - Receives text commands over PS UART (XUartPs)
// - Writes/reads PL control/status/result registers over AXI-Lite
// - Supports full window replacement (clear + push 64 samples)
// - Polls inference status and reports timing/results back over UART
//
// Notes:
// - Default UART instance uses XPAR_XUARTPS_0_DEVICE_ID (UART0)
// - If your design routes USB-UART to UART1, change UART_DEVICE_ID below
// - AXI base address must match your Vivado address map
// ============================================================================

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#include "xparameters.h"
#include "xuartps.h"
#include "xil_io.h"
#include "xtime_l.h"

#ifndef UART_DEVICE_ID
/* XPAR_XUARTPS_0_DEVICE_ID is the canonical alias for PS7_UART_1 (MIO 48/49, USB-UART)
 * when only UART1 is enabled in the XSA — Vitis assigns it canonical index 0. */
#define UART_DEVICE_ID XPAR_XUARTPS_0_DEVICE_ID
#endif

#ifndef PL_AXI_BASEADDR
#define PL_AXI_BASEADDR 0x43C00000U
#endif

 // AXI-Lite register map (matches rtl/top/axi_lite_ctrl.sv)
#define REG_CTRL        0x000U
#define REG_STATUS      0x004U
#define REG_SAMPLE_IN   0x008U
#define REG_TIMESTAMP   0x00CU
#define REG_TIMESTAMP2  0x010U
#define REG_AUG_BASE    0x014U
#define REG_RES_BASE    0x074U

#define CTRL_START_INFER   (1U << 0)
#define CTRL_PUSH_SAMPLE   (1U << 1)
#define CTRL_CLEAR_BUFFER  (1U << 2)

#define STATUS_BUSY_MASK   (1U << 0)
#define STATUS_DONE_MASK   (1U << 1)
#define STATUS_FILL_SHIFT  2U
#define STATUS_FILL_MASK   (0x3FU << STATUS_FILL_SHIFT)

#define T_LEN 64
#define AUG_DIM 24
#define D_OUT 7
#define UART_BAUD 115200
#define CMD_MAX 512

static XUartPs g_uart;

typedef struct {
    int month;
    int day;
    int hour;
    int minute;
    int dow;
    int week;
} timestamp_t;

static timestamp_t g_ts = { 1, 1, 0, 0, 0, 1 };

static inline void axi_write32(unsigned offset, unsigned value) {
    Xil_Out32(PL_AXI_BASEADDR + offset, value);
}

static inline unsigned axi_read32(unsigned offset) {
    return Xil_In32(PL_AXI_BASEADDR + offset);
}

static int uart_getline(char* buf, int max_len) {
    int idx = 0;
    while (idx < (max_len - 1)) {
        u8 ch;
        if (XUartPs_Recv(&g_uart, &ch, 1) == 1) {
            if (ch == '\r' || ch == '\n') {
                if (idx == 0) {
                    continue;
                }
                break;
            }
            if (ch == 0x7FU || ch == 0x08U) {
                if (idx > 0) {
                    idx--;
                }
                continue;
            }
            buf[idx++] = (char)ch;
        }
    }
    buf[idx] = '\0';
    return idx;
}

static int parse_i16(const char* s, short* out) {
    char* endp = NULL;
    long v = strtol(s, &endp, 0);
    if (endp == s || *endp != '\0' || v < -32768L || v > 32767L) {
        return -1;
    }
    *out = (short)v;
    return 0;
}

static void write_timestamp_regs(const timestamp_t* ts) {
    unsigned ts1 = ((unsigned)(ts->month & 0xFF) << 24) |
        ((unsigned)(ts->day & 0xFF) << 16) |
        ((unsigned)(ts->hour & 0xFF) << 8) |
        ((unsigned)(ts->minute & 0xFF));
    unsigned ts2 = ((unsigned)(ts->dow & 0xFF) << 8) |
        ((unsigned)(ts->week & 0xFF));
    axi_write32(REG_TIMESTAMP, ts1);
    axi_write32(REG_TIMESTAMP2, ts2);
}

static void push_one_sample(short sample) {
    axi_write32(REG_SAMPLE_IN, (unsigned short)sample);
    write_timestamp_regs(&g_ts);
    axi_write32(REG_CTRL, CTRL_PUSH_SAMPLE);
}

static void clear_buffer(void) {
    axi_write32(REG_CTRL, CTRL_CLEAR_BUFFER);
}

static void start_inference(void) {
    axi_write32(REG_CTRL, CTRL_START_INFER);
}

static unsigned read_status(unsigned* busy, unsigned* done, unsigned* fill) {
    unsigned st = axi_read32(REG_STATUS);
    if (busy) *busy = (st & STATUS_BUSY_MASK) ? 1U : 0U;
    if (done) *done = (st & STATUS_DONE_MASK) ? 1U : 0U;
    if (fill) *fill = (st & STATUS_FILL_MASK) >> STATUS_FILL_SHIFT;
    return st;
}

static int wait_done(unsigned timeout_ms, double* elapsed_ms) {
    XTime t0, t1;
    XTime_GetTime(&t0);

    for (;;) {
        unsigned busy = 0, done = 0, fill = 0;
        (void)fill;
        (void)read_status(&busy, &done, &fill);
        if (done) {
            XTime_GetTime(&t1);
            if (elapsed_ms) {
                *elapsed_ms = ((double)(t1 - t0) * 1000.0) / (double)COUNTS_PER_SECOND;
            }
            return 0;
        }

        XTime_GetTime(&t1);
        double ms = ((double)(t1 - t0) * 1000.0) / (double)COUNTS_PER_SECOND;
        if (timeout_ms > 0U && ms > (double)timeout_ms) {
            if (elapsed_ms) {
                *elapsed_ms = ms;
            }
            return -1;
        }
    }
}

static void print_status(void) {
    unsigned busy = 0, done = 0, fill = 0;
    unsigned raw = read_status(&busy, &done, &fill);
    printf("STATUS raw=0x%08X busy=%u done=%u fill=%u\r\n", raw, busy, done, fill);
}

static void print_results(void) {
    printf("RESULTS");
    for (int i = 0; i < D_OUT; i++) {
        unsigned raw = axi_read32(REG_RES_BASE + (unsigned)(4 * i));
        short v = (short)(raw & 0xFFFFU);
        printf(" y[%d]=%d", i, (int)v);
    }
    printf("\r\n");
}

static void print_aug(void) {
    printf("AUG");
    for (int i = 0; i < AUG_DIM; i++) {
        unsigned raw = axi_read32(REG_AUG_BASE + (unsigned)(4 * i));
        short v = (short)(raw & 0xFFFFU);
        printf(" a[%d]=%d", i, (int)v);
    }
    printf("\r\n");
}

static void print_help(void) {
    printf("Commands:\r\n");
    printf("  HELP\r\n");
    printf("  STATUS\r\n");
    printf("  SETTS <month> <day> <hour> <minute> <dow> <week>\r\n");
    printf("  PUSH <sample_int16>\r\n");
    printf("  CLEARBUF\r\n");
    printf("  REPLACE64 <s0> <s1> ... <s63>\r\n");
    printf("  RUN\r\n");
    printf("  WAIT [timeout_ms]\r\n");
    printf("  READRES\r\n");
    printf("  READAUG\r\n");
    printf("  INFER64 <s0> <s1> ... <s63>\r\n");
}

static int parse_timestamp_tokens(char** tokv, int tokc, timestamp_t* ts) {
    if (tokc != 7) {
        return -1;
    }
    ts->month = atoi(tokv[1]);
    ts->day = atoi(tokv[2]);
    ts->hour = atoi(tokv[3]);
    ts->minute = atoi(tokv[4]);
    ts->dow = atoi(tokv[5]);
    ts->week = atoi(tokv[6]);
    return 0;
}

static int parse_64_samples(char** tokv, int tokc, short out[T_LEN]) {
    if (tokc != (T_LEN + 1)) {
        return -1;
    }
    for (int i = 0; i < T_LEN; i++) {
        if (parse_i16(tokv[i + 1], &out[i]) != 0) {
            return -1;
        }
    }
    return 0;
}

static int tokenize(char* line, char** tokv, int max_tok) {
    int n = 0;
    char* p = strtok(line, " \t");
    while (p != NULL && n < max_tok) {
        tokv[n++] = p;
        p = strtok(NULL, " \t");
    }
    return n;
}

int main(void) {
    int st;
    XUartPs_Config* cfg;

    cfg = XUartPs_LookupConfig(UART_DEVICE_ID);
    if (cfg == NULL) {
        return -1;
    }

    st = XUartPs_CfgInitialize(&g_uart, cfg, cfg->BaseAddress);
    if (st != XST_SUCCESS) {
        return -1;
    }

    XUartPs_SetBaudRate(&g_uart, UART_BAUD);
    XUartPs_SetOperMode(&g_uart, XUARTPS_OPER_MODE_NORMAL);

    printf("\r\n[PS] UART-AXI bridge ready\r\n");
    printf("[PS] UART_DEVICE_ID=%d, AXI_BASE=0x%08X\r\n", UART_DEVICE_ID, PL_AXI_BASEADDR);
    print_help();

    for (;;) {
        char line[CMD_MAX];
        char* tokv[128];

        printf("> ");
        int n = uart_getline(line, (int)sizeof(line));
        if (n <= 0) {
            continue;
        }

        int tokc = tokenize(line, tokv, (int)(sizeof(tokv) / sizeof(tokv[0])));
        if (tokc <= 0) {
            continue;
        }

        for (char* p = tokv[0]; *p != '\0'; p++) {
            *p = (char)toupper((unsigned char)*p);
        }

        if (strcmp(tokv[0], "HELP") == 0) {
            print_help();
        }
        else if (strcmp(tokv[0], "STATUS") == 0) {
            print_status();
        }
        else if (strcmp(tokv[0], "SETTS") == 0) {
            timestamp_t ts_tmp;
            if (parse_timestamp_tokens(tokv, tokc, &ts_tmp) != 0) {
                printf("ERR usage: SETTS <month> <day> <hour> <minute> <dow> <week>\r\n");
                continue;
            }
            g_ts = ts_tmp;
            write_timestamp_regs(&g_ts);
            printf("OK TS m=%d d=%d h=%d m=%d dow=%d w=%d\r\n",
                g_ts.month, g_ts.day, g_ts.hour, g_ts.minute, g_ts.dow, g_ts.week);
        }
        else if (strcmp(tokv[0], "PUSH") == 0) {
            short sample;
            if (tokc != 2 || parse_i16(tokv[1], &sample) != 0) {
                printf("ERR usage: PUSH <sample_int16>\r\n");
                continue;
            }
            push_one_sample(sample);
            unsigned busy, done, fill;
            (void)read_status(&busy, &done, &fill);
            printf("OK PUSH sample=%d fill=%u\r\n", (int)sample, fill);
        }
        else if (strcmp(tokv[0], "CLEARBUF") == 0) {
            clear_buffer();
            print_status();
            printf("OK CLEARBUF\r\n");
        }
        else if (strcmp(tokv[0], "REPLACE64") == 0) {
            short samples[T_LEN];
            if (parse_64_samples(tokv, tokc, samples) != 0) {
                printf("ERR usage: REPLACE64 <s0> ... <s63>\r\n");
                continue;
            }
            clear_buffer();
            for (int i = 0; i < T_LEN; i++) {
                push_one_sample(samples[i]);
            }
            print_status();
            printf("OK REPLACE64\r\n");
        }
        else if (strcmp(tokv[0], "RUN") == 0) {
            start_inference();
            printf("OK RUN\r\n");
        }
        else if (strcmp(tokv[0], "WAIT") == 0) {
            unsigned timeout_ms = 5000U;
            if (tokc == 2) {
                timeout_ms = (unsigned)strtoul(tokv[1], NULL, 0);
            }
            double elapsed = 0.0;
            if (wait_done(timeout_ms, &elapsed) == 0) {
                printf("OK DONE elapsed_ms=%.3f\r\n", elapsed);
            }
            else {
                printf("ERR TIMEOUT elapsed_ms=%.3f\r\n", elapsed);
            }
        }
        else if (strcmp(tokv[0], "READRES") == 0) {
            print_results();
        }
        else if (strcmp(tokv[0], "READAUG") == 0) {
            print_aug();
        }
        else if (strcmp(tokv[0], "INFER64") == 0) {
            short samples[T_LEN];
            if (parse_64_samples(tokv, tokc, samples) != 0) {
                printf("ERR usage: INFER64 <s0> ... <s63>\r\n");
                continue;
            }
            clear_buffer();
            for (int i = 0; i < T_LEN; i++) {
                push_one_sample(samples[i]);
            }
            start_inference();
            double elapsed = 0.0;
            if (wait_done(5000U, &elapsed) != 0) {
                printf("ERR TIMEOUT elapsed_ms=%.3f\r\n", elapsed);
                continue;
            }
            printf("OK INFER64 elapsed_ms=%.3f\r\n", elapsed);
            print_results();
        }
        else {
            printf("ERR unknown command: %s\r\n", tokv[0]);
        }
    }

    return 0;
}
