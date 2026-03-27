#include <pigpio.h>

#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// =============================
// Reconfigurable GPIO pin defines (BCM numbering)
// =============================
#define CLK_PIN 17
#define DVALID_PIN 27
#define READY_PIN 22

#define DATA_PIN_0 5
#define DATA_PIN_1 6
#define DATA_PIN_2 13
#define DATA_PIN_3 19
#define DATA_PIN_4 26
#define DATA_PIN_5 16
#define DATA_PIN_6 20
#define DATA_PIN_7 21
#define DATA_PIN_8 12
#define DATA_PIN_9 25
#define DATA_PIN_10 24
#define DATA_PIN_11 23
#define DATA_PIN_12 18
#define DATA_PIN_13 15

static const unsigned DATA_PINS[14] = {
    DATA_PIN_0, DATA_PIN_1, DATA_PIN_2, DATA_PIN_3, DATA_PIN_4, DATA_PIN_5, DATA_PIN_6,
    DATA_PIN_7, DATA_PIN_8, DATA_PIN_9, DATA_PIN_10, DATA_PIN_11, DATA_PIN_12, DATA_PIN_13,
};

// Timing defines (microseconds)
#define SETUP_US 1
#define CLK_HIGH_US 1
#define CLK_LOW_US 1
#define READY_TIMEOUT_US 100000

// Wave chunk sizing (3 pulses per 14-bit packet, 5 packets per 64-bit word)
#define MAX_PULSES_PER_WAVE 12000

static volatile sig_atomic_t g_stop = 0;

static void handle_sigint(int sig)
{
    (void)sig;
    g_stop = 1;
}

static inline uint32_t pin_mask(unsigned pin)
{
    return (uint32_t)1u << pin;
}

static bool wait_ready(uint32_t timeout_us)
{
    uint32_t waited = 0;
    while (!g_stop) {
        if (gpioRead(READY_PIN) == 1) {
            return true;
        }
        if (waited >= timeout_us) {
            return false;
        }
        gpioDelay(1);
        waited += 1;
    }
    return false;
}

static inline uint32_t packet_to_data_mask(uint16_t packet)
{
    uint32_t mask = 0;
    for (unsigned bit = 0; bit < 14; bit++) {
        if ((packet >> bit) & 0x1) {
            mask |= pin_mask(DATA_PINS[bit]);
        }
    }
    return mask;
}

static void split_64_to_5x14(uint64_t word, uint16_t packets[5])
{
    packets[0] = (uint16_t)((word >> 50) & 0x3FFFu);
    packets[1] = (uint16_t)((word >> 36) & 0x3FFFu);
    packets[2] = (uint16_t)((word >> 22) & 0x3FFFu);
    packets[3] = (uint16_t)((word >> 8) & 0x3FFFu);
    packets[4] = (uint16_t)(((word & 0xFFu) << 6) & 0x3FFFu);
}

static void tx_packet_direct(uint16_t packet, uint32_t all_data_mask, uint32_t clk_mask, uint32_t dvalid_mask)
{
    const uint32_t data_set = packet_to_data_mask(packet);
    const uint32_t data_clr = all_data_mask & (~data_set);

    gpioWrite_Bits_0_31_Set(data_set | dvalid_mask);
    gpioWrite_Bits_0_31_Clear(data_clr | clk_mask);
    gpioDelay(SETUP_US);

    gpioWrite_Bits_0_31_Set(clk_mask);
    gpioDelay(CLK_HIGH_US);

    gpioWrite_Bits_0_31_Clear(clk_mask | dvalid_mask);
    gpioDelay(CLK_LOW_US);
}

static int tx_words_ready_safe(const uint64_t *words, size_t count)
{
    uint32_t all_data_mask = 0;
    for (unsigned bit = 0; bit < 14; bit++) {
        all_data_mask |= pin_mask(DATA_PINS[bit]);
    }

    const uint32_t clk_mask = pin_mask(CLK_PIN);
    const uint32_t dvalid_mask = pin_mask(DVALID_PIN);

    for (size_t i = 0; i < count && !g_stop; i++) {
        uint16_t packets[5];
        split_64_to_5x14(words[i], packets);

        for (unsigned p = 0; p < 5 && !g_stop; p++) {
            if (!wait_ready(READY_TIMEOUT_US)) {
                fprintf(stderr, "READY timeout before word %zu packet %u\n", i, p);
                return -1;
            }
            tx_packet_direct(packets[p], all_data_mask, clk_mask, dvalid_mask);
        }
    }

    return g_stop ? -2 : 0;
}

static int append_packet_pulses(gpioPulse_t *pulses, int idx, uint16_t packet, uint32_t all_data_mask, uint32_t clk_mask,
                                uint32_t dvalid_mask)
{
    const uint32_t data_set = packet_to_data_mask(packet);
    const uint32_t data_clr = all_data_mask & (~data_set);

    pulses[idx++] = (gpioPulse_t){
        .gpioOn = data_set | dvalid_mask,
        .gpioOff = data_clr | clk_mask,
        .usDelay = SETUP_US,
    };

    pulses[idx++] = (gpioPulse_t){
        .gpioOn = clk_mask,
        .gpioOff = 0,
        .usDelay = CLK_HIGH_US,
    };

    pulses[idx++] = (gpioPulse_t){
        .gpioOn = 0,
        .gpioOff = clk_mask | dvalid_mask,
        .usDelay = CLK_LOW_US,
    };

    return idx;
}

static int tx_words_wave_fast(const uint64_t *words, size_t count)
{
    uint32_t all_data_mask = 0;
    for (unsigned bit = 0; bit < 14; bit++) {
        all_data_mask |= pin_mask(DATA_PINS[bit]);
    }

    const uint32_t clk_mask = pin_mask(CLK_PIN);
    const uint32_t dvalid_mask = pin_mask(DVALID_PIN);

    const size_t max_packets_per_wave = (size_t)(MAX_PULSES_PER_WAVE / 3);
    const size_t max_words_per_wave = max_packets_per_wave / 5;
    if (max_words_per_wave == 0) {
        fprintf(stderr, "MAX_PULSES_PER_WAVE too small\n");
        return -1;
    }

    size_t sent = 0;
    while (sent < count && !g_stop) {
        size_t chunk_words = count - sent;
        if (chunk_words > max_words_per_wave) {
            chunk_words = max_words_per_wave;
        }

        const size_t chunk_packets = chunk_words * 5;
        const size_t pulse_count = chunk_packets * 3;

        gpioPulse_t *pulses = (gpioPulse_t *)malloc(pulse_count * sizeof(gpioPulse_t));
        if (pulses == NULL) {
            fprintf(stderr, "malloc failed for pulses\n");
            return -1;
        }

        int idx = 0;
        for (size_t w = 0; w < chunk_words; w++) {
            uint16_t packets[5];
            split_64_to_5x14(words[sent + w], packets);
            for (unsigned p = 0; p < 5; p++) {
                idx = append_packet_pulses(pulses, idx, packets[p], all_data_mask, clk_mask, dvalid_mask);
            }
        }

        gpioWaveClear();
        if (gpioWaveAddGeneric(idx, pulses) < 0) {
            free(pulses);
            fprintf(stderr, "gpioWaveAddGeneric failed\n");
            return -1;
        }

        const int wave_id = gpioWaveCreate();
        free(pulses);
        if (wave_id < 0) {
            fprintf(stderr, "gpioWaveCreate failed\n");
            return -1;
        }

        if (gpioWaveTxSend(wave_id, PI_WAVE_MODE_ONE_SHOT) < 0) {
            gpioWaveDelete(wave_id);
            fprintf(stderr, "gpioWaveTxSend failed\n");
            return -1;
        }

        while (!g_stop && gpioWaveTxBusy()) {
            gpioDelay(10);
        }

        gpioWaveDelete(wave_id);
        sent += chunk_words;
    }

    return g_stop ? -2 : 0;
}

static int parse_words(int argc, char **argv, int start_idx, uint64_t **out_words, size_t *out_count)
{
    const int n = argc - start_idx;
    if (n <= 0) {
        return -1;
    }

    uint64_t *words = (uint64_t *)calloc((size_t)n, sizeof(uint64_t));
    if (words == NULL) {
        return -1;
    }

    for (int i = 0; i < n; i++) {
        char *end = NULL;
        errno = 0;
        unsigned long long value = strtoull(argv[start_idx + i], &end, 0);
        if (errno != 0 || end == argv[start_idx + i] || *end != '\0') {
            free(words);
            return -1;
        }
        words[i] = (uint64_t)value;
    }

    *out_words = words;
    *out_count = (size_t)n;
    return 0;
}

static void print_usage(const char *prog)
{
    fprintf(stderr,
            "Usage: %s [--use-ready] <word0> [word1 ...]\n"
            "  words: 64-bit values in hex (0x...) or decimal\n"
            "\n"
            "Default mode is fastest (DMA wave) and does not check READY_PIN.\n"
            "Use --use-ready for per-packet READY-checked transmission.\n",
            prog);
}

int main(int argc, char **argv)
{
    signal(SIGINT, handle_sigint);

    bool use_ready = false;
    int word_start = 1;

    if (argc >= 2 && strcmp(argv[1], "--use-ready") == 0) {
        use_ready = true;
        word_start = 2;
    }

    uint64_t *words = NULL;
    size_t word_count = 0;
    if (parse_words(argc, argv, word_start, &words, &word_count) != 0) {
        print_usage(argv[0]);
        return 1;
    }

    if (gpioInitialise() < 0) {
        fprintf(stderr, "gpioInitialise failed\n");
        free(words);
        return 1;
    }

    gpioSetMode(CLK_PIN, PI_OUTPUT);
    gpioSetMode(DVALID_PIN, PI_OUTPUT);
    gpioWrite(CLK_PIN, 0);
    gpioWrite(DVALID_PIN, 0);

    for (unsigned bit = 0; bit < 14; bit++) {
        gpioSetMode(DATA_PINS[bit], PI_OUTPUT);
        gpioWrite((unsigned)DATA_PINS[bit], 0);
    }

    gpioSetMode(READY_PIN, PI_INPUT);

    int rc = 0;
    if (use_ready) {
        rc = tx_words_ready_safe(words, word_count);
    } else {
        rc = tx_words_wave_fast(words, word_count);
    }

    gpioWrite(CLK_PIN, 0);
    gpioWrite(DVALID_PIN, 0);
    for (unsigned bit = 0; bit < 14; bit++) {
        gpioWrite((unsigned)DATA_PINS[bit], 0);
    }

    gpioTerminate();
    free(words);

    if (rc == -2) {
        fprintf(stderr, "Stopped by signal\n");
        return 130;
    }
    if (rc != 0) {
        return 1;
    }

    return 0;
}
