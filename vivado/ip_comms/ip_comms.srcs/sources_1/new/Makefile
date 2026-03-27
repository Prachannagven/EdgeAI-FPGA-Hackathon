CC := gcc
CFLAGS := -O3 -march=native -flto -Wall -Wextra -std=c11
LDFLAGS := -lpigpio -lrt -lpthread

TARGET := rpi_gpio_tx
SRC := rpi_gpio_tx.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
