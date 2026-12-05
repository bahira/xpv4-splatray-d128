CC      ?= gcc
CFLAGS  ?= -O3 -march=native -Wall -Wextra
LDLIBS  ?= -lm

xp_splatray_d128: xp_splatray_d128.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

run: xp_splatray_d128
	./xp_splatray_d128

clean:
	rm -f xp_splatray_d128 xp_splatray_d128.exe

.PHONY: run clean
