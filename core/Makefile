/*
 * ANYA: Passage Maze Axiom Implementation
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: MIT (Logic remains MIT, Core is GPL v2)
 */

CC = gcc
# Added -mavx for Ryzen or -mfpu=neon for ARM
CFLAGS = -Wall -O3 -I./include -I../common/include
LDFLAGS = -lrt -ldl -lfftw3 -lm

SRC = src/main.c src/anya_init_shm.c src/anya_resonance.c
OBJ = $(SRC:.c=.o)
TARGET = ../bin/anya_core

all: $(TARGET)

$(TARGET): $(OBJ)
	mkdir -p ../bin
	$(CC) $(OBJ) -o $(TARGET) $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@
