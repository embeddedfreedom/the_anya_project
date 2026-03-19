/*
 * ANYA: Passage Maze Axiom Implementation
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: MIT (Logic remains MIT, Core is GPL v2)
 */


# ANYA: Passage Maze Axiom Build
# Links the Master Portal with the Implementation Logic

CC = gcc
CFLAGS = -Wall -O3 -fPIC -I../../common/include -I../../core/include
TARGET = ../../bin/passage_logic.so

# Link both the Portal and the Logic into one object
SRC = src/passage_master.c src/passage_logic.c

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p ../../bin
	$(CC) $(CFLAGS) -shared $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)
