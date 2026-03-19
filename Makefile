/*
 * ANYA: Amodal Non-Neural Yield Architecture (Root Orchestrator)
 * Copyright (C) 2026 Diptopal Basu (embeddedfreedom)
 * License: GPL v2 (Orchestration logic)
 */

# Directories
CORE_DIR   = core
AXIOM_DIR  = axioms/passage_maze
BIN_DIR    = bin

# Binary Names
CORE_BIN   = anya_core
AXIOM_SO   = passage_logic.so

.PHONY: all directories core axioms clean

all: directories core axioms
	@echo "--- Assembling ANYA Sovereign Environment ---"
	cp $(CORE_DIR)/$(CORE_BIN) $(BIN_DIR)/
	cp $(AXIOM_DIR)/$(AXIOM_SO) $(BIN_DIR)/
	@echo "Assembly Complete: Check the /$(BIN_DIR) folder."

directories:
	@mkdir -p $(BIN_DIR)

core:
	$(MAKE) -C $(CORE_DIR)

axioms:
	$(MAKE) -C $(AXIOM_DIR)

clean:
	$(MAKE) -C $(CORE_DIR) clean
	$(MAKE) -C $(AXIOM_DIR) clean
	rm -rf $(BIN_DIR)