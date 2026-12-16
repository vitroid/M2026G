# Build & verification Makefile for M2026G (macOS Homebrew GCC / Linux GCC)
UNAME_S := $(shell uname -s)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CXX),default)
    CXX := /opt/homebrew/bin/g++-16
  endif
  DEVELOPER_DIR ?= /Library/Developer/CommandLineTools
  SDKROOT ?= /Library/Developer/CommandLineTools/SDKs/MacOSX.sdk
  ENV_PREFIX := DEVELOPER_DIR=$(DEVELOPER_DIR)
  SYSROOT_FLAGS := -isysroot $(SDKROOT)
else
  ifeq ($(origin CXX),default)
    CXX := g++
  endif
  ENV_PREFIX :=
  SYSROOT_FLAGS :=
endif

CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra $(SYSROOT_FLAGS)
BIN_DIR := bin

CORE_TARGETS := \
  $(BIN_DIR)/theorem1_witness_prod \
  $(BIN_DIR)/theorem1_sys_check \
  $(BIN_DIR)/optimize_p_odd_basis \
  $(BIN_DIR)/ice3d_series \
  $(BIN_DIR)/ice3d_tm \
  $(BIN_DIR)/theorem2b_rosette_sweep \
  $(BIN_DIR)/theorem2d_dual_lower \
  $(BIN_DIR)/theorem2d_dual_sliced \
  $(BIN_DIR)/max395_theorem2b_12t \
  $(BIN_DIR)/verify_12t

.PHONY: all test verify verify-fast verify-lean verify-lower paper paper-en paper-ja clean

all: $(BIN_DIR) $(CORE_TARGETS)

# Automated verification suite for all claims C1-C6 & bilingual manuscript sync (~11s)
test:
	python3 -m unittest discover -s tests -v

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/%: src/%.cpp | $(BIN_DIR)
	$(ENV_PREFIX) $(CXX) $(CXXFLAGS) $< -o $@

$(BIN_DIR)/verify_12t: scripts/verify_theorem2b_12t_standalone.cpp | $(BIN_DIR)
	$(ENV_PREFIX) $(CXX) $(CXXFLAGS) $< -o $@

# Zero-float, 100-bit pure-integer rigorous interval-arithmetic verification (~12s)
verify:
	python3 scripts/verify_theorem2b_interval.py data/theorem2b_rosette_best_cert.txt

# Fast IEEE-754 double-precision cross-check (~3.7s)
verify-fast:
	python3 scripts/verify_theorem2b_cert.py data/theorem2b_rosette_best_cert.txt

# Machine-check abstract algebraic and variational lemmas in Lean 4 (zero sorry)
verify-lean:
	cd lean && lake build

# Quick local Collatz-Wielandt check on 4x5 (~4s)
verify-lower: $(BIN_DIR)/theorem2d_dual_sliced
	./$(BIN_DIR)/theorem2d_dual_sliced 4 5 12 4

paper: paper-en paper-ja

paper-en:
	cd paper && pdflatex -interaction=nonstopmode M2026G_chemrxiv.tex && pdflatex -interaction=nonstopmode M2026G_chemrxiv.tex

paper-ja:
	cd paper && lualatex -interaction=nonstopmode M2026G_ja.tex && lualatex -interaction=nonstopmode M2026G_ja.tex

clean:
	rm -rf $(BIN_DIR) paper/*.aux paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk
