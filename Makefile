# make build    the solver, the legacy baseline, the Rust field tool and the Go sweep runner
# make test     every suite
# make demo     a lid-driven cavity checked against published data, with a picture
# make results  every experiment, then the figures (about 12 minutes on two cores)

CXX ?= g++
CC ?= gcc
# -ffp-contract=off: no fused multiply-add, so that every kernel rounds the same way and gives the same bits.
COMMON := -std=c++17 -O3 -fopenmp -ffp-contract=off -Wall -Wextra -Isolver
ARCH := $(shell uname -m)

OBJECTS := build/obj/lattice.o build/obj/kernels_scalar.o build/obj/kernels_auto.o build/obj/kernel_table.o
ifeq ($(ARCH),x86_64)
OBJECTS += build/obj/kernels_avx2.o build/obj/kernels_avx512.o
endif

.PHONY: build test test-cpp test-rust test-go test-python demo results clean

build: build/lbm build/lbm_legacy build/test_solver fieldtool/target/release/fieldtool build/sweep

build/obj/%.o: solver/%.cpp solver/*.h
	@mkdir -p build/obj
	$(CXX) $(COMMON) -c $< -o $@

# The scalar kernels: the same -O3, with the vectorizers off.
build/obj/kernels_scalar.o: solver/kernels_scalar.cpp solver/*.h
	@mkdir -p build/obj
	$(CXX) $(COMMON) -fno-tree-vectorize -fno-tree-slp-vectorize -c $< -o $@

# The compiler's own vectorization, for the machine this is built on.
build/obj/kernels_auto.o: solver/kernels_auto.cpp solver/*.h
	@mkdir -p build/obj
	$(CXX) $(COMMON) -march=native -c $< -o $@

build/obj/kernels_avx2.o: solver/kernels_avx2.cpp solver/*.h
	@mkdir -p build/obj
	$(CXX) $(COMMON) -mavx2 -c $< -o $@

build/obj/kernels_avx512.o: solver/kernels_avx512.cpp solver/*.h
	@mkdir -p build/obj
	$(CXX) $(COMMON) -mavx512f -c $< -o $@

build/lbm: build/obj/main.o $(OBJECTS)
	$(CXX) $(COMMON) $^ -o $@

build/test_solver: build/obj/test_solver.o $(OBJECTS)
	$(CXX) $(COMMON) $^ -o $@

build/lbm_legacy: legacy/lbm_legacy.c
	@mkdir -p build
	$(CC) -std=c99 -O2 -Wall -Wextra $< -o $@ -lm

fieldtool/target/release/fieldtool: $(wildcard fieldtool/src/*.rs) fieldtool/Cargo.toml
	cd fieldtool && cargo build --release

build/sweep: $(wildcard sweep/*.go)
	@mkdir -p build
	cd sweep && go build -o ../build/sweep .

test: test-cpp test-rust test-go test-python

test-cpp: build/test_solver
	build/test_solver

test-rust:
	cd fieldtool && cargo test --release

test-go:
	cd sweep && go vet ./... && go test ./...

test-python: build
	python3 -m pytest

demo: build
	python3 scripts/demo.py

results: build
	python3 experiments/run_all.py
	python3 scripts/report.py

clean:
	rm -rf build fieldtool/target artifacts .pytest_cache
	find . -name __pycache__ -prune -exec rm -rf {} +
