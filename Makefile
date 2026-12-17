CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic
PICFLAGS ?= -fPIC
CPPFLAGS ?= -Iinclude -Isrc
LDFLAGS ?=
LDLIBS ?= -lm

BUILD := build
LIB := $(BUILD)/libdeepcw.a
SHLIB := $(BUILD)/libdeepcw.so
BIN := $(BUILD)/deepcw-decode

SRCS := $(wildcard src/*.c)
OBJS := $(patsubst src/%.c,$(BUILD)/%.o,$(SRCS))
LIBOBJS := $(filter-out $(BUILD)/main.o,$(OBJS))

TEST_NAMES := test_audio test_model test_decode test_stream
TEST_BINS := $(addprefix $(BUILD)/,$(TEST_NAMES))

BENCH := $(BUILD)/bench
BENCH_SRCS := tools/bench.c $(filter-out src/main.c,$(SRCS))

.PHONY: all test clean asan bench

all: $(LIB) $(SHLIB) $(BIN)

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.c | $(BUILD)
	$(CC) $(CFLAGS) $(PICFLAGS) $(CPPFLAGS) -MMD -MP -c $< -o $@

$(LIB): $(LIBOBJS)
	$(AR) rcs $@ $^

$(SHLIB): $(LIBOBJS)
	$(CC) -shared $(LDFLAGS) -o $@ $^ $(LDLIBS)

$(BIN): $(BUILD)/main.o $(LIB)
	$(CC) $(CFLAGS) $(CPPFLAGS) $(BUILD)/main.o $(LIB) $(LDFLAGS) -o $@ $(LDLIBS)

$(BUILD)/test_%: tests/test_%.c $(LIB)
	$(CC) $(CFLAGS) $(CPPFLAGS) $< $(LIB) $(LDFLAGS) -o $@ $(LDLIBS)

test: $(TEST_BINS)
	@for isa in native scalar avx2 avx512; do \
	  echo "== $$isa =="; \
	  for t in $(TEST_BINS); do \
	    echo " - $$t"; \
	    if [ "$$isa" = native ]; then \
	      env -u DEEPCW_SIMD ./$$t || exit 1; \
	    else \
	      DEEPCW_SIMD=$$isa ./$$t || exit 1; \
	    fi; \
	  done; \
	  echo ""; \
	done

bench: $(BENCH)
	./$(BENCH) $(BENCH_ARGS)

$(BENCH): $(BENCH_SRCS) | $(BUILD)
	$(CC) $(CFLAGS) -DDC_BENCH $(CPPFLAGS) $(BENCH_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

asan:
	$(MAKE) clean
	$(MAKE) CFLAGS="$(CFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1" \
	        LDFLAGS="$(LDFLAGS) -fsanitize=address,undefined" test

clean:
	rm -rf $(BUILD)

-include $(OBJS:.o=.d)
