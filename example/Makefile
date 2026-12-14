# Build a shared library from the C engine so the Python example can load it
# with ctypes. The static libdeepcw.a cannot be loaded by ctypes, and its objects
# are not position-independent, so the sources are recompiled here with -fPIC.

CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Wpedantic -fPIC
CPPFLAGS ?= -I../include -I../src
LDFLAGS ?=
LDLIBS ?= -lm

ROOT := ..
SRCS := $(filter-out $(ROOT)/src/main.c,$(wildcard $(ROOT)/src/*.c))
OBJS := $(patsubst $(ROOT)/src/%.c,build/obj/%.o,$(SRCS))

LIB := build/libdeepcw.so

.PHONY: all clean

all: $(LIB)

$(LIB): $(OBJS)
	$(CC) -shared $(LDFLAGS) -o $@ $^ $(LDLIBS)

build/obj/%.o: $(ROOT)/src/%.c | build/obj
	$(CC) $(CFLAGS) $(CPPFLAGS) -MMD -MP -c $< -o $@

build/obj:
	@mkdir -p $@

clean:
	rm -rf build

-include $(OBJS:.o=.d)
