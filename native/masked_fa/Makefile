# SPDX-License-Identifier: Apache-2.0
# Minimal ACL launcher for the Qwen4 TBE masked flash-attention objects.
#
# Build on a host with the CANN headers:
#   make -C native/masked_fa ASCEND_HOME_PATH=/path/to/cann
# or, with the CANN environment sourced:
#   make -C native/masked_fa
#
# The output directory defaults to build/masked_fa and is created on demand.
OUT ?= ../../build/masked_fa
LIB := libqwen4_fa.so
CC ?= gcc
CFLAGS ?= -O2 -fPIC -Wall -Wextra
ARCH := $(ASCEND_HOME_PATH)/aarch64-linux
INCLUDES := -I$(ARCH)/include -I$(ARCH)/pkg_inc -I$(ARCH)/pkg_inc/runtime
LIBS := -L$(ARCH)/lib64 -lascendcl -lruntime

.PHONY: all
all: $(OUT)/$(LIB)

$(OUT)/$(LIB): qwen4_fa_lib.c Makefile
	@if [ -z "$(ASCEND_HOME_PATH)" ]; then \
	  echo "ASCEND_HOME_PATH is not set; source CANN set_env.sh or pass ASCEND_HOME_PATH=..." >&2; exit 2; \
	fi
	mkdir -p "$(OUT)"
	$(CC) -shared $(CFLAGS) $(INCLUDES) qwen4_fa_lib.c $(LIBS) -o "$@"
