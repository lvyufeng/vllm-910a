# SPDX-License-Identifier: Apache-2.0
# Optional native build on Linux/aarch64 after sourcing the CANN environment.
ifndef ASCEND_HOME_PATH
$(error source the CANN set_env.sh first)
endif
OUT ?= ../../build/int8_head
ARCH := $(ASCEND_HOME_PATH)/aarch64-linux
CCEC := $(ASCEND_HOME_PATH)/tools/bisheng_compiler/bin/ccec
INC := $(addprefix -I$(ARCH)/,asc/impl/adv_api asc/impl/basic_api asc/impl/c_api \
       asc/impl/basic_api/reg_compute asc/impl/simt_api asc/impl/utils asc asc/include \
       asc/include/adv_api asc/include/basic_api asc/include/aicpu_api asc/include/c_api \
       asc/include/simt_api asc/include/utils tikcpp/tikcfw tikcpp/tikcfw/interface \
       tikcpp/tikcfw/impl include)
FLAGS := -O3 -std=c++17 --cce-aicore-lang --cce-aicore-arch=dav-c100 \
         --cce-aicore-only --cce-auto-sync --cce-mask-opt -DTILING_KEY_VAR=0 \
         -mllvm -cce-aicore-function-stack-size=16000 \
         -mllvm -cce-aicore-record-overflow=false -mllvm -cce-aicore-jump-expand=false \
         -mllvm -cce-aicore-mask-opt=false

.DELETE_ON_ERROR:
$(OUT)/lib910a_head.so: launch.c $(OUT)/prep.o $(OUT)/head.o Makefile
	cd "$(OUT)" && $(CC) -O2 -fPIC -shared -Wl,-z,defs -Wl,-z,noexecstack \
	    -I$(ARCH)/include -I$(ARCH)/pkg_inc -I$(ARCH)/pkg_inc/runtime \
	    "$(abspath $<)" -L$(ARCH)/lib64 -lruntime -o $(@F)

$(OUT)/prep.o: int8_prep_m_kernel.cpp Makefile
	@mkdir -p "$(OUT)"
	$(CCEC) $(FLAGS) $(INC) -c $< -o "$@"

$(OUT)/head.o: int8_lm_head_kernel.cpp Makefile
	@mkdir -p "$(OUT)"
	$(CCEC) $(FLAGS) $(INC) -c $< -o "$@"
