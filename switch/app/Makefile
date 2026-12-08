# TegraNova AI Studio - native NRO build (devkitA64 + libnx).
# All paths are relative to this directory; the shared sources live in ../../src.
.SUFFIXES:
ifeq ($(strip $(DEVKITPRO)),)
$(error "Please set DEVKITPRO in your environment (export DEVKITPRO=/opt/devkitpro)")
endif
PORTLIBS_PATH ?= $(DEVKITPRO)/portlibs
include $(DEVKITPRO)/libnx/switch_rules

TARGET      :=  TegraNova
BUILD       :=  build
SOURCES     :=  source \
                ../../src/core \
                ../../src/engines \
                ../../src/engines/llm \
                ../../src/engines/media \
                ../../src/backends/cpu \
                ../../src/runtime \
                ../../src/memory \
                ../../src/modelhub \
                ../../src/providers \
                ../../src/api \
                ../../src/tools \
                ../../src/ui \
                ../../src/diag \
                ../../src/platform/horizon \
                ../../third_party/lua
INCLUDES    :=  ../../include ../../third_party/stb ../../third_party/lua
APP_TITLE   :=  TegraNova AI Studio
APP_AUTHOR  :=  TegraNova
APP_VERSION :=  0.1.0

ARCH      :=  -march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE
CFLAGS    :=  -g -Wall -O2 -ffunction-sections $(ARCH) $(DEFINES)
CFLAGS    +=  $(INCLUDE) -D__SWITCH__ -DTEGRANOVA_SWITCH=1 -DTEGRANOVA_WITH_MBEDTLS=1 -DLUA_USE_C89
CXXFLAGS  :=  $(CFLAGS) -std=gnu++17 -fno-exceptions -fno-rtti
LDFLAGS   =   -specs=$(DEVKITPRO)/libnx/switch.specs -g $(ARCH) -Wl,-Map,$(notdir $*.map)
LIBS      :=  -lmbedtls -lmbedx509 -lmbedcrypto -ldeko3d -lnx
LIBDIRS   :=  $(PORTLIBS) $(LIBNX)

ifneq ($(BUILD),$(notdir $(CURDIR)))
export OUTPUT   :=  $(CURDIR)/$(TARGET)
export TOPDIR   :=  $(CURDIR)
export VPATH    :=  $(foreach dir,$(SOURCES),$(CURDIR)/$(dir))
export DEPSDIR  :=  $(CURDIR)/$(BUILD)
CFILES          :=  $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.c)))
CPPFILES        :=  $(foreach dir,$(SOURCES),$(notdir $(wildcard $(dir)/*.cpp)))
export OFILES   :=  $(CPPFILES:.cpp=.o) $(CFILES:.c=.o) gpu_shader.o
ifeq ($(strip $(CPPFILES)),)
export LD       :=  $(CC)
else
export LD       :=  $(CXX)
endif
export INCLUDE  :=  $(foreach dir,$(INCLUDES),-I$(CURDIR)/$(dir)) \
                    $(foreach dir,$(LIBDIRS),-I$(dir)/include) -I$(CURDIR)/$(BUILD)
export LIBPATHS :=  $(foreach dir,$(LIBDIRS),-L$(dir)/lib)
export APP_ICON :=  $(TOPDIR)/icon.jpg
export NROFLAGS +=  --icon=$(APP_ICON) --nacp=$(CURDIR)/$(TARGET).nacp
export NACPFLAGS += --create "$(APP_TITLE)" "$(APP_AUTHOR)" "$(APP_VERSION)"

.PHONY: all clean
all: $(BUILD)
	@$(MAKE) --no-print-directory -C $(BUILD) -f $(CURDIR)/Makefile
$(BUILD):
	@mkdir -p $@
clean:
	@rm -fr $(BUILD) $(TARGET).nro $(TARGET).nacp $(TARGET).elf
else
.PHONY: all
DEPENDS := $(OFILES:.o=.d)
all: $(OUTPUT).nro
brand.o: $(TOPDIR)/../../src/ui/brand_data.inc
$(OUTPUT).nro: $(OUTPUT).elf $(OUTPUT).nacp $(APP_ICON)
$(OUTPUT).elf: $(OFILES)
gpu_probe.dksh: $(TOPDIR)/source/gpu_probe.comp
	uam -s comp -o $@ $<
gpu_q8_matvec.dksh: $(TOPDIR)/source/gpu_q8_matvec.comp
	uam -s comp -o $@ $<
gpu_shader.o: $(TOPDIR)/source/gpu_shader.S gpu_probe.dksh gpu_q8_matvec.dksh
	$(CC) $(ARCH) -c -o $@ $<
$(OFILES_SRC): $(HFILES_BIN)
endif
