HIPCC   := hipcc
CFLAGS  := -O2
TARGET  := nms_kernel
SRC     := nms_kernel.cpp

$(TARGET): $(SRC)
	$(HIPCC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)

.PHONY: clean
