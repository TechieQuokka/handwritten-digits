CC     = gcc
CFLAGS = -Wall -O2 -lm

TARGET = mnist_nn
SRCS   = main.c network.c forward.c backward.c data.c train.c

all:
	$(CC) $(SRCS) -o $(TARGET) $(CFLAGS)

clean:
	rm -f $(TARGET)
