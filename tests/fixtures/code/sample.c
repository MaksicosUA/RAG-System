/* Greeting helpers used as a chunker fixture. */
#include <stdio.h>
#include <string.h>

struct greeter {
    const char *name;
};

static void greeter_init(struct greeter *g, const char *name) {
    g->name = name;
}

int greeter_greet(const struct greeter *g, char *out, size_t size) {
    return snprintf(out, size, "Hello, %s", g->name);
}

int main(void) {
    struct greeter g;
    char buf[64];
    greeter_init(&g, "world");
    greeter_greet(&g, buf, sizeof buf);
    puts(buf);
    return 0;
}
