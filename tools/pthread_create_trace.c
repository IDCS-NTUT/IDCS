#define _GNU_SOURCE
#include <dlfcn.h>
#include <execinfo.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int (*real_pthread_create)(pthread_t *, const pthread_attr_t *,
                                  void *(*)(void *), void *);

int pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                   void *(*start_routine)(void *), void *arg) {
    if (!real_pthread_create)
        real_pthread_create = dlsym(RTLD_NEXT, "pthread_create");
    int rc = real_pthread_create(thread, attr, start_routine, arg);
    const char *path = getenv("PTHREAD_CREATE_TRACE");
    if (path && rc == 0) {
        void *frames[16];
        int count = backtrace(frames, 16);
        Dl_info info = {0};
        dladdr(count > 2 ? frames[2] : frames[0], &info);
        struct timespec now;
        clock_gettime(CLOCK_MONOTONIC, &now);
        FILE *out = fopen(path, "a");
        if (out) {
            fprintf(out, "%lld.%09ld %s %s\n", (long long)now.tv_sec, now.tv_nsec,
                    info.dli_fname ? info.dli_fname : "?",
                    info.dli_sname ? info.dli_sname : "?");
            fclose(out);
        }
    }
    return rc;
}
