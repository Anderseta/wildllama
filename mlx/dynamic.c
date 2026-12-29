#include "dynamic.h"

#include <stdio.h>

#ifdef _WIN32
#include <windows.h>
#include <stdlib.h>

static void* mlx_dlopen(const char* path) {
    // Go supplies an absolute UTF-8 path. Search beside this library
    // without temporarily changing the DLL directory for other threads.
    int len = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, NULL, 0);
    if (!len) return NULL;
    wchar_t* wide = calloc((size_t)len, sizeof(*wide));
    if (!wide) return NULL;
    void* h = NULL;
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, wide, len)) {
        h = (void*) LoadLibraryExW(wide, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
    }
    free(wide);
    return h;
}

#define DLCLOSE(handle) FreeLibrary((HMODULE)(handle))
#else
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <libgen.h>
#endif
#include <dlfcn.h>
static void* mlx_dlopen(const char* path) {
    return dlopen(path, RTLD_LAZY | RTLD_GLOBAL);
}
#define DLCLOSE(handle) dlclose(handle)
#endif

static int mlx_dynamic_open(mlx_dynamic_handle* handle, const char* path) {
    handle->ctx = mlx_dlopen(path);
    if (handle->ctx == NULL) {
        return 1;
    }
    return 0;
}

int mlx_dynamic_load(mlx_dynamic_handle* handle, const char *path) {
    return mlx_dynamic_open(handle, path);
}

void mlx_dynamic_unload(mlx_dynamic_handle* handle) {
    if (handle->ctx) {
        DLCLOSE(handle->ctx);
        handle->ctx = NULL;
    }
}
