#include "string_utils.h"

int string_length(const char* str) {
    int len = 0;
    while (str[len] != '\0') {
        len++;
    }
    return len;
}

int string_compare(const char* str1, const char* str2) {
    while (*str1 && (*str1 == *str2)) {
        str1++;
        str2++;
    }
    return (unsigned char)*str1 - (unsigned char)*str2;
}

char* string_copy(char* dest, const char* src) {
    char* ptr = dest;
    while (*src) {
        *dest++ = *src++;
    }
    *dest = '\0';
    return ptr;
}
