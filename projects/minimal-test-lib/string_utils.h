#ifndef STRING_UTILS_H
#define STRING_UTILS_H

/**
 * Get the length of a string (excluding null terminator)
 */
int string_length(const char* str);

/**
 * Compare two strings
 * Returns 0 if equal, non-zero otherwise
 */
int string_compare(const char* str1, const char* str2);

/**
 * Copy source string to destination
 * Returns destination pointer
 */
char* string_copy(char* dest, const char* src);

#endif // STRING_UTILS_H
