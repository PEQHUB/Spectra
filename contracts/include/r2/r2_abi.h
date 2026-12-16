#ifndef R2_ABI_H
#define R2_ABI_H
/*
 * Native Renderer ABI version. Bump MINOR for additive changes, MAJOR for breaking ones.
 * Native compares these against the handshake from Java and refuses to boot on a
 * MAJOR mismatch. Keep in sync with the Java mirror:
 *   mod/src/main/java/com/renderer/seam/R2Abi.java
 */
#define R2_ABI_MAJOR 1u
#define R2_ABI_MINOR 4u

#endif /* R2_ABI_H */
