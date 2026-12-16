#ifndef WORLD_RT_RANDOM_GLSL
#define WORLD_RT_RANDOM_GLSL

// The path tracer's random numbers: a hash of a seed, and the next number
// of a seed's sequence, in [0, 1).

uint hashSeed(uint value) {
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

float nextRandom(inout uint seed) {
    seed = hashSeed(seed);
    return float(seed & 0x00ffffffu) / 16777216.0;
}

#endif
