// Physically based volumetric weather for the camera overlay (GOAL.md G6):
// Marshall-Palmer raindrop streaks, fluttering snow flurries, roof/tree-occluded
// rain curtains & wind-swept squall sheets, dry-biome virga, primary/secondary
// rainbows, visibility haze and morning valley radiation fog. Driven directly by
// the world's GPU precipitation map (native/src/frame/world_rt_weather.h,
// world_rt_precipitation.h). world_rt.rgen includes this after
// world_rt_clouds.glsl and world_rt_particles.glsl.

// Rain is projected once per world event by minecraft_particle_sheets.hlsl.
// Snowflakes move in a grid of 0.55 m cells, wrapped at 1024 cells.
layout(set = 0, binding = 37, std430) readonly buffer RainPixels { uint values[]; } rainPixels;
const float kPrecipitationCell = 0.55;
// Approximate terminal speed of a 5 mm snow aggregate (Locatelli and Hobbs 1974).
const float kSnowSpeed = 1.0;
// Exact per-block-column traversal stretch for rain curtains; past this, the
// precipitation map's 4x4 cell and 16x16 chunk covers take over.
const float kMediumNear = 64.0;

const uint kPrecipitationRain = 1u;
const uint kPrecipitationSnow = 2u;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer PrecipitationMap {
    uint v[];
};

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer PrecipitationCovers {
    uvec4 v[];
};
const uint kPrecipitationCellsOffset = 128u * 128u * 1024u;
const uint kPrecipitationChunksOffset = kPrecipitationCellsOffset + 128u * 128u * 256u;

PrecipitationCovers precipitationCovers(uint offset) {
    const uvec2 base = cameraHistory.visuals.weather.mapAddress.xy;
    const uint low = base.x + offset;
    return PrecipitationCovers(uvec2(low, base.y + (low < base.x ? 1u : 0u)));
}

// A chunk's tag: its x and z past the 128 the map's slots wrap at.
uint precipitationTag(ivec2 chunk) {
    return (uint(chunk.x >> 7) & 0xFFFFu) | ((uint(chunk.y >> 7) & 0xFFFFu) << 16u);
}

// Whether the map holds the chunk: the camera's dimension's, within the
// chunks it holds (WorldRtWeatherGpuData.mapBounds).
bool precipitationHeld(ivec2 chunk) {
    const WorldRtWeatherGpuData weather = cameraHistory.visuals.weather;
    return weather.map.z != 0 && all(greaterThanEqual(chunk, weather.mapBounds.xy))
        && all(lessThanEqual(chunk, weather.mapBounds.zw));
}

// Whether the map's slot of the chunk holds it: its tile copied there, not
// another's the slot wraps to that is still to be replaced.
bool precipitationOwned(ivec2 chunk) {
    if (!precipitationHeld(chunk)) {
        return false;
    }
    const uvec2 slot = uvec2(chunk & 127);
    return precipitationCovers(kPrecipitationChunksOffset).v[slot.y * 128u + slot.x].w == precipitationTag(chunk);
}

// A block column's record in a slot already found to hold its chunk.
uint precipitationOwnedColumn(ivec2 block) {
    const uvec2 chunk = uvec2((block >> 4) & 127);
    const uvec2 local = uvec2(block & 15);
    return PrecipitationMap(cameraHistory.visuals.weather.mapAddress.xy)
        .v[(chunk.y * 128u + chunk.x) * 256u + local.y * 16u + local.x];
}

uint precipitationColumn(ivec2 block) {
    return precipitationOwned(block >> 4) ? precipitationOwnedColumn(block) : 0u;
}

uint precipitationRecord(vec2 xz) {
    return precipitationColumn(ivec2(floor(xz)));
}

bool precipitationKnown(uint record) {
    return (record >> 26u) != 0u;
}

// The first y rain does not fall below (Level.getHeight(MOTION_BLOCKING)).
float precipitationHeight(uint record) {
    return float(int(record & 4095u) - 2048);
}

// The lowest y snow falls at in this column.
float precipitationSnowFrom(uint record) {
    return float(int((record >> 12u) & 16383u) - 8192);
}

// What falls at height y of the record's column, open to the sky above its
// height: 0 nothing, kPrecipitationRain, or from the snow line up,
// kPrecipitationSnow.
uint precipitationAt(uint record, float y) {
    if ((record >> 26u) != 1u || y < precipitationHeight(record)) {
        return 0u;
    }
    return floor(y) >= precipitationSnowFrom(record) ? kPrecipitationSnow : kPrecipitationRain;
}

// The share of a ray segment rising from y0 to y1 that lies in [low, high),
// and the midpoint height of that overlap.
float heightShare(float y0, float y1, float low, float high, out float middle) {
    middle = 0.5 * (low + high);
    if (!(high > low)) {
        return 0.0;
    }
    const float rise = y1 - y0;
    if (abs(rise) < 1.0e-4) {
        middle = y0;
        return y0 >= low && y0 < high ? 1.0 : 0.0;
    }
    const float a = clamp(min((low - y0) / rise, (high - y0) / rise), 0.0, 1.0);
    const float b = clamp(max((low - y0) / rise, (high - y0) / rise), 0.0, 1.0);
    middle = y0 + rise * 0.5 * (a + b);
    return b - a;
}

float heightShare(float y0, float y1, float low, float high) {
    float middle;
    return heightShare(y0, y1, low, high, middle);
}

// Virga evaporating below the storm deck over dry biomes (Rogers & Yau 1989).
float virgaShare(float y0, float y1, float evaporated, float top) {
    float middle;
    const float share = heightShare(y0, y1, evaporated, top, middle);
    return share * clamp((middle - evaporated) / max(top - evaporated, 1.0), 0.0, 1.0);
}

// Fraction of a vertical interval above a line distributed between a
// cover's two height limits. Integrate the linear ramp rather than testing
// the midpoint. A uniform height is a step, including on a horizontal ray.
float aboveCover(float y0, float y1, vec2 limits) {
    const float width = limits.y - limits.x;
    if (width <= 0.0) return heightShare(y0, y1, limits.x, 1.0e9);
    const float lower = min(y0, y1);
    const float upper = max(y0, y1);
    if (upper <= limits.x) return 0.0;
    if (lower >= limits.y) return 1.0;
    const vec2 ramp = clamp((vec2(lower, upper) - limits.x) / width, 0.0, 1.0);
    if (upper - lower < 1.0e-4) return 0.5 * (ramp.x + ramp.y);
    const float lengthInRamp = min(upper, limits.y) - max(lower, limits.x);
    return (0.5 * (ramp.x + ramp.y) * lengthInRamp + max(upper - limits.y, 0.0)) / (upper - lower);
}

// The length in each medium (m) inside one actual map interval. Coverage
// includes unknown columns in its denominator, so missing data adds nothing.
// See mesh/biome_climate.cpp, precipitation_cover.
vec2 coveredWeather(uvec4 cover, float y0, float y1, float span, float top, float evaporated) {
    const vec2 roofs = vec2(int(cover.z << 16u) >> 16, int(cover.z) >> 16);
    if (max(y0, y1) < roofs.x || min(y0, y1) >= top) return vec2(0.0);
    const vec2 snowLines = vec2(int(cover.y << 16u) >> 16, int(cover.y) >> 16);
    const vec4 shares = vec4(uvec4(cover.x, cover.x >> 8u, cover.x >> 16u, cover.x >> 24u) & 255u) / 255.0;
    const float below = heightShare(y0, y1, -1.0e9, top);
    const float lo = min(y0, top);
    const float hi = min(y1, top);
    const float open = aboveCover(lo, hi, roofs);
    const float snow = min(shares.x, shares.z + shares.w * aboveCover(lo, hi, snowLines));
    const float virga = shares.y * virgaShare(y0, y1, max(evaporated, roofs.y + 16.0), top);
    return span * (open * below * vec2(shares.x - snow, snow) + vec2(virga, 0.0));
}

// Whether the sky stands open above p: checked against the precipitation map,
// falling back to a vertical ray query on unknown columns.
bool skyOpenAbove(vec3 p) {
    const uint record = precipitationRecord(p.xz);
    if (precipitationKnown(record)) {
        return p.y >= precipitationHeight(record) - 0.5;
    }
    rayQueryEXT query;
    const vec3 origin = p + vec3(0.0, kRayOriginOffset, 0.0);
    rayQueryInitializeEXT(query, topLevelAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
        kRayMaskScene, origin, 0.0, vec3(0.0, 1.0, 0.0), 512.0);
    while (rayQueryProceedEXT(query)) {
        const float t = carvedBlockEntry(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false),
            rayQueryGetIntersectionPrimitiveIndexEXT(query, false), origin, vec3(0.0, 1.0, 0.0), 0.0, 512.0);
        if (t >= 0.0) {
            rayQueryGenerateIntersectionEXT(query, t);
        }
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

uint weatherHash(ivec3 cell) {
    const uvec3 v = uvec3(cell) * uvec3(1597334673u, 3812015801u, 2798796415u);
    uint n = (v.x ^ v.y ^ v.z) * 1597334673u;
    n ^= n >> 16u;
    n *= 0x7feb352du;
    n ^= n >> 15u;
    return n;
}

float weatherHenyeyGreenstein(float cosScattering, float g) {
    const float denominator = 1.0 + g * g - 2.0 * g * cosScattering;
    return (1.0 - g * g) / (4.0 * kPi * denominator * sqrt(denominator));
}

// Raindrop scattering sheen and Lorenz-Mie primary/secondary rainbows
// (Laven 2003, Descartes' angles at 610, 550 and 465 nm + Alexander's band).
vec3 rainDropSheen(float cosAntisolar) {
    return vec3(0.86 * weatherHenyeyGreenstein(-cosAntisolar, 0.8) + 0.07 / (4.0 * kPi));
}

vec3 rainBows(float cosAntisolar) {
    const float theta = acos(clamp(cosAntisolar, -1.0, 1.0));
    const vec3 primary = vec3(0.7359, 0.7331, 0.7261);
    const vec3 secondary = vec3(0.8855, 0.8905, 0.9032);
    const vec3 fromPrimary = (vec3(theta) - primary) / 0.012;
    const vec3 fromSecondary = (vec3(theta) - secondary) / 0.016;
    return 0.025 / 0.0885 * exp(-fromPrimary * fromPrimary)
        + 0.025 / 1.574 * vec3(lessThan(vec3(theta), primary))
        + 0.01 / 0.1388 * exp(-fromSecondary * fromSecondary)
        + 0.01 / 10.22 * vec3(greaterThan(vec3(theta), secondary));
}

vec3 rainPhase(float cosAntisolar) {
    return 0.5 * vec3(weatherHenyeyGreenstein(-cosAntisolar, 0.95)) + 0.5 * rainDropSheen(cosAntisolar);
}

vec3 snowPhase(float cosAntisolar) {
    return vec3(weatherHenyeyGreenstein(-cosAntisolar, 0.75));
}

// Mean sky dome radiance under the cloud layer. Restores the Prague sky scale
// divided out below storm decks before applying dome.x (Bohren transmission)
// so precipitation and haze are never double-darkened.
vec3 weatherDomeRadiance(vec3 bodyLight, vec3 toBody) {
    const vec4 dome = cameraHistory.visuals.weather.dome;
    if (cameraHistory.visuals.clouds.optics2.w <= 0.5) {
        return zenithSkyRadiance();
    }
    const float skyFactor = clamp(cameraHistory.sky.pragueView.y + cameraHistory.sky.pragueView.z, 0.04, 1.0);
    const vec3 sky = zenithSkyRadiance() / skyFactor;
    return sky * dome.x + bodyLight * max(toBody.y, 0.0) * (dome.y * 0.50);
}

// Closest approach of ray (origin, direction) to segment [a, b].
float raySegmentDistance(vec3 origin, vec3 direction, vec3 a, vec3 b, out float along, out float segT) {
    const vec3 ab = b - a;
    const vec3 w = origin - a;
    const float lengthSquared = max(dot(ab, ab), 1.0e-10);
    const float b_ = dot(direction, ab);
    const float d_ = dot(direction, w);
    const float e_ = dot(ab, w);
    const float denominator = lengthSquared - b_ * b_;
    float s = denominator > 1.0e-10 ? clamp((e_ - b_ * d_) / denominator, 0.0, 1.0) : 0.0;
    along = dot(a + ab * s - origin, direction);
    if (along < 0.0) {
        along = 0.0;
        s = clamp(-e_ / lengthSquared, 0.0, 1.0);
    }
    segT = s;
    return length(origin + direction * along - (a + ab * s));
}

vec4 columnStretch(uint record, vec3 origin, vec3 direction, float a, float b, float reach, vec2 resolved,
        vec2 extinction, float top, float evaporated) {
    const uint kind = record >> 26u;
    vec4 stretch = vec4(0.0);
    if (!(b > a) || kind == 0u) {
        return stretch;
    }
    const float height = precipitationHeight(record);
    const float snowFrom = precipitationSnowFrom(record);
    for (int part = 0; part < 2; ++part) {
        const float from = part == 0 ? a : max(a, reach);
        const float to = part == 0 ? min(b, reach) : b;
        if (!(to > from)) {
            continue;
        }
        const float y0 = origin.y + direction.y * from;
        const float y1 = origin.y + direction.y * to;
        if (kind == 1u) {
            const vec2 kept = part == 0 ? vec2(1.0) - resolved : vec2(1.0);
            const float rain = (to - from) * heightShare(y0, y1, height, min(snowFrom, top));
            const float snow = (to - from) * heightShare(y0, y1, max(height, snowFrom), top);
            stretch += vec4(extinction.x * rain * kept.x, extinction.y * snow * kept.y, rain,
                part == 0 ? extinction.x * rain * kept.x : 0.0);
        } else {
            const float virga = (to - from) * virgaShare(y0, y1, max(evaporated, height + 16.0), top);
            stretch += vec4(extinction.x * virga, 0.0, virga, 0.0);
        }
    }
    return stretch;
}

// Integrates the volumetric rain/snow curtain veil out to `end` (up to 2 km,
// capped by the cloud deck base), filling drop depth and rain length.
void weatherMedium(vec3 origin, vec3 direction, float end, float reach, vec2 resolved, vec3 dome,
        vec3 bodyLight, vec3 toBody, vec3 direct, float cosAntisolar,
        float dropRange, out float dropDepth, out float rainLengthOut, out vec4 veil) {
    const WorldRtWeatherGpuData weather = cameraHistory.visuals.weather;
    const float nearEnd = min(max(end, 0.0), kMediumNear);
    // Scale continuous distant rain-mist veil extinction so heavy rain softens
    // distant ridges into translucent storm curtains without turning the entire
    // brooding storm sky overhead into an opaque milky wall.
    const vec2 extinction = weather.extinction.xy * vec2(0.48, 0.65);
    const float top = weather.layer.x;
    const float evaporated = weather.layer.y;
    const vec3 rainScatter = rainPhase(cosAntisolar);
    const vec3 snowScatter = snowPhase(cosAntisolar);
    // weatherDomeRadiance averages diffuse sunlight over the sphere.
    // Restore its upper hemisphere radiance for this angular integral.
    // Approximate the hemisphere indicator by (1 + cos(theta)) / 2.
    // The Henyey-Greenstein first moment is g, here 0.75.
    const vec3 upper = dome + bodyLight * (max(toBody.y, 0.0) * weather.dome.y * 0.5);
    const vec3 sky = mix(upper, vec3(dot(upper, vec3(0.2126, 0.7152, 0.0722))), 0.30);
    const vec3 neutralDome = sky * (0.5 + 0.375 * direction.y);

    // In rain the visible-drop pass needs the depth to one event. Integrate
    // straight to that event during the column walk. No per-pixel knot array.
    vec4 total = vec4(0.0);
    float throughDrop = 0.0;
    vec2 inverse = 1.0 / max(abs(direction.xz), vec2(1.0e-7));
    const ivec2 signXZ = ivec2(sign(direction.xz));
    const ivec2 positive = max(signXZ, ivec2(0));
    ivec2 col = ivec2(floor(origin.xz));
    float t = 0.0;
    PrecipitationCovers chunks = precipitationCovers(kPrecipitationChunksOffset);
    while (t < nearEnd) {
        const ivec2 chunk = col >> 4;
        vec2 boundary = vec2((chunk + positive) * 16);
        const vec2 next = mix((boundary - origin.xz) * vec2(signXZ) * inverse,
            vec2(1.0e9), equal(signXZ, ivec2(0)));
        const float leave = min(nearEnd, min(next.x, next.y));
        const uvec2 slot = uvec2(chunk & 127);
        const uvec4 cover = chunks.v[slot.y * 128u + slot.x];
        if (precipitationHeld(chunk) && cover.w == precipitationTag(chunk) && (cover.x & 65535u) != 0u) {
            const float low = float(int(cover.z << 16u) >> 16);
            const float high = float(int(cover.z) >> 16);
            const float y0 = origin.y + t * direction.y;
            const float y1 = origin.y + leave * direction.y;
            const float snowMin = float(int(cover.y << 16u) >> 16);
            // 255/255 rain and zero permanent snow guarantee that all 256
            // columns are present. Test the entire height interval.
            if ((cover.x & 0xffffffu) == 255u && min(y0, y1) >= high && max(y0, y1) < min(top, snowMin)) {
                const float before = max(0.0, min(leave, reach) - t);
                const float drawn = extinction.x * (1.0 - resolved.x) * before;
                total += vec4(extinction.x * (leave - t - resolved.x * before), 0.0, leave - t, drawn);
                throughDrop += extinction.x * (1.0 - resolved.x) * max(0.0, min(leave, dropRange) - t);
            } else if (max(y0, y1) >= low && min(y0, y1) < top) {
                // Mixed chunks retain exact one-block roof and snow-line tests.
                ivec2 block = clamp(ivec2(floor(origin.xz + t * direction.xz)), chunk * 16, chunk * 16 + 15);
                vec2 edge = mix((vec2(block + positive) - origin.xz) * vec2(signXZ) * inverse,
                    vec2(1.0e9), equal(signXZ, ivec2(0)));
                float start = t;
                while (start < leave && all(equal(block >> 4, chunk))) {
                    const float stop = min(leave, min(edge.x, edge.y));
                    const uint record = precipitationOwnedColumn(block);
                    const vec4 segment = columnStretch(record, origin, direction, start, stop, reach,
                        resolved, extinction, top, evaporated);
                    total += segment;
                    if (dropRange >= stop) {
                        throughDrop += segment.x + segment.y;
                    } else if (dropRange > start) {
                        const vec4 part = columnStretch(record, origin, direction, start, dropRange, reach,
                            resolved, extinction, top, evaporated);
                        throughDrop += part.x + part.y;
                    }
                    const int axis = edge.x < edge.y ? 0 : 1;
                    edge[axis] += inverse[axis];
                    block[axis] += signXZ[axis];
                    start = stop;
                }
            }
        }
        t = leave;
        if (next.x <= next.y) col.x += 16 * signXZ.x;
        if (next.y <= next.x) col.y += 16 * signXZ.y;
    }
    const vec2 nearDepth = total.xy;
    const float nearDrawn = total.w;
    float rainLength = total.z;
    const float tail = 2.0 * resolved.x;
    const vec3 keptScatter = (0.5 * vec3(weatherHenyeyGreenstein(-cosAntisolar, 0.95))
        + 0.5 * (1.0 - tail) * rainDropSheen(cosAntisolar)) / max(1.0 - 0.5 * tail, 1.0e-6);
    dropDepth = throughDrop + cameraHistory.visuals.clouds.optics2.y * dropRange;
    veil = vec4(0.0);
    float transmittance = 1.0;
    const float nearTotal = nearDepth.x + nearDepth.y;
    if (nearTotal > 0.0) {
        transmittance = exp(-nearTotal);
        const vec3 scattered = neutralDome
            + direct * ((nearDepth.x - nearDrawn) * rainScatter + nearDrawn * keptScatter + nearDepth.y * snowScatter)
                / nearTotal;
        veil.rgb = scattered * (1.0 - transmittance);
    }

    if (end > nearEnd) {
        // Each integration interval ends on an actual world-space cell
        // boundary. A ray that leaves the loaded area takes just the
        // distance it travelled in the last column, never a whole radial
        // sample. Holes may be followed by other owned chunks.
        const vec2 limitXZ = vec2(mix(weather.mapBounds.xy, weather.mapBounds.zw + 1,
            greaterThan(signXZ, ivec2(0))) * 16);
        const vec2 exitXZ = mix((limitXZ - origin.xz) * vec2(signXZ) * inverse,
            vec2(1.0e9), equal(signXZ, ivec2(0)));
        const float farEnd = min(end, min(exitXZ.x, exitXZ.y));
        const vec2 drift = weather.fall.xy;
        PrecipitationCovers cells = precipitationCovers(kPrecipitationCellsOffset);
        float from = nearEnd;
        ivec2 chunk = ivec2(floor((origin.xz + from * direction.xz) / 16.0));
        vec2 next = mix((vec2((chunk + positive) * 16) - origin.xz) * vec2(signXZ) * inverse,
            vec2(1.0e9), equal(signXZ, ivec2(0)));
        // Vertical rays may never encounter a chunk face. Split their
        // lighting on fixed height planes as well, including below sea level.
        const float rise = sign(direction.y);
        const float yStep = 48.0 / max(abs(direction.y), 1.0e-7);
        const float base = floor((origin.y + from * direction.y) / 48.0);
        float nextY = rise == 0.0 ? 1.0e9
            : ((base + max(rise, 0.0)) * 48.0 - origin.y) * rise / max(abs(direction.y), 1.0e-7);
        while (from < farEnd) {
            const float to = min(farEnd, min(nextY, min(next.x, next.y)));
            const uvec2 slot = uvec2(chunk & 127);
            const uint index = slot.y * 128u + slot.x;
            const uvec4 cover = chunks.v[index];
            if (to > from && precipitationHeld(chunk) && cover.w == precipitationTag(chunk)
                    && (cover.x & 65535u) != 0u) {
                const float y0 = origin.y + direction.y * from;
                const float y1 = origin.y + direction.y * to;
                const float bottom = min(y0, y1);
                const float high = max(y0, y1);
                const float roof = float(int(cover.z) >> 16);
                const float snowMin = float(int(cover.y << 16u) >> 16);
                vec2 lengths = vec2(0.0);
                // A full 255 share cannot hide a missing column (255 of
                // 256 rounds to 254). A single phase needs no subcell walk.
                const bool exposed = (cover.x & 255u) == 255u && bottom >= roof && high <= top;
                if (exposed && (cover.x & 0xff0000u) == 0u && high < snowMin) {
                    lengths.x = to - from;
                } else if (exposed && (((cover.x >> 16u) & 255u) == 255u
                        || ((cover.x >> 24u) == 255u && bottom >= float(int(cover.y) >> 16)))) {
                    lengths.y = to - from;
                } else if ((cover.x & 65535u) == 65280u && roof + 16.0 <= evaporated) {
                    lengths.x = (to - from) * virgaShare(y0, y1, evaporated, top);
                } else if (high >= float(int(cover.z << 16u) >> 16) && bottom < top) {
                    // At mixed roofs, snow lines and biome boundaries use
                    // the 4 m covers of this chunk, weighted by path length.
                    ivec2 cell = clamp(ivec2(floor((origin.xz + from * direction.xz) / 4.0)), chunk * 4, chunk * 4 + 3);
                    vec2 edge = mix((vec2((cell + positive) * 4) - origin.xz) * vec2(signXZ) * inverse,
                        vec2(1.0e9), equal(signXZ, ivec2(0)));
                    float a = from;
                    while (a < to && all(equal(cell >> 2, chunk))) {
                        const float b = min(to, min(edge.x, edge.y));
                        const uint offset = index * 16u + uint((cell.y & 3) * 4 + (cell.x & 3));
                        if (b > a) lengths += coveredWeather(cells.v[offset], origin.y + direction.y * a,
                            origin.y + direction.y * b, b - a, top, evaporated);
                        const int axis = edge.x < edge.y ? 0 : 1;
                        edge[axis] += 4.0 * inverse[axis];
                        cell[axis] += signXZ[axis];
                        a = max(a, b);
                    }
                }
                rainLength += lengths.x;
                if (lengths.x + lengths.y > 0.0) {
                    const vec3 middle = origin + direction * (0.5 * (from + to));
                    const vec3 coord = vec3((middle.x - drift.x) / 420.0, middle.y / 900.0, (middle.z - drift.y) / 420.0);
                    const float squall = 0.76 + 0.48 * textureLod(cloudNoise, coord, 0.0).r;
                    const vec2 optical = extinction * lengths * squall;
                    const float depth = optical.x + optical.y;
                    if (depth > 0.0) {
                        const vec3 light = bodyLight * cloudTransmittance(middle, toBody);
                        const vec3 source = neutralDome
                            + light * (optical.x * rainScatter + optical.y * snowScatter) / depth;
                        const float removed = transmittance * (1.0 - exp(-depth));
                        veil.rgb += removed * source;
                        transmittance -= removed;
                    }
                }
            }
            if (next.x <= to) { chunk.x += signXZ.x; next.x += 16.0 * inverse.x; }
            if (next.y <= to) { chunk.y += signXZ.y; next.y += 16.0 * inverse.y; }
            if (nextY <= to) nextY += yStep;
            from = max(from, to);
        }
    }
    veil.a = 1.0 - transmittance;
    rainLengthOut = rainLength;
}

// Physically based rain & snow overlay for OVERLAY:
//   - `veil` (distant rain/snow mist curtains, virga and rainbows) composites
//     into outImage under Ray Reconstruction so silhouettes never outline.
//   - `drops` (crisp near-camera rain streaks and fluttering snowflakes)
//     composites into outTransparency so DLSS-RR never smears fast drops.
// Strictly capped below weather.layer.x (storm cloud deck base) so flying
// above clouds never shows rain or snow.
void weatherOverlay(vec3 origin, vec3 direction, float maxDistance, float pixelAngle,
        out vec4 drops, out vec4 veil, out vec3 previousDrop) {
    previousDrop = vec3(0.0);
    drops = vec4(0.0);
    veil = vec4(0.0);
    const WorldRtWeatherGpuData weather = cameraHistory.visuals.weather;
    const float rain = weather.precipitation.x;
    const float snow = weather.precipitation.y;
    const float bowExtinction = weather.extinction.z;
    const bool falling = rain > 0.0 || snow > 0.0;
    if (!falling && !(bowExtinction > 0.0)) {
        return;
    }
    const float top = weather.layer.x;
    // Completely above the storm cloud deck looking level or up: no rain/snow.
    if (weather.map.z == 0 || origin.y + min(0.0, direction.y * min(maxDistance, 2000.0)) >= top) {
        return;
    }
    float veilDistance = min(maxDistance, 2000.0);
    if (direction.y > 0.0) {
        veilDistance = min(veilDistance, max(top - origin.y, 0.0) / direction.y);
    }
    if (!(veilDistance > 0.0)) {
        return;
    }

    vec3 toBody;
    const vec3 bodyLight = cloudBodyLight(toBody);
    const vec3 direct = bodyLight * cloudTransmittance(origin, toBody);
    const vec3 dome = weatherDomeRadiance(bodyLight, toBody);
    const float cosAntisolar = dot(direction, -toBody);

    const float lambda = 1.4 * 4.1 * pow(max(rain, 0.01), -0.21);
    const float reach = min(min(maxDistance, veilDistance), weather.detail.y);
    const vec2 resolved = 0.5 * vec2(
        (weather.map.y & 1) != 0 ? exp(-lambda) * (0.5 * lambda * lambda + lambda + 1.0) : 0.0,
        (weather.map.y & 2) != 0 ? 1.0 : 0.0);

    uint optical = 0u;
    float range = 0.0;
    bool impact = false;
    if (rain > 0.0 && (weather.map.y & 1) != 0 && origin.y < top + weather.detail.y) {
        const uvec2 size = gl_LaunchSizeEXT.xy;
        const uvec2 tiles = (size + 7u) >> 3u;
        const uint offset = tiles.x * tiles.y + 2u * (gl_LaunchIDEXT.y * size.x + gl_LaunchIDEXT.x);
        optical = rainPixels.values[offset];
        if (optical != 0u) {
            const float signedRange = unpackHalf2x16(rainPixels.values[offset + 1u]).x;
            range = abs(signedRange);
            impact = signedRange < 0.0;
        }
    }
    float dropDepth;
    float rainLength = 0.0;
    weatherMedium(origin, direction, veilDistance, falling ? reach : 0.0, resolved, dome, bodyLight, toBody,
        direct, cosAntisolar, min(reach, range), dropDepth, rainLength, veil);

    // Primary and secondary rainbows on lingering rain as the deck clears.
    if (bowExtinction > 0.0 && rainLength > 0.0) {
        const float bowDepth = bowExtinction * rainLength;
        const vec3 curtainLight = bodyLight * cloudTransmittance(origin + direction * (0.5 * veilDistance), toBody);
        veil.rgb += curtainLight * 0.5 * rainBows(cosAntisolar) * (1.0 - exp(-bowDepth));
    }

    if (!falling || !(reach > 0.35) || origin.y >= top + reach) {
        return;
    }

    // Neutral silvery-water refractive radiance (Garg & Nayar 2004): refracts
    // overhead sky dome + subtle Fresnel solar/lunar sheen + lightning shimmer.
    const vec3 boltFlash = weather.lightning.w > 0.0
        ? weather.lightningIntensity.rgb * weather.lightning.w
            / max(dot(origin.xz - weather.lightning.xz, origin.xz - weather.lightning.xz) + 128.0 * 128.0, 128.0 * 128.0)
            * 4.0
        : vec3(0.0);
    const float domeLuma = dot(dome, vec3(0.2126, 0.7152, 0.0722));
    const vec3 neutralDome = mix(dome, vec3(domeLuma), 0.38);
    const vec3 rainLight = 0.92 * neutralDome + direct * rainDropSheen(cosAntisolar) + boltFlash;
    const vec3 snowLight = 0.95 * (0.76 * neutralDome + direct * snowPhase(cosAntisolar) + 0.5 * boltFlash);

    // ProjectRain writes the optical depth plus a representative range.
    // The 8x8 header is shared with the particle sheets' dirty tiles.
    float strongest = 0.0;
    if (optical != 0u) {
        const float coverage = 1.0 - exp(-float(optical) / 65536.0);
        drops = vec4(rainLight * coverage * exp(-dropDepth), coverage);
        strongest = coverage;
        const vec3 velocity = impact ? vec3(0.0) : 6.4 * vec3(weather.detail.w, -1.0, weather.wind.w);
        previousDrop = (origin - cameraHistory.previousOrigin.xyz) + direction * range - velocity * weather.detail.z;
    }
    if ((weather.map.y & 2) == 0 || snow <= 0.0) return;

    // Snow falls in its own slowly drifting grid. Only snow-bearing
    // neighbourhoods pay for this walk.
    const float cellVolume = kPrecipitationCell * kPrecipitationCell * kPrecipitationCell;
    const float flakes = 100.0 * snow * cellVolume;
    const float presence = min(clamp(snow / 6.0, 0.08, 0.9), flakes);
    const vec3 carried = vec3(weather.fall.z, -weather.layer.w, weather.fall.w);
    const vec3 frameOrigin = origin - carried;
    ivec3 cell = ivec3(floor(frameOrigin / kPrecipitationCell));
    const ivec3 stepDirection = ivec3(sign(direction));
    const vec3 inverse = 1.0 / max(abs(direction), vec3(1.0e-6));
    const vec3 delta = kPrecipitationCell * inverse;
    vec3 next = (vec3(cell) + max(vec3(stepDirection), vec3(0.0))
        - frameOrigin / kPrecipitationCell) * kPrecipitationCell * sign(direction) * inverse;
    next = mix(next, vec3(1.0e9), lessThan(abs(direction), vec3(1.0e-6)));
    const float clock = weather.precipitation.w;
    const vec3 speed = vec3(weather.wind.x * 0.8, -kSnowSpeed, weather.wind.z * 0.8);
    float entered = 0.0;
    while (entered < reach) {
        const ivec3 wrapped = cell & ivec3(1023);
        const uint hash = weatherHash(wrapped);
        if (float(hash & 0xffffu) < 65536.0 * presence) {
            const uint h = weatherHash(wrapped ^ ivec3(73856093, 19349663, 83492791));
            const float phase = float((h >> 12u) & 4095u) * (6.2831853 / 4096.0);
            vec3 now = (vec3(cell) + vec3(float((hash >> 16u) & 255u) / 256.0,
                float((hash * 2654435761u) >> 22u) / 1024.0, float(hash >> 24u) / 256.0)) * kPrecipitationCell - frameOrigin;
            now.xz += vec2(sin(clock * 1.9 + phase), cos(clock * 1.6 + phase * 1.3)) * 0.14;
            const float diameter = mix(0.0036, 0.0076, float(h & 1023u) / 1023.0);
            const vec3 shutter = speed * weather.detail.x;
            float along, segT;
            const float d = raySegmentDistance(vec3(0.0), direction, now - shutter, now, along, segT);
            const float footprint = max(along * pixelAngle, 1.0e-5);
            const float halfSpan = 0.5 * (footprint + diameter);
            if (along > 0.35 && along < reach && d < halfSpan && now.y + origin.y < top
                && precipitationAt(precipitationRecord(origin.xz + now.xz), origin.y + now.y) == kPrecipitationSnow) {
                const float streak = length(cross(shutter, direction)) + diameter;
                const float area = min(1.0, diameter / footprint) * diameter / max(footprint, streak);
                const float coverage = min(1.0, (flakes / presence) * area * (1.0 - smoothstep(0.12 * halfSpan, halfSpan, d))
                    * smoothstep(0.35, 1.35, along) * (1.0 - smoothstep(0.75 * reach, reach, along)));
                const vec4 flake = vec4(snowLight * exp(-along * cameraHistory.visuals.clouds.optics2.y), 1.0) * coverage;
                drops = along < range ? flake + (1.0 - flake.a) * drops : drops + (1.0 - drops.a) * flake;
                if (coverage > strongest) {
                    previousDrop = (origin - cameraHistory.previousOrigin.xyz) + direction * along
                        - vec3(0.8 * weather.displacement.z, -kSnowSpeed * weather.detail.z, 0.8 * weather.displacement.w);
                    strongest = coverage;
                }
            }
        }
        const int axis = next.x < next.y && next.x < next.z ? 0 : next.y < next.z ? 1 : 2;
        entered = next[axis];
        next[axis] += delta[axis];
        cell[axis] += stepDirection[axis];
    }
}

// How much of the sun's and sky's light reaches the air a camera ray crosses
// to the surface it meets `distance` along: caves stay dark while views out of
// shelter keep their haze.
float airLit(vec3 origin, vec3 direction, float distance) {
    const float camera = cameraHistory.visuals.weather.dome.z;
    if (camera >= 1.0) {
        return 1.0;
    }
    return skyOpenAbove(origin + direction * max(distance - 0.05, 0.0)) ? 1.0 : camera;
}

// Whether the sun's or moon's light reaches p without hitting scene geometry.
bool airSeesBody(vec3 p, vec3 toBody) {
    const vec3 bound = mix(pc.minBounds.xyz, pc.maxBounds.xyz, greaterThan(toBody, vec3(0.0)));
    const vec3 exits = mix(vec3(1.0e30), (bound - p) / toBody, notEqual(toBody, vec3(0.0)));
    const float reach = min(exits.x, min(exits.y, exits.z));
    if (!(reach > 0.0)) {
        return true;
    }
    rayQueryEXT query;
    rayQueryInitializeEXT(query, topLevelAS, gl_RayFlagsOpaqueEXT | gl_RayFlagsTerminateOnFirstHitEXT,
        kRayMaskScene, p, 0.0, toBody, reach);
    while (rayQueryProceedEXT(query)) {
        const float t = carvedBlockEntry(rayQueryGetIntersectionInstanceCustomIndexEXT(query, false),
            rayQueryGetIntersectionPrimitiveIndexEXT(query, false), p, toBody, 0.0, reach);
        if (t >= 0.0) {
            rayQueryGenerateIntersectionEXT(query, t);
        }
    }
    return rayQueryGetIntersectionTypeEXT(query, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

const float kHazeBodyShare = 0.05;

// Visibility haze and morning valley radiation fog before the first surface
// (or into low sky when morning valley fog is active), premultiplied.
vec4 hazeOverlay(vec3 origin, vec3 direction, float maxDistance, bool reached, float u, float behind, float roulette) {
    const vec4 air = cameraHistory.visuals.weather.air;
    const float fog = air.y;
    if (fog <= 0.0) {
        if (!reached) {
            return vec4(0.0);
        }
        const float extent = min(maxDistance, 20000.0);
        const float haze = air.x * airLit(origin, direction, extent);
        if (haze <= 0.0 || !(extent > 0.0)) {
            return vec4(0.0);
        }
        const float depth = hazeDepth(haze, origin.y, direction.y, 0.0, extent);
        const float veil = 1.0 - exp(-depth);
        const float t = depth > 1.0e-4 ? -log(1.0 - u * veil) * extent / depth : u * extent;
        const vec3 p = origin + direction * t;
        vec3 toBody;
        const vec3 bodyLight = cloudBodyLight(toBody);
        vec3 source = skyOpenAbove(p) ? weatherDomeRadiance(bodyLight, toBody) : vec3(0.0);
        if (max(bodyLight.r, max(bodyLight.g, bodyLight.b)) > 0.0) {
            const vec3 body = bodyLight * cloudTransmittance(p, toBody)
                * weatherHenyeyGreenstein(dot(direction, toBody), 0.7);
            const float share = dot(veil * 0.9 * body, vec3(0.2126, 0.7152, 0.0722));
            const float rest = (1.0 - veil) * behind + dot(veil * 0.9 * source, vec3(0.2126, 0.7152, 0.0722));
            const float chance = share > 0.0 ? min(share / max(kHazeBodyShare * rest, 1.0e-30), 1.0) : 0.0;
            if (roulette < chance && airSeesBody(p, toBody)) {
                source += body / chance;
            }
        }
        return vec4(veil * 0.9 * source, veil);
    }

    // Morning valley radiation fog (Sky type: Morning fog) plus visibility haze.
    const float camera = cameraHistory.visuals.weather.dome.z;
    const float lit = reached ? airLit(origin, direction, maxDistance) : 1.0;
    const float haze = reached ? air.x : 0.0;
    float extent = maxDistance;
    if (!reached) {
        const float top = air.z + 6.0 * air.w;
        extent = direction.y > 0.01 ? max(top - origin.y, 0.0) / direction.y : 2000.0;
    }
    extent = min(extent, 2000.0);
    if (!(extent > 0.0)) {
        return vec4(0.0);
    }
    vec3 toBody;
    const vec3 bodyLight = cloudBodyLight(toBody);
    const vec3 dome = weatherDomeRadiance(bodyLight, toBody);
    const float cosTheta = dot(direction, toBody);
    const float hazePhase = weatherHenyeyGreenstein(cosTheta, 0.7);
    const float fogPhase = weatherHenyeyGreenstein(cosTheta, 0.85);
    const int kFogSteps = 12;
    const float stepLength = extent / float(kFogSteps);
    vec4 acc = vec4(0.0);
    for (int step_ = 0; step_ < kFogSteps && acc.a < 0.996; ++step_) {
        const float t = stepLength * (float(step_) + u);
        const vec3 p = origin + direction * t;
        float stepLit = 1.0;
        if (camera < 1.0) {
            const uint record = precipitationRecord(p.xz);
            stepLit = precipitationKnown(record) ? (p.y >= precipitationHeight(record) - 0.5 ? 1.0 : camera) : lit;
        }
        const float hazeHere = haze * stepLit * exp(-max(p.y - kSeaLevel, 0.0) / 1200.0);
        const float fogHere = fog * stepLit * exp(-max(p.y - air.z, 0.0) / max(air.w, 1.0));
        const float extinction = hazeHere + fogHere;
        if (extinction <= 0.0) {
            continue;
        }
        const vec3 sun = bodyLight * cloudTransmittance(p, toBody);
        const vec3 source = (hazeHere * 0.9 * (sun * hazePhase + dome) + fogHere * (sun * fogPhase + dome))
            / extinction;
        const float opacity = 1.0 - exp(-extinction * stepLength);
        acc.rgb += (1.0 - acc.a) * opacity * source;
        acc.a += (1.0 - acc.a) * opacity;
    }
    return acc;
}
