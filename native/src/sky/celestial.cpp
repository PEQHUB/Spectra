#include "celestial.h"

#include <algorithm>
#include <cmath>

namespace renderer::sky {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadiansPerDegree = kPi / 180.0;

constexpr double kTicksPerDay = 24000.0;

// Meeus 1998, "Astronomical Algorithms", 2nd ed., table 27.B: the March
// equinox of 2000 (the mean equinox's JDE at Y = 0), where the overworld's
// day 0 starts; and J2000.0, the epoch of eq. 25.1.
constexpr double kMarchEquinox2000 = 2451623.80984;
constexpr double kJ2000 = 2451545.0;
// Meeus 1998, ch. 7: 2000 January 1.0, where the year's day 1 starts.
constexpr double kJanuary2000 = 2451544.5;

// Minecraft 26.4-snapshot-2, data/minecraft/timeline/day.json, track
// minecraft:visual/sun_angle: Minecraft turns its sun by 360 degrees times a
// cubic Bezier ease (net.minecraft.util.EasingType.CubicBezier, control
// points (0.362, 0.241) and (0.638, 0.759)) of the time since noon, tick
// 6000, over the day. Its sun's centre stands on the horizon at 90 degrees
// (sunset) and 270 degrees (sunrise).
constexpr double kNoonTick = 6000.0;
constexpr double kEaseX1 = 0.362;
constexpr double kEaseY1 = 0.241;
constexpr double kEaseX2 = 0.638;
constexpr double kEaseY2 = 0.759;

// One coordinate of EasingType.CubicBezier's curve at its parameter s:
// a s^3 + b s^2 + c s with a = 3 p1 - 3 p2 + 1, b = 3 p2 - 6 p1 and c = 3 p1.
double bezier(const double p1, const double p2, const double s) {
    const double a = 3.0 * p1 - 3.0 * p2 + 1.0;
    const double b = 3.0 * p2 - 6.0 * p1;
    const double c = 3.0 * p1;
    return ((a * s + b) * s + c) * s;
}

// The share of the day after noon at which Minecraft's sun has turned a
// share of the full circle: the ease's x where its y is that share. The y
// coordinate rises from 0 to 1 with s, so bisection finds s.
double ease_inverse(const double share) {
    double low = 0.0;
    double high = 1.0;
    for (int step = 0; step < 60; ++step) {
        const double middle = 0.5 * (low + high);
        if (bezier(kEaseY1, kEaseY2, middle) < share) {
            low = middle;
        } else {
            high = middle;
        }
    }
    return bezier(kEaseX1, kEaseX2, 0.5 * (low + high));
}

// Minecraft's afternoon, from noon to its sunset, and its morning, from its
// sunrise to noon (ticks).
struct MinecraftDay {
    double afternoon = 0.0;
    double morning = 0.0;
};

const MinecraftDay& minecraft_day() {
    static const MinecraftDay day{
        kTicksPerDay * ease_inverse(0.25),
        kTicksPerDay * (1.0 - ease_inverse(0.75))};
    return day;
}

// The sun's hour angle (degrees) at a time since noon (ticks): Minecraft's
// day, from its sunrise to its sunset, spans -h0 to h0 at an even rate, and
// its night h0 to 360 - h0.
double hour_angle(const double since_noon, const double h0) {
    const MinecraftDay& day = minecraft_day();
    if (since_noon <= day.afternoon) {
        return h0 * since_noon / day.afternoon;
    }
    if (since_noon >= kTicksPerDay - day.morning) {
        return -h0 * (kTicksPerDay - since_noon) / day.morning;
    }
    return h0
        + (360.0 - 2.0 * h0) * (since_noon - day.afternoon) / (kTicksPerDay - day.afternoon - day.morning);
}

// A body at a declination and an hour angle (degrees) seen from the
// latitude p (degrees): Meeus 1998, eq. 13.5 and 13.6 (azimuth and
// altitude) as the unit vector's components, east -cos d sin H, north
// cos p sin d - sin p cos d cos H and up sin p sin d + cos p cos d cos H;
// returned as (east, up, south).
std::array<double, 3> local_direction(const double declination, const double hour, const double latitude_degrees) {
    const double latitude = latitude_degrees * kRadiansPerDegree;
    const double d = declination * kRadiansPerDegree;
    const double h = hour * kRadiansPerDegree;
    const double east = -std::cos(d) * std::sin(h);
    const double north = std::cos(latitude) * std::sin(d) - std::sin(latitude) * std::cos(d) * std::cos(h);
    const double up = std::sin(latitude) * std::sin(d) + std::cos(latitude) * std::cos(d) * std::cos(h);
    return {east, up, -north};
}

double whole_turn(const double degrees) {
    const double angle = std::fmod(degrees, 360.0);
    return angle < 0.0 ? angle + 360.0 : angle;
}

// Saemundsson's formula (Meeus 1998, eq. 16.4): a body at the true altitude h
// (degrees) shows R = 1.02 / tan(h + 10.3 / (h + 5.11)) minutes of arc
// higher, at 1010 hPa and 10 C; Bennett's (eq. 16.3) is the same refraction
// from the apparent altitude. Returned in degrees. Below the horizon no ray
// from the body reaches the ground, and the formula only carries the
// direction on without a jump: its tangent's angle reaches 90 degrees, and R
// 0, at h = -5.0 degrees; lower, R stays 0. Near the zenith the angle passes
// 90 degrees as well, where R is under 0.01'.
double refraction(const double altitude) {
    if (!(altitude + 5.11 > 0.0)) {
        return 0.0;
    }
    const double angle = altitude + 10.3 / (altitude + 5.11);
    return angle < 90.0 ? 1.02 / std::tan(angle * kRadiansPerDegree) / 60.0 : 0.0;
}

// The sun's standard altitude at rising and setting (degrees): the true
// altitude of its centre when its upper limb shows on the horizon, Meeus's
// -0 degrees 50' (1998, ch. 15) for this refraction and radius. The shaders
// draw the disc as a circle of radius r around its refracted centre, so its
// upper limb shows on the horizon when h + R(h) + r = 0: -53.7' with
// Saemundsson's 37.7' there and r = 16.0'. h + R(h) rises with h, so
// bisection finds h.
double sunrise_altitude() {
    static const double altitude = [] {
        const double radius = std::asin(kSunRadius / kAstronomicalUnit) / kRadiansPerDegree;
        double low = -5.0;
        double high = 0.0;
        for (int step = 0; step < 60; ++step) {
            const double middle = 0.5 * (low + high);
            if (middle + refraction(middle) + radius < 0.0) {
                low = middle;
            } else {
                high = middle;
            }
        }
        return 0.5 * (low + high);
    }();
    return altitude;
}

}  // namespace

SolarCoordinates solar_coordinates(const double julian_ephemeris_day) {
    // Meeus 1998, ch. 25, the method of low accuracy, which NOAA's Solar
    // Calculator follows; degrees. T in Julian centuries (eq. 25.1), the
    // mean longitude (25.2), the mean anomaly (25.3), the equation of the
    // centre, and the longitude of the moon's ascending node.
    const double t = (julian_ephemeris_day - kJ2000) / 36525.0;
    const double mean_longitude = 280.46646 + t * (36000.76983 + t * 0.0003032);
    const double anomaly = (357.52911 + t * (35999.05029 - t * 0.0001537)) * kRadiansPerDegree;
    const double centre = (1.914602 - t * (0.004817 + t * 0.000014)) * std::sin(anomaly)
        + (0.019993 - t * 0.000101) * std::sin(2.0 * anomaly)
        + 0.000289 * std::sin(3.0 * anomaly);
    const double node = (125.04 - 1934.136 * t) * kRadiansPerDegree;
    // The apparent longitude: the true one corrected for nutation and
    // aberration; the mean obliquity (eq. 22.2) corrected for the apparent
    // place (eq. 25.8).
    const double longitude = mean_longitude + centre - 0.00569 - 0.00478 * std::sin(node);
    const double obliquity =
        23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
        + 0.00256 * std::cos(node);
    const double l = longitude * kRadiansPerDegree;
    const double e = obliquity * kRadiansPerDegree;
    SolarCoordinates sun{};
    sun.longitude = whole_turn(longitude);
    sun.obliquity = obliquity;
    // eq. 25.6 and 25.7.
    sun.right_ascension = whole_turn(std::atan2(std::cos(e) * std::sin(l), std::cos(l)) / kRadiansPerDegree);
    sun.declination = std::asin(std::sin(e) * std::sin(l)) / kRadiansPerDegree;
    return sun;
}

CelestialDirections celestial_directions(
    const double day_time,
    const std::uint32_t moon_phase,
    const CelestialSettings& settings) {
    CelestialDirections directions{};
    if (!std::isfinite(day_time)) {
        return directions;
    }
    const SolarCoordinates sun = solar_coordinates(
        settings.fixed_date
            ? kJanuary2000 + (settings.day_of_year - 1.0) + 0.5
            : kMarchEquinox2000 + day_time / kTicksPerDay);
    // Meeus 1998, eq. 15.1: the hour angle h0 at which the sun rises and sets,
    // cos h0 = (sin h - sin p sin d) / (cos p cos d) for the standard
    // altitude h. Past the polar circles the sun stays down (h0 = 0) or up
    // (180 degrees) all day.
    const double latitude = settings.latitude * kRadiansPerDegree;
    const double declination = sun.declination * kRadiansPerDegree;
    const double standard_altitude = sunrise_altitude() * kRadiansPerDegree;
    const double cos_h0 = (std::sin(standard_altitude) - std::sin(latitude) * std::sin(declination))
        / (std::cos(latitude) * std::cos(declination));
    const double h0 = std::acos(std::clamp(cos_h0, -1.0, 1.0)) / kRadiansPerDegree;
    double since_noon = std::fmod(day_time - kNoonTick, kTicksPerDay);
    if (since_noon < 0.0) {
        since_noon += kTicksPerDay;
    }
    const double sun_hour = hour_angle(since_noon, h0);
    directions.sun = local_direction(sun.declination, sun_hour, settings.latitude);

    // Minecraft 26.4-snapshot-2, data/minecraft/timeline/day.json, track
    // minecraft:visual/moon_angle: the sun's angle and ease, 180 degrees on.
    // Minecraft's moon stands opposite its sun every night, whatever its
    // phase; here, opposite the sun's place.
    directions.moon = {-directions.sun[0], -directions.sun[1], -directions.sun[2]};
    const double e = sun.obliquity * kRadiansPerDegree;
    // On the real path the moon stands 180 + 45 p degrees east of the sun
    // along the ecliptic and the sun lights it; its orbit's 5.1 degree
    // inclination and its parallax are left out.
    if (settings.real_moon_path) {
        const double l = (sun.longitude + 180.0 + 45.0 * static_cast<double>(moon_phase % 8u)) * kRadiansPerDegree;
        const double right_ascension = std::atan2(std::cos(e) * std::sin(l), std::cos(l)) / kRadiansPerDegree;
        const double declination = std::asin(std::sin(e) * std::sin(l)) / kRadiansPerDegree;
        directions.moon = local_direction(
            declination, sun_hour + sun.right_ascension - right_ascension, settings.latitude);
        directions.moon_lit_by = directions.sun;
    }
    // Its phase (net.minecraft.world.level.MoonPhase: full, waning gibbous,
    // third quarter, waning crescent, new, waxing crescent, first quarter,
    // waxing gibbous) lights it as a sun 180 + 45 p degrees west of it along
    // the ecliptic would, p the phase: the real sun at full moon, then
    // waning phases lit from the east and waxing ones from the west. That
    // sun's right ascension and declination follow from its longitude by
    // Meeus 1998, eq. 13.3 and 13.4 at zero latitude; its hour angle is the
    // sun's plus the sun's right ascension less its own.
    if (!settings.real_moon_path) {
        const double lit_by = (sun.longitude - 45.0 * static_cast<double>(moon_phase % 8u)) * kRadiansPerDegree;
        const double lit_by_right_ascension =
            std::atan2(std::cos(e) * std::sin(lit_by), std::cos(lit_by)) / kRadiansPerDegree;
        const double lit_by_declination = std::asin(std::sin(e) * std::sin(lit_by)) / kRadiansPerDegree;
        directions.moon_lit_by = local_direction(
            lit_by_declination, sun_hour + sun.right_ascension - lit_by_right_ascension, settings.latitude);
    }
    // The local sidereal time is the sun's hour angle plus its right
    // ascension (Meeus 1998, ch. 13): a body at right ascension a stands at
    // the hour angle the sidereal time less a.
    const double sidereal = sun_hour + sun.right_ascension;
    directions.equatorial[0] = local_direction(0.0, sidereal, settings.latitude);
    directions.equatorial[1] = local_direction(0.0, sidereal - 90.0, settings.latitude);
    directions.equatorial[2] = local_direction(90.0, 0.0, settings.latitude);
    return directions;
}

std::array<double, 3> apparent_direction(const std::array<double, 3>& geometric) {
    const double horizontal = std::hypot(geometric[0], geometric[2]);
    if (!(horizontal > 0.0)) {
        return geometric;
    }
    const double altitude = std::atan2(geometric[1], horizontal) / kRadiansPerDegree;
    const double apparent = (altitude + refraction(altitude)) * kRadiansPerDegree;
    return {
        std::cos(apparent) * geometric[0] / horizontal,
        std::sin(apparent),
        std::cos(apparent) * geometric[2] / horizontal};
}

}  // namespace renderer::sky
