#pragma once

#include <array>
#include <cstdint>

namespace renderer::sky {

// Where on the earth the overworld lies and which day of the year its sky
// shows: the renderer settings (contracts/include/r2/r2_settings.h).
struct CelestialSettings {
    // Degrees north, -90 to 90: it sets the sun's and the moon's paths and
    // the length of the day through the year.
    double latitude = 45.0;
    // False: the year turns with Minecraft's days, day 0 starting at the
    // March equinox. True: every day is day_of_year's.
    bool fixed_date = false;
    // The day of the year 2000 (1 is 1 January, 80 the March equinox), 1 to
    // 366; the sun's place is taken at its noon.
    double day_of_year = 80.0;
    // False: the moon stands opposite the sun, as Minecraft draws it. True:
    // at its phase's real elongation from the sun.
    bool real_moon_path = false;
};

// IAU 2015 Resolution B3: the nominal solar radius (m). IAU 2012 Resolution
// B2: the astronomical unit (m). The sun's disc is drawn at its mean
// distance: an angular radius of asin(kSunRadius / kAstronomicalUnit),
// 15.99'.
constexpr double kSunRadius = 6.957e8;
constexpr double kAstronomicalUnit = 1.495978707e11;

// The sun's apparent geocentric place at a Julian Ephemeris Day (degrees):
// its ecliptic longitude, the obliquity of the ecliptic, its right ascension
// and its declination.
struct SolarCoordinates {
    double longitude = 0.0;
    double obliquity = 0.0;
    double right_ascension = 0.0;
    double declination = 0.0;
};

SolarCoordinates solar_coordinates(double julian_ephemeris_day);

// Unit directions to the sun and the moon over the overworld (+x east, +y up,
// +z south), geometric, without refraction; the direction a sun would stand
// in to light the moon in its phase; and the equatorial frame's axes there,
// the stars' (J2000 taken as of the date): toward right ascension 0 and 90
// degrees on the celestial equator, and the north celestial pole.
struct CelestialDirections {
    std::array<double, 3> sun{};
    std::array<double, 3> moon{};
    std::array<double, 3> moon_lit_by{};
    std::array<std::array<double, 3>, 3> equatorial{};
};

// Where the sun and the moon stand at a time of the overworld's clock (ticks,
// with the frame's partial tick) and in one of Minecraft's eight moon phases
// (0 full moon, 4 new moon), from the settings' latitude: the moon opposite
// the sun, as Minecraft draws it, lit as its phase is. One Minecraft day
// is one day of the calendar, and day 0 starts at the March equinox, unless
// the settings fix the date. Minecraft's own sunrise, noon and
// sunset keep their ticks: its day spans the physical day at an even rate,
// and its night the physical night. At its sunrise and sunset ticks the
// sun's upper limb, refracted (apparent_direction), touches the horizon.
CelestialDirections celestial_directions(
    double day_time,
    std::uint32_t moon_phase,
    const CelestialSettings& settings = CelestialSettings{});

// Where a body at a geometric direction appears, lifted by the atmosphere's
// refraction (+x east, +y up, +z south).
std::array<double, 3> apparent_direction(const std::array<double, 3>& geometric);

}  // namespace renderer::sky
