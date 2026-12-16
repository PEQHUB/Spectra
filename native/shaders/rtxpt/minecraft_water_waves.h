// The water's wave field (minecraft_water_waves.hlsl, rtxpt/water_wave_field.h):
// what its passes share with the host, which includes RTXPT's
// SampleConstantBuffer.h before it for donut::math's types.

#ifndef MINECRAFT_WATER_WAVES_H
#define MINECRAFT_WATER_WAVES_H

// The cascades (frame/water_waves.h, kWaterWaveShapes), each a periodic tile
// of WATER_WAVE_SIZE^2 frequencies, made in groups of WATER_WAVE_GROUP
// threads; the levels of each tile's mip chain, its side to 1.
#define WATER_WAVE_CASCADES 4u
#define WATER_WAVE_SIZE     512u
#define WATER_WAVE_LOG_SIZE 9u
#define WATER_WAVE_LEVELS   10u
#define WATER_WAVE_GROUP    256u

// A frame's layers of the field's image: its cascades' (the mean slopes along
// east and south, and the mean squares of the slopes along the wind and
// across it), then the gusts' (each channel's share of its bands' waves).
// The image holds two frames' sets, this frame's and the one before's.
#define WATER_WAVE_LAYERS     5u
#define WATER_WAVE_GUST_LAYER 4u

// A cascade as the frame makes it, in the parameters' buffer: its tile (m),
// the shortest and longest wavelengths of its band (m; 0 for no longest),
// and the gain on its amplitudes; how much faster than the deep-water
// relation it turns, and the wind's heading in its tile (cos, sin).
struct WaterWaveCascade
{
    float4 shape;
    float4 motion;
};

struct WaterWavesPush
{
    // xy: the field's complex values, a device address as low and high
    // words; zw 0.
    uint4 buffers;
    // The longest cascade's heights this frame (xy), and the cascades'
    // parameters (zw).
    uint4 heights;
    // x: the weather's clock within its hour, whole seconds; yzw 0.
    uint4 clock;
    // x: the wind at 10 m (m/s, at least 1); y: the clock's fraction of its
    // second; z: the gusts' tile (m); w 0.
    float4 wind;
};

#endif // MINECRAFT_WATER_WAVES_H
