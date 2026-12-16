// What a shadow ray's query has met (world_rt_common.glsl): its
// transmittance, multiplied by each surface it can see through
// (world_rt_shadow_hits.glsl), and the water it crosses.
struct WorldRtShadowPayload {
    vec3 transmittance;
    // The water the ray travels through (GOAL.md G6), whatever order the
    // query meets its faces in: each water face adds its distance t where
    // the ray leaves water through it and takes it away where the ray
    // enters, so that a stretch [t_in, t_out] in water sums to
    // t_out - t_in.
    float waterDistance;
    // The farthest water face the ray crosses (-1 for none): a ray that ends
    // in water travels in it from there.
    float farthestWater;
    // The water faces the ray enters through less those it leaves through.
    int waterCrossings;
    // The raygen's query met glass, which the glass callable measures
    // (world_rt_common.glsl).
    bool glass;
};
