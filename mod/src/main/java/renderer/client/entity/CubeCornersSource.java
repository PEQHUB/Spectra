package renderer.client.entity;

/**
 * A model cube's corners as the entity export poses them (CubeCorners), made
 * once a cube (ModelPartCubeEntityFrameMixin).
 */
public interface CubeCornersSource {
    CubeCorners renderer$corners();
}
