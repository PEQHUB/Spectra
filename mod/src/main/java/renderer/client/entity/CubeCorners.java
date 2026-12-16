package renderer.client.entity;

import java.util.Arrays;
import net.minecraft.client.model.geom.ModelPart;

/**
 * A model cube as the entity export traces it (ModelPartCubeEntityFrameMixin):
 * its distinct corners in model space, as ModelPart.Vertex.worldX/Y/Z give
 * them, and for each of its quads the corner each vertex is and its packed
 * UV. Vanilla's compile poses each quad's four vertices, 24 a cube; each
 * corner is posed once instead, and its quads share it. Made once a cube.
 */
public final class CubeCorners {
    // A box's six faces have 24 vertices; a cube with more corners than that
    // (a mod's geometry) is compiled as vanilla does.
    static final int MAX_CORNERS = 24;
    // A cube with a face of other than four vertices, compiled as vanilla does.
    public static final CubeCorners NONE = new CubeCorners(new float[0], 0, new byte[0], new int[0], 0);

    final float[] positions;  // x, y, z of each distinct corner
    final int count;
    final byte[] corner;      // four a quad: the corner each vertex is
    final int[] uv;           // four a quad: the vertex's packed UV (EntityFrameCollector.packUv)
    final int quads;

    private CubeCorners(float[] positions, int count, byte[] corner, int[] uv, int quads) {
        this.positions = positions;
        this.count = count;
        this.corner = corner;
        this.uv = uv;
        this.quads = quads;
    }

    public static CubeCorners of(ModelPart.Polygon[] polygons) {
        float[] positions = new float[3 * 4 * polygons.length];
        byte[] corner = new byte[4 * polygons.length];
        int[] uv = new int[4 * polygons.length];
        int count = 0;
        for (int quad = 0; quad < polygons.length; quad++) {
            ModelPart.Vertex[] vertices = polygons[quad].vertices();
            if (vertices.length != 4) {
                return NONE;
            }
            for (int k = 0; k < 4; k++) {
                ModelPart.Vertex vertex = vertices[k];
                float x = vertex.worldX();
                float y = vertex.worldY();
                float z = vertex.worldZ();
                int found = 0;
                while (found < count && !(same(positions[3 * found], x) && same(positions[3 * found + 1], y)
                    && same(positions[3 * found + 2], z))) {
                    found++;
                }
                if (found == count) {
                    if (count == MAX_CORNERS) {
                        return NONE;
                    }
                    positions[3 * count] = x;
                    positions[3 * count + 1] = y;
                    positions[3 * count + 2] = z;
                    count++;
                }
                corner[4 * quad + k] = (byte) found;
                uv[4 * quad + k] = EntityFrameCollector.packUv(vertex.u(), vertex.v());
            }
        }
        return new CubeCorners(Arrays.copyOf(positions, 3 * count), count, corner, uv, polygons.length);
    }

    private static boolean same(float a, float b) {
        return Float.floatToRawIntBits(a) == Float.floatToRawIntBits(b);
    }
}
