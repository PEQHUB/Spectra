package renderer.host;

import com.mojang.math.Quadrant;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import net.minecraft.client.renderer.FaceInfo;
import net.minecraft.client.renderer.block.dispatch.Variant;
import net.minecraft.client.resources.model.cuboid.CuboidFace;
import net.minecraft.client.resources.model.cuboid.FaceBakery;
import net.minecraft.core.Direction;
import org.joml.Vector3f;
import org.joml.Vector3fc;

/** Actual engine model-state matrices/UV-lock oracle; test-only, no game launch. */
public final class ModelApplicationReferenceTestMain {
    public static void main(String[] args) throws Exception {
        var defaults = FaceBakery.class.getDeclaredMethod(
            "defaultFaceUV", Vector3fc.class, Vector3fc.class, Direction.class);
        defaults.setAccessible(true);
        float[][] shapes = {{0,0,0,16,16,16}, {0,0,0,16,8,16}, {2,3,4,12,13,15}};
        Direction[] faces = {Direction.DOWN, Direction.UP, Direction.NORTH,
            Direction.SOUTH, Direction.WEST, Direction.EAST};
        var body = new ByteArrayOutputStream();
        var out = new DataOutputStream(body);
        int count = 0;
        for (var shape : shapes) for (int face = 0; face < faces.length; face++) {
            var from = new Vector3f(shape[0], shape[1], shape[2]);
            var to = new Vector3f(shape[3], shape[4], shape[5]);
            for (int mode = 0; mode < 3; mode++) for (var uvRotation : Quadrant.values())
                for (var x : Quadrant.values()) for (var y : Quadrant.values())
                    for (var z : Quadrant.values()) for (int locked = 0; locked < 2; locked++) {
                        var state = new Variant.SimpleModelState(x, y, z, locked != 0).asModelState();
                        var transform = state.transformation().getMatrix();
                        var uvTransform = state.inverseFaceTransformation(faces[face]);
                        var uv = mode == 0
                            ? (CuboidFace.UVs) defaults.invoke(null, from, to, faces[face])
                            : mode == 1 ? new CuboidFace.UVs(2,3,13,15)
                                        : new CuboidFace.UVs(13,15,2,3);
                        for (float value : shape) floating(out, value);
                        integer(out, face); integer(out, mode);
                        for (float value : new float[]{uv.minU(), uv.minV(), uv.maxU(), uv.maxV()}) {
                            floating(out, value);
                        }
                        integer(out, uvRotation.shift * 90);
                        integer(out, x.shift * 90); integer(out, y.shift * 90);
                        integer(out, z.shift * 90); integer(out, locked);
                        var normal = transform.transformDirection(new Vector3f(faces[face].getUnitVec3f()));
                        floating(out, normal.x); floating(out, normal.y); floating(out, normal.z);
                        integer(out, Direction.getApproximateNearest(normal.x, normal.y, normal.z).ordinal());
                        for (int vertex = 0; vertex < 4; vertex++) {
                            var position = FaceInfo.fromFacing(faces[face]).getVertexInfo(vertex).select(from, to);
                            position.div(16.0f).sub(0.5f, 0.5f, 0.5f);
                            transform.transformPosition(position);
                            position.add(0.5f, 0.5f, 0.5f).mul(16.0f);
                            floating(out, position.x); floating(out, position.y); floating(out, position.z);
                            var texcoord = new Vector3f(CuboidFace.getU(uv, uvRotation, vertex) - 0.5f,
                                CuboidFace.getV(uv, uvRotation, vertex) - 0.5f, 0.0f);
                            uvTransform.transformPosition(texcoord);
                            floating(out, texcoord.x + 0.5f); floating(out, texcoord.y + 0.5f);
                        }
                        count++;
                    }
        }
        if (count != 27648) throw new AssertionError("incomplete model-state coverage");
        var bytes = new ByteArrayOutputStream(); var header = new DataOutputStream(bytes);
        integer(header, 0x52325446); integer(header, 1); integer(header, count);
        bytes.write(body.toByteArray());
        var actual = bytes.toByteArray();
        var fixture = Path.of(System.getProperty("radser2.modelApplicationReference"));
        if (args.length == 1 && args[0].equals("--write")) {
            Files.createDirectories(fixture.getParent()); Files.write(fixture, actual);
        } else if (!Arrays.equals(Files.readAllBytes(fixture), actual)) {
            throw new AssertionError("model-state reference differs from the pinned Minecraft");
        }
        System.out.println("Minecraft model-state reference: " + count + " quads, " + actual.length + " bytes");
    }

    private static void integer(DataOutputStream out, int value) throws IOException {
        out.writeInt(Integer.reverseBytes(value));
    }
    private static void floating(DataOutputStream out, float value) throws IOException {
        integer(out, Float.floatToRawIntBits(value));
    }
}
