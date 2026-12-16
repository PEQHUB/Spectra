package renderer.host;

import com.mojang.math.Quadrant;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import net.minecraft.client.renderer.FaceInfo;
import net.minecraft.client.resources.model.cuboid.CuboidFace;
import net.minecraft.client.resources.model.cuboid.FaceBakery;
import net.minecraft.core.Direction;
import org.joml.Vector3f;
import org.joml.Vector3fc;

/** Offline pre-transform FaceBakery oracle. Never loaded by product code. */
public final class FaceUvReferenceTestMain {
    public static void main(String[] args) throws Exception {
        var defaults = FaceBakery.class.getDeclaredMethod("defaultFaceUV",Vector3fc.class,Vector3fc.class,Direction.class);
        defaults.setAccessible(true);
        float[][] shapes = {{0,0,0,16,16,16},{0,0,0,16,8,16},{2,3,4,12,13,15},
            {-2,1.25f,3,17.5f,11.75f,19},{0,0,8,16,16,8},{0,4,0,16,4,16}};
        Direction[] faces = {Direction.DOWN,Direction.UP,Direction.NORTH,Direction.SOUTH,Direction.WEST,Direction.EAST};
        var body = new ByteArrayOutputStream(); var out = new DataOutputStream(body); int count = 0;
        for (var shape : shapes) {
            var from = new Vector3f(shape[0],shape[1],shape[2]);
            var to = new Vector3f(shape[3],shape[4],shape[5]);
            for (int face = 0; face < faces.length; face++) {
                int axis = face < 2 ? 1 : face < 4 ? 2 : 0;
                if (shape[(axis+1)%3] == shape[(axis+1)%3+3]
                    || shape[(axis+2)%3] == shape[(axis+2)%3+3]) continue;
                for (int mode = 0; mode < 3; mode++) for (var rotation : Quadrant.values()) {
                    var uv = mode == 0 ? (CuboidFace.UVs)defaults.invoke(null,from,to,faces[face])
                        : mode == 1 ? new CuboidFace.UVs(2,3,13,15) : new CuboidFace.UVs(13,15,2,3);
                    for (float value : shape) floating(out,value);
                    integer(out,face); integer(out,mode);
                    for (float value : new float[]{uv.minU(),uv.minV(),uv.maxU(),uv.maxV()}) floating(out,value);
                    integer(out,rotation.shift*90);
                    for (int vertex = 0; vertex < 4; vertex++) {
                        var p = FaceInfo.fromFacing(faces[face]).getVertexInfo(vertex).select(from,to);
                        floating(out,p.x); floating(out,p.y); floating(out,p.z);
                        floating(out,CuboidFace.getU(uv,rotation,vertex));
                        floating(out,CuboidFace.getV(uv,rotation,vertex));
                    }
                    count++;
                }
            }
        }
        var bytes = new ByteArrayOutputStream(); var header = new DataOutputStream(bytes);
        integer(header,0x52325556); integer(header,1); integer(header,count); bytes.write(body.toByteArray());
        var fixture = Path.of(System.getProperty("radser2.faceUvReference")); var actual = bytes.toByteArray();
        if (args.length == 1 && args[0].equals("--write")) {
            Files.createDirectories(fixture.getParent()); Files.write(fixture,actual);
        } else if (!Arrays.equals(Files.readAllBytes(fixture),actual)) {
            throw new AssertionError("native face UV reference differs from pinned Minecraft 26.2");
        }
        System.out.println("Minecraft pre-transform face reference verified: "+count+" quads, "+actual.length+" bytes");
    }
    private static void integer(DataOutputStream out,int value) throws java.io.IOException {
        out.writeInt(Integer.reverseBytes(value));
    }
    private static void floating(DataOutputStream out,float value) throws java.io.IOException {
        integer(out,Float.floatToRawIntBits(value));
    }
}
