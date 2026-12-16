package renderer.client.cem;

import java.util.ArrayList;
import java.util.List;
import net.minecraft.client.model.geom.ModelPart;

/**
 * The pig's body showed scrambled texture under the owner's pack (Patrix):
 * its texture is laid out for the pack's own model, whose boxes give each
 * face its rectangle of a 64x32 texture. Animations are OptiFine
 * expressions, evaluated with Java's precedence.
 */
public final class CemModelsTestMain {
    private CemModelsTestMain() {}

    public static void main(String[] args) throws Exception {
        // Patrix's pig body (pig.jem): invertAxis "xy", its north face
        // drawn from u 35-45, v 16-32 of a 64x32 texture.
        float[][] faces = new float[6][];
        faces[CemModelFile.NORTH] = new float[] {35, 16, 45, 32};
        faces[CemModelFile.SOUTH] = new float[] {54, 16, 64, 32};
        CemModelFile.Box box = new CemModelFile.Box(new float[] {-5, -8, -3, 10, 16, 9}, null, faces, new float[3]);
        ModelPart.Cube cube = CemModels.cube(box, new int[] {64, 32}, true, true, false, false);
        ModelPart.Polygon north = null;
        for (ModelPart.Polygon polygon : cube.polygons) {
            if (polygon.normal().z() < -0.5f) {
                north = polygon;
            }
        }
        boolean placed = cube.polygons.length == 2 && north != null;
        float uMin = 1;
        float uMax = 0;
        float vMin = 1;
        float vMax = 0;
        for (ModelPart.Vertex vertex : north == null ? new ModelPart.Vertex[0] : north.vertices()) {
            placed &= vertex.z() == -3.0f && Math.abs(vertex.x()) == 5.0f && Math.abs(vertex.y()) == 8.0f;
            uMin = Math.min(uMin, vertex.u());
            uMax = Math.max(uMax, vertex.u());
            vMin = Math.min(vMin, vertex.v());
            vMax = Math.max(vMax, vertex.v());
        }
        check(placed && uMin == 35 / 64.0f && uMax == 45 / 64.0f && vMin == 0.5f && vMax == 1.0f,
            "cem: a pig body face shows the rectangle its model gives it, of the pack's 64x32 texture");

        CemExpression.Scope scope = name -> switch (name) {
            case "is_child" -> new CemExpression.Builtin(CemContext.Name.IS_CHILD.ordinal());
            case "var.x" -> new CemExpression.Var(0);
            default -> null;
        };
        String[] sources = {
            "1 + 2 * 3 == 7 && !false",
            "if(is_child, 2, 1) * clamp(var.x, 0, 2)",
            "-sin(pi / 2) + torad(180) - pi",
            "max(1, 5, 3) % 4 + between(var.x, 2, 4)",
        };
        float[] frame = new float[CemContext.Name.values().length];
        frame[CemContext.Name.IS_CHILD.ordinal()] = 1.0f;
        // Each expression interpreted, and compiled as an assignment to its
        // own variable after var.x.
        float[] interpreted = new float[sources.length];
        List<CemCompiler.Step> steps = new ArrayList<>();
        for (int i = 0; i < sources.length; i++) {
            CemExpression.Node node = CemExpression.parse(sources[i], scope);
            interpreted[i] = CemExpression.eval(node, frame, new float[] {3.0f});
            steps.add(new CemCompiler.Step(CemCompiler.VAR, null, 1 + i, node));
        }
        float[] compiled = new float[1 + sources.length];
        compiled[0] = 3.0f;
        CemCompiler.compile("test", steps).run(frame, compiled);
        boolean same = true;
        for (int i = 0; i < sources.length; i++) {
            same &= Float.floatToRawIntBits(compiled[1 + i]) == Float.floatToRawIntBits(interpreted[i]);
        }
        check(interpreted[0] == 1.0f && interpreted[1] == 4.0f && Math.abs(interpreted[2] + 1.0f) < 1.0e-6f
                && interpreted[3] == 2.0f && same,
            "cem: expressions take OptiFine's operators, precedence and functions, compiled as interpreted");

        // A repeated call is read back only while what it reads stands: var.x
        // is assigned between the sines, and the first cosine is on a branch.
        String[] program = {"sin(var.x) * 2", "var.x + 1", "sin(var.x) + sin(var.x)",
            "if(var.x > 100, cos(var.x), 0) + cos(var.x)", "cos(var.x)"};
        int[] targets = {1, 0, 2, 3, 4};
        float[] interpretedVars = {3.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float[] compiledVars = interpretedVars.clone();
        List<CemCompiler.Step> repeated = new ArrayList<>();
        for (int i = 0; i < program.length; i++) {
            CemExpression.Node node = CemExpression.parse(program[i], scope);
            float v = CemExpression.eval(node, frame, interpretedVars);
            if (Float.isFinite(v)) {
                interpretedVars[targets[i]] = v;
            }
            repeated.add(new CemCompiler.Step(CemCompiler.VAR, null, targets[i], node));
        }
        CemCompiler.compile("repeated", repeated).run(frame, compiledVars);
        boolean equal = true;
        for (int i = 0; i < compiledVars.length; i++) {
            equal &= Float.floatToRawIntBits(compiledVars[i]) == Float.floatToRawIntBits(interpretedVars[i]);
        }
        check(equal && interpretedVars[2] == 2.0f * (float) Math.sin(4.0),
            "cem: a repeated call is read back only while the vars and fields it reads are unassigned");
    }

    private static void check(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }
}
