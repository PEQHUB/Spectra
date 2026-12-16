package renderer.client.cem;

import static java.lang.constant.ConstantDescs.CD_Object;
import static java.lang.constant.ConstantDescs.CD_boolean;
import static java.lang.constant.ConstantDescs.CD_double;
import static java.lang.constant.ConstantDescs.CD_float;
import static java.lang.constant.ConstantDescs.CD_int;
import static java.lang.constant.ConstantDescs.CD_void;
import static java.lang.constant.ConstantDescs.INIT_NAME;
import static java.lang.constant.ConstantDescs.MTD_void;

import com.mojang.logging.LogUtils;
import java.lang.classfile.Attributes;
import java.lang.classfile.ClassFile;
import java.lang.classfile.ClassHierarchyResolver;
import java.lang.classfile.CodeBuilder;
import java.lang.classfile.Label;
import java.lang.classfile.MethodModel;
import java.lang.classfile.Opcode;
import java.lang.classfile.TypeKind;
import java.lang.classfile.attribute.CodeAttribute;
import java.lang.constant.ClassDesc;
import java.lang.constant.MethodTypeDesc;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import net.minecraft.client.model.geom.ModelPart;
import renderer.client.cem.CemExpression.Binary;
import renderer.client.cem.CemExpression.Builtin;
import renderer.client.cem.CemExpression.Call;
import renderer.client.cem.CemExpression.Field;
import renderer.client.cem.CemExpression.Node;
import renderer.client.cem.CemExpression.Num;
import renderer.client.cem.CemExpression.Unary;
import renderer.client.cem.CemExpression.Var;

/**
 * A model's animations (CemModels) as one JVM class, made when the model is
 * baked: each assignment's expression becomes straight-line float code that
 * reads the frame's values, the entity's variables and the parts' fields
 * directly, as javac would compile the same Java, so the JIT compiles it
 * like any method. Evaluated as a tree of closures, every operator and name
 * was an interface call the JIT could not inline, and with a pack's animated
 * mobs that was three quarters of the render thread (cavern, 2026-10-06).
 * The arithmetic and its order are CemExpression.eval's, which runs a model
 * whose class cannot be made.
 *
 * A pack's animations repeat their trigonometry: Patrix's pig makes 374 sin
 * and cos calls a frame, 227 of them again with the same argument. Each
 * pure call (CACHED) that is made again with the same inputs, every var and
 * field it reads unassigned since, is computed once and read back from the
 * program's scratch array. It is stored only where it is computed on every
 * run, never in a branch of if, &&, ||, clamp, between or in: a later read
 * always finds it. The values are the same floats; each Program runs on one
 * thread at a time, as the model it poses does.
 */
final class CemCompiler {
    interface Program {
        // values: the drawing thread's CemContext.values; vars: the entity's.
        void run(float[] values, float[] vars);
    }

    static final int PART = 0;
    static final int VAR = 1;
    static final int VARB = 2;

    // One assignment: a part's field (CemExpression.FIELDS) when kind is
    // PART, else the var./varb. slot.
    record Step(int kind, ModelPart part, int index, Node value) {
    }

    private static final ClassDesc SELF = ClassDesc.of("renderer.client.cem.CemCompiledAnimation");
    private static final ClassDesc PROGRAM = ClassDesc.of("renderer.client.cem.CemCompiler$Program");
    private static final ClassDesc EXPRESSION = ClassDesc.of("renderer.client.cem.CemExpression");
    private static final ClassDesc MODEL_PART = ClassDesc.of("net.minecraft.client.model.geom.ModelPart");
    private static final ClassDesc PARTS = MODEL_PART.arrayType();
    private static final ClassDesc FLOATS = CD_float.arrayType();
    private static final ClassDesc MATH = ClassDesc.of("java.lang.Math");
    private static final ClassDesc FLOAT = ClassDesc.of("java.lang.Float");
    private static final ClassDesc RANDOM = ClassDesc.of("java.util.concurrent.ThreadLocalRandom");
    private static final MethodTypeDesc RUN = MethodTypeDesc.of(CD_void, FLOATS, FLOATS);
    private static final MethodTypeDesc CHUNK = MethodTypeDesc.of(CD_void, FLOATS, FLOATS, PARTS, FLOATS);
    private static final MethodTypeDesc D_D = MethodTypeDesc.of(CD_double, CD_double);
    private static final MethodTypeDesc DD_D = MethodTypeDesc.of(CD_double, CD_double, CD_double);
    private static final MethodTypeDesc F_F = MethodTypeDesc.of(CD_float, CD_float);
    private static final MethodTypeDesc FF_F = MethodTypeDesc.of(CD_float, CD_float, CD_float);
    private static final MethodTypeDesc F_I = MethodTypeDesc.of(CD_int, CD_float);
    private static final MethodTypeDesc F_Z = MethodTypeDesc.of(CD_boolean, CD_float);
    // ModelPart's fields, by CemExpression.FIELDS code.
    private static final String[] PART_FIELDS =
        {"x", "y", "z", "xRot", "yRot", "zRot", "xScale", "yScale", "zScale", "visible", "skipDraw"};
    // HotSpot compiles no method of more than 8000 bytes of bytecode
    // (-XX:HugeMethodLimit, DontCompileHugeMethods): the assignments are
    // split into methods of about CHUNK_BYTES by an estimate, and every
    // method's real size is checked against the limit.
    private static final int HUGE_METHOD_LIMIT = 8000;
    private static final int CHUNK_BYTES = 6000;

    // The calls whose repeats are read back, when their arguments are pure.
    private static final Set<String> CACHED = Set.of(
        "sin", "cos", "tan", "asin", "acos", "atan", "floor", "ceil", "exp", "log", "sqrt", "atan2", "pow", "frac",
        "fmod", "random");

    private final Map<ModelPart, Integer> partIndex = new IdentityHashMap<>();
    private final List<ModelPart> parts = new ArrayList<>();
    // Each repeated call's key (key) and its slot in the scratch array.
    private final Map<String, Integer> slots = new HashMap<>();
    // While the steps are walked in their order: each var's and field's
    // assignments so far, the calls already stored (keys while slots are
    // chosen), and how deep inside branches the walk is.
    private final Map<Integer, Integer> versions = new HashMap<>();
    private final Set<String> stored = new HashSet<>();
    private int conditional;

    private CemCompiler() {}

    static Program compile(String model, List<Step> steps) {
        try {
            return new CemCompiler().generate(steps);
        } catch (Throwable failure) {
            LogUtils.getLogger().warn("Custom entity model {}: animations interpreted, not compiled", model, failure);
            return interpreted(steps);
        }
    }

    static Program interpreted(List<Step> steps) {
        Step[] all = steps.toArray(new Step[0]);
        return (values, vars) -> {
            for (Step step : all) {
                apply(step, CemExpression.eval(step.value(), values, vars), vars);
            }
        };
    }

    // The assignment of v, as the compiled code makes it. A value that is not
    // finite (a division by zero) leaves the part as it was: the pose must
    // stay finite for the trace.
    private static void apply(Step step, float v, float[] vars) {
        if (step.kind() == VAR) {
            if (Float.isFinite(v)) vars[step.index()] = v;
            return;
        }
        if (step.kind() == VARB) {
            vars[step.index()] = v != 0.0f ? 1.0f : 0.0f;
            return;
        }
        ModelPart part = step.part();
        switch (step.index()) {
            case 0 -> { if (Float.isFinite(v)) part.x = v; }
            case 1 -> { if (Float.isFinite(v)) part.y = v; }
            case 2 -> { if (Float.isFinite(v)) part.z = v; }
            case 3 -> { if (Float.isFinite(v)) part.xRot = v; }
            case 4 -> { if (Float.isFinite(v)) part.yRot = v; }
            case 5 -> { if (Float.isFinite(v)) part.zRot = v; }
            case 6 -> { if (Float.isFinite(v)) part.xScale = v; }
            case 7 -> { if (Float.isFinite(v)) part.yScale = v; }
            case 8 -> { if (Float.isFinite(v)) part.zScale = v; }
            case CemExpression.VISIBLE -> part.visible = v != 0.0f;
            default -> part.skipDraw = v == 0.0f;
        }
    }

    // The class, split into methods by the estimate and then by their real
    // sizes: a method over the limit splits again, and a single assignment
    // over it leaves the model to the interpreter (compile).
    private Program generate(List<Step> steps) throws Throwable {
        for (Step step : steps) {
            index(step.part());
            collect(step.value());
        }
        choose(steps);
        for (int budget = CHUNK_BYTES; ; budget /= 2) {
            List<List<Step>> chunks = split(steps, budget);
            byte[] code = build(chunks);
            int largest = largestMethod(code);
            if (largest <= HUGE_METHOD_LIMIT) {
                MethodHandles.Lookup lookup = MethodHandles.lookup().defineHiddenClass(code, true);
                return (Program) lookup.findConstructor(lookup.lookupClass(),
                    MethodType.methodType(void.class, ModelPart[].class)).invoke((Object) parts.toArray(new ModelPart[0]));
            }
            if (chunks.size() == steps.size()) {
                throw new IllegalStateException("an assignment compiles to " + largest + " bytes of bytecode");
            }
        }
    }

    private static List<List<Step>> split(List<Step> steps, int budget) {
        List<List<Step>> chunks = new ArrayList<>();
        List<Step> chunk = new ArrayList<>();
        int bytes = 0;
        for (Step step : steps) {
            int cost = 48 + estimate(step.value());
            if (!chunk.isEmpty() && bytes + cost > budget) {
                chunks.add(chunk);
                chunk = new ArrayList<>();
                bytes = 0;
            }
            chunk.add(step);
            bytes += cost;
        }
        if (!chunk.isEmpty()) {
            chunks.add(chunk);
        }
        return chunks;
    }

    private byte[] build(List<List<Step>> chunks) {
        ClassFile classFile = ClassFile.of(ClassFile.ClassHierarchyResolverOption.of(
            ClassHierarchyResolver.defaultResolver().orElse(
                ClassHierarchyResolver.ofClassLoading(CemCompiler.class.getClassLoader()))));
        return classFile.build(SELF, type -> {
            type.withFlags(ClassFile.ACC_FINAL | ClassFile.ACC_SUPER | ClassFile.ACC_SYNTHETIC);
            type.withSuperclass(CD_Object);
            type.withInterfaceSymbols(PROGRAM);
            type.withField("parts", PARTS, ClassFile.ACC_PRIVATE | ClassFile.ACC_FINAL);
            type.withField("scratch", FLOATS, ClassFile.ACC_PRIVATE | ClassFile.ACC_FINAL);
            type.withMethodBody(INIT_NAME, MethodTypeDesc.of(CD_void, PARTS), ClassFile.ACC_PUBLIC, body -> body
                .aload(0)
                .invokespecial(CD_Object, INIT_NAME, MTD_void)
                .aload(0)
                .aload(1)
                .putfield(SELF, "parts", PARTS)
                .aload(0)
                .loadConstant(slots.size())
                .newarray(TypeKind.FLOAT)
                .putfield(SELF, "scratch", FLOATS)
                .return_());
            type.withMethodBody("run", RUN, ClassFile.ACC_PUBLIC, body -> {
                body.aload(0).getfield(SELF, "parts", PARTS).astore(3);
                body.aload(0).getfield(SELF, "scratch", FLOATS).astore(4);
                for (int i = 0; i < chunks.size(); i++) {
                    body.aload(1).aload(2).aload(3).aload(4).invokestatic(SELF, "chunk" + i, CHUNK);
                }
                body.return_();
            });
            for (int i = 0; i < chunks.size(); i++) {
                List<Step> assignments = chunks.get(i);
                List<Step> before = new ArrayList<>();
                for (int j = 0; j < i; j++) {
                    before.addAll(chunks.get(j));
                }
                type.withMethodBody("chunk" + i, CHUNK, ClassFile.ACC_PRIVATE | ClassFile.ACC_STATIC, body -> {
                    // The state the earlier chunks leave, whatever order the
                    // methods are built in.
                    restart();
                    for (Step step : before) {
                        scan(step.value());
                        assigned(step);
                    }
                    for (Step step : assignments) {
                        assign(body, step);
                        assigned(step);
                    }
                    body.return_();
                });
            }
        });
    }

    private static int largestMethod(byte[] code) {
        int largest = 0;
        for (MethodModel method : ClassFile.of().parse(code).methods()) {
            largest = Math.max(largest, method.findAttribute(Attributes.code()).map(CodeAttribute::codeLength).orElse(0));
        }
        return largest;
    }

    // The repeated calls' slots: the steps walked once, every pure CACHED
    // call stored where it is first computed outside a branch; a key met
    // twice or more gets a slot. Walking again with only those stored skips
    // the same arguments, so the slots and the emitted code agree.
    private void choose(List<Step> steps) {
        Map<String, Integer> counts = new HashMap<>();
        restart();
        for (Step step : steps) {
            count(step.value(), counts);
            assigned(step);
        }
        List<String> keys = new ArrayList<>();
        for (String key : stored) {
            if (counts.get(key) >= 2) {
                keys.add(key);
            }
        }
        keys.sort(null);
        for (String key : keys) {
            slots.put(key, slots.size());
        }
        restart();
    }

    private void restart() {
        versions.clear();
        stored.clear();
        conditional = 0;
    }

    // An assignment makes a new version of what it assigns.
    private void assigned(Step step) {
        versions.merge(step.kind() == PART ? 1_000_000 + index(step.part()) * 16 + step.index() : step.index(), 1,
            Integer::sum);
    }

    private static boolean cacheable(Call call) {
        return CACHED.contains(call.name()) && call.args().length > 0 && pure(call);
    }

    // No random() without a seed below.
    private static boolean pure(Node node) {
        return switch (node) {
            case Unary u -> pure(u.a());
            case Binary b -> pure(b.a()) && pure(b.b());
            case Call c -> {
                if (c.name().equals("random") && c.args().length == 0) {
                    yield false;
                }
                for (Node arg : c.args()) {
                    if (!pure(arg)) yield false;
                }
                yield true;
            }
            default -> true;
        };
    }

    // The node's structure with the version of every var and field it reads.
    private String key(Node node) {
        StringBuilder out = new StringBuilder();
        key(node, out);
        return out.toString();
    }

    private void key(Node node, StringBuilder out) {
        switch (node) {
            case Num n -> out.append('n').append(Float.floatToRawIntBits(n.value()));
            case Builtin b -> out.append('b').append(b.index());
            case Var v -> out.append('v').append(v.slot()).append('@').append(versions.getOrDefault(v.slot(), 0));
            case Field f -> {
                int field = 1_000_000 + index(f.part()) * 16 + f.field();
                out.append('f').append(field).append('@').append(versions.getOrDefault(field, 0));
            }
            case Unary u -> {
                out.append('u').append(u.op()).append('(');
                key(u.a(), out);
                out.append(')');
            }
            case Binary b -> {
                out.append('(');
                key(b.a(), out);
                out.append(b.op());
                key(b.b(), out);
                out.append(')');
            }
            case Call c -> {
                out.append(c.name()).append('(');
                for (Node arg : c.args()) {
                    key(arg, out);
                    out.append(',');
                }
                out.append(')');
            }
        }
    }

    // choose's walk: every pure CACHED call counted and stored where first
    // computed outside a branch.
    private void count(Node node, Map<String, Integer> counts) {
        if (node instanceof Call c && cacheable(c)) {
            String key = key(c);
            counts.merge(key, 1, Integer::sum);
            if (stored.contains(key)) {
                return;
            }
            walk(c, counts, true);
            if (conditional == 0) {
                stored.add(key);
            }
            return;
        }
        walk(node, counts, true);
    }

    // The emitted code's walk without emitting (a chunk's start, build): a
    // slotted call is stored where computed outside a branch, read back after.
    private void scan(Node node) {
        if (node instanceof Call c && cacheable(c)) {
            String key = key(c);
            if (slots.containsKey(key)) {
                if (stored.contains(key)) {
                    return;
                }
                walk(c, null, false);
                if (conditional == 0) {
                    stored.add(key);
                }
                return;
            }
        }
        walk(node, null, false);
    }

    // The node's operands in the order and under the branches emit evaluates
    // them in.
    private void walk(Node node, Map<String, Integer> counts, boolean counting) {
        switch (node) {
            case Unary u -> visit(u.a(), counts, counting);
            case Binary b -> {
                visit(b.a(), counts, counting);
                boolean branch = b.op().equals("||") || b.op().equals("&&");
                conditional += branch ? 1 : 0;
                visit(b.b(), counts, counting);
                conditional -= branch ? 1 : 0;
            }
            case Call c -> {
                Node[] args = c.args();
                // From this argument on, each is evaluated only on a branch.
                int from = switch (c.name()) {
                    case "if" -> 1;
                    case "clamp", "between", "in" -> 2;
                    default -> args.length;
                };
                for (int i = 0; i < args.length; i++) {
                    conditional += i >= from ? 1 : 0;
                    visit(args[i], counts, counting);
                    conditional -= i >= from ? 1 : 0;
                }
            }
            default -> {
            }
        }
    }

    private void visit(Node node, Map<String, Integer> counts, boolean counting) {
        if (counting) {
            count(node, counts);
        } else {
            scan(node);
        }
    }

    private int index(ModelPart part) {
        if (part == null) {
            return -1;
        }
        Integer at = partIndex.get(part);
        if (at == null) {
            at = parts.size();
            partIndex.put(part, at);
            parts.add(part);
        }
        return at;
    }

    private void collect(Node node) {
        switch (node) {
            case Field f -> index(f.part());
            case Unary u -> collect(u.a());
            case Binary b -> {
                collect(b.a());
                collect(b.b());
            }
            case Call c -> {
                for (Node arg : c.args()) collect(arg);
            }
            default -> {
            }
        }
    }

    // Bytes the node compiles to, never fewer.
    private static int estimate(Node node) {
        return switch (node) {
            case Num n -> 3;
            case Builtin b -> 5;
            case Var v -> 5;
            case Field f -> 12;
            case Unary u -> 12 + estimate(u.a());
            case Binary b -> 20 + estimate(b.a()) + estimate(b.b());
            case Call c -> {
                int sum = 56;
                for (Node arg : c.args()) sum += 24 + estimate(arg);
                yield sum;
            }
        };
    }

    // The step's value into a local, then its assignment (apply).
    private void assign(CodeBuilder code, Step step) {
        emit(code, step.value());
        int v = code.allocateLocal(TypeKind.FLOAT);
        code.fstore(v);
        if (step.kind() == VAR || (step.kind() == PART && step.index() < CemExpression.VISIBLE)) {
            Label skip = code.newLabel();
            code.fload(v).invokestatic(FLOAT, "isFinite", F_Z).ifeq(skip);
            if (step.kind() == VAR) {
                code.aload(1).loadConstant(step.index()).fload(v).fastore();
            } else {
                part(code, step.part()).fload(v).putfield(MODEL_PART, PART_FIELDS[step.index()], CD_float);
            }
            code.labelBinding(skip);
            return;
        }
        if (step.kind() == VARB) {
            code.aload(1).loadConstant(step.index());
            code.fload(v).fconst_0().fcmpl();
            choose(code, Opcode.IFEQ);
            code.fastore();
            return;
        }
        part(code, step.part());
        code.fload(v).fconst_0().fcmpl();
        // visible = v != 0; visible_boxes: skipDraw = v == 0.
        Label no = code.newLabel();
        Label done = code.newLabel();
        code.branch(step.index() == CemExpression.VISIBLE ? Opcode.IFEQ : Opcode.IFNE, no);
        code.iconst_1().goto_(done);
        code.labelBinding(no).iconst_0();
        code.labelBinding(done);
        code.putfield(MODEL_PART, PART_FIELDS[step.index()], CD_boolean);
    }

    private CodeBuilder part(CodeBuilder code, ModelPart part) {
        return code.aload(2).loadConstant(index(part)).aaload();
    }

    // After a comparison's int: 0.0f when its branch (to "false") is taken,
    // else 1.0f.
    private static void choose(CodeBuilder code, Opcode falseBranch) {
        Label no = code.newLabel();
        Label done = code.newLabel();
        code.branch(falseBranch, no);
        code.fconst_1().goto_(done);
        code.labelBinding(no).fconst_0();
        code.labelBinding(done);
    }

    private void emit(CodeBuilder code, Node node) {
        switch (node) {
            case Num n -> code.loadConstant(n.value());
            case Builtin b -> code.aload(0).loadConstant(b.index()).faload();
            case Var v -> code.aload(1).loadConstant(v.slot()).faload();
            case Field f -> {
                if (f.field() == CemExpression.VISIBLE_BOXES) {
                    // skipDraw ? 0 : 1
                    code.fconst_1();
                    part(code, f.part()).getfield(MODEL_PART, "skipDraw", CD_boolean).i2f().fsub();
                } else if (f.field() == CemExpression.VISIBLE) {
                    part(code, f.part()).getfield(MODEL_PART, "visible", CD_boolean).i2f();
                } else {
                    part(code, f.part()).getfield(MODEL_PART, PART_FIELDS[f.field()], CD_float);
                }
            }
            case Unary u -> {
                emit(code, u.a());
                if (u.op() == '-') {
                    code.fneg();
                } else {
                    code.fconst_0().fcmpl();
                    choose(code, Opcode.IFNE);
                }
            }
            case Binary b -> binary(code, b);
            case Call c -> cached(code, c);
        }
    }

    // A slotted call (choose): read back once stored, else computed, and
    // stored where it is computed outside a branch.
    private void cached(CodeBuilder code, Call c) {
        if (cacheable(c)) {
            String key = key(c);
            Integer slot = slots.get(key);
            if (slot != null) {
                if (stored.contains(key)) {
                    code.aload(3).loadConstant(slot).faload();
                    return;
                }
                if (conditional == 0) {
                    code.aload(3).loadConstant(slot);
                    call(code, c.name(), c.args());
                    code.dup_x2().fastore();
                    stored.add(key);
                    return;
                }
            }
        }
        call(code, c.name(), c.args());
    }

    private void binary(CodeBuilder code, Binary b) {
        switch (b.op()) {
            case "||" -> {
                Label yes = code.newLabel();
                Label done = code.newLabel();
                emit(code, b.a());
                code.fconst_0().fcmpl().ifne(yes);
                branch(code, b.b());
                code.fconst_0().fcmpl().ifne(yes);
                code.fconst_0().goto_(done);
                code.labelBinding(yes).fconst_1();
                code.labelBinding(done);
                return;
            }
            case "&&" -> {
                Label no = code.newLabel();
                Label done = code.newLabel();
                emit(code, b.a());
                code.fconst_0().fcmpl().ifeq(no);
                branch(code, b.b());
                code.fconst_0().fcmpl().ifeq(no);
                code.fconst_1().goto_(done);
                code.labelBinding(no).fconst_0();
                code.labelBinding(done);
                return;
            }
            default -> {
            }
        }
        emit(code, b.a());
        emit(code, b.b());
        // Comparisons as javac compiles them: fcmpg for < and <=, fcmpl
        // for the rest, so that NaN compares false (true for !=).
        switch (b.op()) {
            case "+" -> code.fadd();
            case "-" -> code.fsub();
            case "*" -> code.fmul();
            case "/" -> code.fdiv();
            case "%" -> code.frem();
            case "<" -> { code.fcmpg(); choose(code, Opcode.IFGE); }
            case "<=" -> { code.fcmpg(); choose(code, Opcode.IFGT); }
            case ">" -> { code.fcmpl(); choose(code, Opcode.IFLE); }
            case ">=" -> { code.fcmpl(); choose(code, Opcode.IFLT); }
            case "==" -> { code.fcmpl(); choose(code, Opcode.IFNE); }
            default -> { code.fcmpl(); choose(code, Opcode.IFEQ); }
        }
    }

    // A node evaluated only on a branch (walk).
    private void branch(CodeBuilder code, Node node) {
        conditional++;
        emit(code, node);
        conditional--;
    }

    private int stashBranch(CodeBuilder code, Node node) {
        conditional++;
        int local = stash(code, node);
        conditional--;
        return local;
    }

    private void math(CodeBuilder code, String name) {
        code.f2d().invokestatic(MATH, name, D_D).d2f();
    }

    private int stash(CodeBuilder code, Node node) {
        emit(code, node);
        int local = code.allocateLocal(TypeKind.FLOAT);
        code.fstore(local);
        return local;
    }

    private void call(CodeBuilder code, String name, Node[] args) {
        switch (name) {
            case "sin", "cos", "tan", "asin", "acos", "atan", "floor", "ceil", "exp", "log", "sqrt" -> {
                emit(code, args[0]);
                math(code, name);
            }
            case "atan2", "pow" -> {
                emit(code, args[0]);
                code.f2d();
                emit(code, args[1]);
                code.f2d().invokestatic(MATH, name, DD_D).d2f();
            }
            case "torad" -> {
                emit(code, args[0]);
                code.loadConstant((float) (Math.PI / 180.0)).fmul();
            }
            case "todeg" -> {
                emit(code, args[0]);
                code.loadConstant((float) (180.0 / Math.PI)).fmul();
            }
            case "abs" -> {
                emit(code, args[0]);
                code.invokestatic(MATH, "abs", F_F);
            }
            case "signum" -> {
                emit(code, args[0]);
                code.invokestatic(MATH, "signum", F_F);
            }
            case "round" -> {
                emit(code, args[0]);
                code.invokestatic(MATH, "round", F_I).i2f();
            }
            case "frac" -> {
                int x = stash(code, args[0]);
                code.fload(x).fload(x);
                math(code, "floor");
                code.fsub();
            }
            case "fmod" -> {
                int x = stash(code, args[0]);
                int y = stash(code, args[1]);
                code.fload(x).fload(y).fload(x).fload(y).fdiv();
                math(code, "floor");
                code.fmul().fsub();
            }
            case "clamp" -> {
                // x < low ? low : (x > high ? high : x), high read only
                // when x is not below low.
                Label notLow = code.newLabel();
                Label notHigh = code.newLabel();
                Label done = code.newLabel();
                int x = stash(code, args[0]);
                int low = stash(code, args[1]);
                code.fload(x).fload(low).fcmpg().ifge(notLow);
                code.fload(low).goto_(done);
                code.labelBinding(notLow);
                int high = stashBranch(code, args[2]);
                code.fload(x).fload(high).fcmpl().ifle(notHigh);
                code.fload(high).goto_(done);
                code.labelBinding(notHigh).fload(x);
                code.labelBinding(done);
            }
            case "lerp" -> {
                int k = stash(code, args[0]);
                int x = stash(code, args[1]);
                code.fload(x).fload(k);
                emit(code, args[2]);
                code.fload(x).fsub().fmul().fadd();
            }
            case "between" -> {
                Label no = code.newLabel();
                Label done = code.newLabel();
                int x = stash(code, args[0]);
                code.fload(x);
                emit(code, args[1]);
                code.fcmpl().iflt(no);
                code.fload(x);
                branch(code, args[2]);
                code.fcmpg().ifgt(no);
                code.fconst_1().goto_(done);
                code.labelBinding(no).fconst_0();
                code.labelBinding(done);
            }
            case "equals" -> {
                emit(code, args[0]);
                emit(code, args[1]);
                code.fsub().invokestatic(MATH, "abs", F_F);
                emit(code, args[2]);
                code.fcmpg();
                choose(code, Opcode.IFGT);
            }
            case "min", "max" -> {
                int result = stash(code, args[0]);
                for (int i = 1; i < args.length; i++) {
                    int x = stash(code, args[i]);
                    code.fload(result).fload(x).invokestatic(MATH, name, FF_F).fstore(result);
                }
                code.fload(result);
            }
            case "in" -> {
                Label yes = code.newLabel();
                Label done = code.newLabel();
                int x = stash(code, args[0]);
                for (int i = 1; i < args.length; i++) {
                    if (i >= 2) {
                        branch(code, args[i]);
                    } else {
                        emit(code, args[i]);
                    }
                    code.fload(x).fcmpl().ifeq(yes);
                }
                code.fconst_0().goto_(done);
                code.labelBinding(yes).fconst_1();
                code.labelBinding(done);
            }
            case "if" -> {
                Label done = code.newLabel();
                for (int i = 0; i + 1 < args.length; i += 2) {
                    Label next = code.newLabel();
                    if (i == 0) {
                        emit(code, args[i]);
                    } else {
                        branch(code, args[i]);
                    }
                    code.fconst_0().fcmpl().ifeq(next);
                    branch(code, args[i + 1]);
                    code.goto_(done);
                    code.labelBinding(next);
                }
                if (args.length == 1) {
                    emit(code, args[0]);
                } else {
                    branch(code, args[args.length - 1]);
                }
                code.labelBinding(done);
            }
            case "random" -> {
                if (args.length == 0) {
                    code.invokestatic(RANDOM, "current", MethodTypeDesc.of(RANDOM))
                        .invokevirtual(RANDOM, "nextFloat", MethodTypeDesc.of(CD_float));
                } else {
                    emit(code, args[0]);
                    code.invokestatic(EXPRESSION, "seededRandom", F_F);
                }
            }
            default -> throw new IllegalArgumentException("unknown function " + name);
        }
    }
}
