package renderer.client.cem;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ThreadLocalRandom;
import net.minecraft.client.model.geom.ModelPart;

/**
 * OptiFine's custom entity model animation expressions (OptiFineDoc
 * cem_animation.txt), parsed once into a tree: numbers, pi, true and false,
 * the names a Scope resolves, the operators + - * / % ! && || > >= < <= ==
 * != with Java's precedence, and the documented functions. Every value is a
 * float; a boolean is 1 or 0. CemCompiler turns a model's trees into JVM
 * code; eval is the same arithmetic, node by node, where that cannot load.
 */
final class CemExpression {
    sealed interface Node permits Num, Builtin, Var, Field, Unary, Binary, Call {
    }

    record Num(float value) implements Node {
    }

    // A CemContext's values[index].
    record Builtin(int index) implements Node {
    }

    // The entity's variables[slot] (CemModels.entityVars).
    record Var(int slot) implements Node {
    }

    // One of a part's fields (FIELDS).
    record Field(ModelPart part, int field) implements Node {
    }

    // '-' or '!'.
    record Unary(char op, Node a) implements Node {
    }

    record Binary(String op, Node a, Node b) implements Node {
    }

    // A function by its name; arities are checked when parsed.
    record Call(String name, Node[] args) implements Node {
    }

    // A part's animated fields, as names and as Field.field codes.
    static final String[] FIELDS = {"tx", "ty", "tz", "rx", "ry", "rz", "sx", "sy", "sz", "visible", "visible_boxes"};
    static final int VISIBLE = 9;
    static final int VISIBLE_BOXES = 10;

    interface Scope {
        // A name's value; null when the model has no such name.
        Node resolve(String name);
    }

    static final class SyntaxException extends Exception {
        SyntaxException(String message) {
            super(message);
        }
    }

    static final Node ZERO = new Num(0.0f);
    private static final Node ONE = new Num(1.0f);

    private final String source;
    private final Scope scope;
    private final List<String> tokens = new ArrayList<>();
    private int next;

    private CemExpression(String source, Scope scope) {
        this.source = source;
        this.scope = scope;
    }

    static Node parse(String source, Scope scope) throws SyntaxException {
        CemExpression expression = new CemExpression(source, scope);
        expression.tokenize();
        Node node = expression.or();
        if (expression.next != expression.tokens.size()) {
            throw new SyntaxException("unexpected '" + expression.tokens.get(expression.next) + "' in " + source);
        }
        return node;
    }

    static int field(String name) {
        for (int i = 0; i < FIELDS.length; i++) {
            if (FIELDS[i].equals(name)) {
                return i;
            }
        }
        return -1;
    }

    private void tokenize() throws SyntaxException {
        int at = 0;
        while (at < source.length()) {
            char c = source.charAt(at);
            if (Character.isWhitespace(c)) {
                at++;
            } else if (Character.isDigit(c) || (c == '.' && at + 1 < source.length()
                && Character.isDigit(source.charAt(at + 1)))) {
                int end = at;
                while (end < source.length() && (Character.isDigit(source.charAt(end)) || source.charAt(end) == '.')) {
                    end++;
                }
                tokens.add(source.substring(at, end));
                at = end;
            } else if (Character.isLetter(c) || c == '_') {
                int end = at;
                while (end < source.length() && (Character.isLetterOrDigit(source.charAt(end))
                    || source.charAt(end) == '_' || source.charAt(end) == '.' || source.charAt(end) == ':')) {
                    end++;
                }
                tokens.add(source.substring(at, end));
                at = end;
            } else {
                String two = at + 1 < source.length() ? source.substring(at, at + 2) : "";
                if (two.equals("&&") || two.equals("||") || two.equals(">=") || two.equals("<=")
                    || two.equals("==") || two.equals("!=")) {
                    tokens.add(two);
                    at += 2;
                } else if ("+-*/%!<>(),".indexOf(c) >= 0) {
                    tokens.add(String.valueOf(c));
                    at++;
                } else {
                    throw new SyntaxException("unexpected '" + c + "' in " + source);
                }
            }
        }
    }

    private boolean accept(String token) {
        if (next < tokens.size() && tokens.get(next).equals(token)) {
            next++;
            return true;
        }
        return false;
    }

    private void expect(String token) throws SyntaxException {
        if (!accept(token)) {
            throw new SyntaxException("expected '" + token + "' in " + source);
        }
    }

    private Node or() throws SyntaxException {
        Node left = and();
        while (accept("||")) {
            left = new Binary("||", left, and());
        }
        return left;
    }

    private Node and() throws SyntaxException {
        Node left = equality();
        while (accept("&&")) {
            left = new Binary("&&", left, equality());
        }
        return left;
    }

    private Node equality() throws SyntaxException {
        Node left = comparison();
        while (true) {
            if (accept("==")) {
                left = new Binary("==", left, comparison());
            } else if (accept("!=")) {
                left = new Binary("!=", left, comparison());
            } else {
                return left;
            }
        }
    }

    private Node comparison() throws SyntaxException {
        Node left = additive();
        while (true) {
            if (accept("<")) {
                left = new Binary("<", left, additive());
            } else if (accept("<=")) {
                left = new Binary("<=", left, additive());
            } else if (accept(">")) {
                left = new Binary(">", left, additive());
            } else if (accept(">=")) {
                left = new Binary(">=", left, additive());
            } else {
                return left;
            }
        }
    }

    private Node additive() throws SyntaxException {
        Node left = multiplicative();
        while (true) {
            if (accept("+")) {
                left = new Binary("+", left, multiplicative());
            } else if (accept("-")) {
                left = new Binary("-", left, multiplicative());
            } else {
                return left;
            }
        }
    }

    private Node multiplicative() throws SyntaxException {
        Node left = unary();
        while (true) {
            if (accept("*")) {
                left = new Binary("*", left, unary());
            } else if (accept("/")) {
                left = new Binary("/", left, unary());
            } else if (accept("%")) {
                left = new Binary("%", left, unary());
            } else {
                return left;
            }
        }
    }

    private Node unary() throws SyntaxException {
        if (accept("-")) {
            return new Unary('-', unary());
        }
        if (accept("+")) {
            return unary();
        }
        if (accept("!")) {
            return new Unary('!', unary());
        }
        return primary();
    }

    private Node primary() throws SyntaxException {
        if (next >= tokens.size()) {
            throw new SyntaxException("unexpected end of " + source);
        }
        String token = tokens.get(next++);
        if (token.equals("(")) {
            Node inner = or();
            expect(")");
            return inner;
        }
        char first = token.charAt(0);
        if (Character.isDigit(first) || first == '.') {
            try {
                return new Num(Float.parseFloat(token));
            } catch (NumberFormatException failure) {
                throw new SyntaxException("bad number '" + token + "' in " + source);
            }
        }
        if (!Character.isLetter(first) && first != '_') {
            throw new SyntaxException("unexpected '" + token + "' in " + source);
        }
        if (accept("(")) {
            List<Node> args = new ArrayList<>();
            if (!accept(")")) {
                do {
                    args.add(or());
                } while (accept(","));
                expect(")");
            }
            return function(token, args.toArray(new Node[0]));
        }
        switch (token) {
            case "pi":
                return new Num((float) Math.PI);
            case "true":
                return ONE;
            case "false":
                return ZERO;
            default:
                break;
        }
        Node value = scope.resolve(token);
        if (value == null) {
            throw new SyntaxException("unknown name '" + token + "' in " + source);
        }
        return value;
    }

    private Node function(String name, Node[] args) throws SyntaxException {
        int count = args.length;
        switch (name) {
            case "sin", "cos", "tan", "asin", "acos", "atan", "torad", "todeg", "abs", "floor", "ceil", "round",
                "frac", "exp", "log", "sqrt", "signum" -> arity(name, count, 1);
            case "atan2", "pow", "fmod" -> arity(name, count, 2);
            case "clamp", "lerp", "between", "equals" -> arity(name, count, 3);
            case "min", "max" -> {
                if (count < 1) {
                    throw new SyntaxException(name + " needs arguments in " + source);
                }
            }
            case "in" -> {
                if (count < 2) {
                    throw new SyntaxException("in needs arguments in " + source);
                }
            }
            // if(cond, value, [cond2, value2, ...], else)
            case "if", "ifb" -> {
                if (count < 3 || count % 2 == 0) {
                    throw new SyntaxException(name + " needs cond, value, ..., else in " + source);
                }
                name = "if";
            }
            case "random" -> {
                if (count != 0) {
                    arity(name, count, 1);
                }
            }
            // print(id, n, x): its value, unprinted.
            case "print", "printb" -> {
                arity(name, count, 3);
                return args[2];
            }
            default -> throw new SyntaxException("unknown function '" + name + "' in " + source);
        }
        return new Call(name, args);
    }

    private void arity(String name, int count, int expected) throws SyntaxException {
        if (count != expected) {
            throw new SyntaxException(name + " takes " + expected + " arguments in " + source);
        }
    }

    // The node's value for the frame's values and the entity's variables,
    // evaluated as the compiled code does: operands left to right, && || if
    // in between clamp short-circuit.
    static float eval(Node node, float[] values, float[] vars) {
        return switch (node) {
            case Num n -> n.value();
            case Builtin b -> values[b.index()];
            case Var v -> vars[v.slot()];
            case Field f -> read(f.part(), f.field());
            case Unary u -> u.op() == '-'
                ? -eval(u.a(), values, vars)
                : (eval(u.a(), values, vars) == 0.0f ? 1.0f : 0.0f);
            case Binary b -> binary(b, values, vars);
            case Call c -> call(c.name(), c.args(), values, vars);
        };
    }

    static float read(ModelPart part, int field) {
        return switch (field) {
            case 0 -> part.x;
            case 1 -> part.y;
            case 2 -> part.z;
            case 3 -> part.xRot;
            case 4 -> part.yRot;
            case 5 -> part.zRot;
            case 6 -> part.xScale;
            case 7 -> part.yScale;
            case 8 -> part.zScale;
            case VISIBLE -> part.visible ? 1.0f : 0.0f;
            default -> part.skipDraw ? 0.0f : 1.0f;
        };
    }

    private static float binary(Binary b, float[] values, float[] vars) {
        switch (b.op()) {
            case "||":
                return eval(b.a(), values, vars) != 0.0f || eval(b.b(), values, vars) != 0.0f ? 1.0f : 0.0f;
            case "&&":
                return eval(b.a(), values, vars) != 0.0f && eval(b.b(), values, vars) != 0.0f ? 1.0f : 0.0f;
            default:
                break;
        }
        float x = eval(b.a(), values, vars);
        float y = eval(b.b(), values, vars);
        return switch (b.op()) {
            case "==" -> x == y ? 1.0f : 0.0f;
            case "!=" -> x != y ? 1.0f : 0.0f;
            case "<" -> x < y ? 1.0f : 0.0f;
            case "<=" -> x <= y ? 1.0f : 0.0f;
            case ">" -> x > y ? 1.0f : 0.0f;
            case ">=" -> x >= y ? 1.0f : 0.0f;
            case "+" -> x + y;
            case "-" -> x - y;
            case "*" -> x * y;
            case "/" -> x / y;
            default -> x % y;
        };
    }

    private static float call(String name, Node[] args, float[] values, float[] vars) {
        switch (name) {
            case "sin": return (float) Math.sin(eval(args[0], values, vars));
            case "cos": return (float) Math.cos(eval(args[0], values, vars));
            case "tan": return (float) Math.tan(eval(args[0], values, vars));
            case "asin": return (float) Math.asin(eval(args[0], values, vars));
            case "acos": return (float) Math.acos(eval(args[0], values, vars));
            case "atan": return (float) Math.atan(eval(args[0], values, vars));
            case "atan2": {
                float y = eval(args[0], values, vars);
                return (float) Math.atan2(y, eval(args[1], values, vars));
            }
            case "torad": return eval(args[0], values, vars) * (float) (Math.PI / 180.0);
            case "todeg": return eval(args[0], values, vars) * (float) (180.0 / Math.PI);
            case "abs": return Math.abs(eval(args[0], values, vars));
            case "floor": return (float) Math.floor(eval(args[0], values, vars));
            case "ceil": return (float) Math.ceil(eval(args[0], values, vars));
            case "round": return (float) Math.round(eval(args[0], values, vars));
            case "frac": {
                float x = eval(args[0], values, vars);
                return x - (float) Math.floor(x);
            }
            case "exp": return (float) Math.exp(eval(args[0], values, vars));
            case "log": return (float) Math.log(eval(args[0], values, vars));
            case "sqrt": return (float) Math.sqrt(eval(args[0], values, vars));
            case "signum": return Math.signum(eval(args[0], values, vars));
            case "pow": {
                float x = eval(args[0], values, vars);
                return (float) Math.pow(x, eval(args[1], values, vars));
            }
            case "fmod": {
                float x = eval(args[0], values, vars);
                float y = eval(args[1], values, vars);
                return x - y * (float) Math.floor(x / y);
            }
            // Below the minimum the minimum, else above the maximum the
            // maximum: never a throw, whatever the bounds (Java's
            // Math.clamp refuses reversed ones, and +0 above -0).
            case "clamp": {
                float x = eval(args[0], values, vars);
                float low = eval(args[1], values, vars);
                if (x < low) {
                    return low;
                }
                float high = eval(args[2], values, vars);
                return x > high ? high : x;
            }
            case "lerp": {
                float k = eval(args[0], values, vars);
                float x = eval(args[1], values, vars);
                return x + k * (eval(args[2], values, vars) - x);
            }
            case "between": {
                float x = eval(args[0], values, vars);
                return x >= eval(args[1], values, vars) && x <= eval(args[2], values, vars) ? 1.0f : 0.0f;
            }
            case "equals": {
                float x = eval(args[0], values, vars);
                return Math.abs(x - eval(args[1], values, vars)) <= eval(args[2], values, vars) ? 1.0f : 0.0f;
            }
            case "min":
            case "max": {
                boolean max = name.equals("max");
                float result = eval(args[0], values, vars);
                for (int i = 1; i < args.length; i++) {
                    float x = eval(args[i], values, vars);
                    result = max ? Math.max(result, x) : Math.min(result, x);
                }
                return result;
            }
            case "in": {
                float x = eval(args[0], values, vars);
                for (int i = 1; i < args.length; i++) {
                    if (eval(args[i], values, vars) == x) {
                        return 1.0f;
                    }
                }
                return 0.0f;
            }
            case "if": {
                for (int i = 0; i + 1 < args.length; i += 2) {
                    if (eval(args[i], values, vars) != 0.0f) {
                        return eval(args[i + 1], values, vars);
                    }
                }
                return eval(args[args.length - 1], values, vars);
            }
            case "random":
                return args.length == 0 ? ThreadLocalRandom.current().nextFloat() : seededRandom(eval(args[0], values, vars));
            default:
                return 0.0f;
        }
    }

    // random(seed): the same value in [0, 1) for the same seed, from the
    // seed's bits through SplitMix64's finaliser (Steele, Lea and Flood,
    // "Fast splittable pseudorandom number generators", OOPSLA 2014).
    static float seededRandom(float seed) {
        long z = Float.floatToIntBits(seed) * 0x9E3779B97F4A7C15L;
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        z ^= z >>> 31;
        return (z >>> 40) * 0x1.0p-24f;
    }
}
