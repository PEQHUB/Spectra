package renderer.client.spectra;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import renderer.client.spectra.SpectraSettings.Setting;

// Undo and redo over this game session's Spectra changes. A drag, a reset or
// a preset load is one step; quick wheel or key steps on one control merge.
final class SpectraHistory {
    static final SpectraHistory SESSION = new SpectraHistory();
    private static final int LIMIT = 200;
    private static final long MERGE_MILLIS = 800;

    static final class Change {
        final Setting setting;
        final double before;
        double after;

        Change(Setting setting, double before, double after) {
            this.setting = setting;
            this.before = before;
            this.after = after;
        }
    }

    static final class Step {
        final String label, mergeKey;
        final List<Change> changes = new ArrayList<>(2);
        long time;

        Step(String label, String mergeKey) {
            this.label = label;
            this.mergeKey = mergeKey;
        }
    }

    private final ArrayDeque<Step> undo = new ArrayDeque<>(), redo = new ArrayDeque<>();
    // The open step, and the step last committed while it is still on top.
    private Step open, last;

    private SpectraHistory() { }

    boolean canUndo() { return !undo.isEmpty(); }
    boolean canRedo() { return !redo.isEmpty(); }
    String undoLabel() { return undo.isEmpty() ? null : undo.peek().label; }
    String redoLabel() { return redo.isEmpty() ? null : redo.peek().label; }
    boolean recording() { return open != null; }

    void begin(String label, String mergeKey) {
        if (open == null) open = new Step(label, mergeKey);
    }

    void record(Setting setting, double before, double after) {
        if (open == null || before == after) return;
        for (Change change : open.changes) {
            if (change.setting == setting) {
                change.after = after;
                return;
            }
        }
        open.changes.add(new Change(setting, before, after));
    }

    void commit() {
        Step step = open;
        open = null;
        if (step == null) return;
        step.changes.removeIf(change -> change.before == change.after);
        if (step.changes.isEmpty()) return;
        long now = System.currentTimeMillis();
        Step top = undo.peek();
        if (step.mergeKey != null && top != null && step.mergeKey.equals(top.mergeKey)
                && now - top.time < MERGE_MILLIS && top.changes.size() == 1 && step.changes.size() == 1
                && top.changes.getFirst().setting == step.changes.getFirst().setting) {
            top.changes.getFirst().after = step.changes.getFirst().after;
            top.time = now;
            last = top;
            if (top.changes.getFirst().before == top.changes.getFirst().after) {
                undo.pop();
                last = null;
            }
        } else {
            step.time = now;
            undo.push(step);
            last = step;
            while (undo.size() > LIMIT) undo.removeLast();
        }
        redo.clear();
    }

    // The renderer refused a value and the setting went back to `value`: the
    // open step, or the step just committed, now ends there. A step left with
    // no change is dropped.
    void reconcile(Setting setting, double value) {
        Step step = open != null ? open : last != null && last == undo.peek() ? last : null;
        if (step == null) return;
        step.changes.removeIf(change -> {
            if (change.setting != setting) return false;
            change.after = value;
            return change.before == change.after;
        });
        if (step == last && step.changes.isEmpty()) {
            undo.pop();
            last = null;
        }
    }

    // Applies the step's before values; returns its label or null.
    String undo() {
        commit();
        last = null;
        Step step = undo.poll();
        if (step == null) return null;
        SpectraSettings.beginBatch();
        try {
            for (int i = step.changes.size() - 1; i >= 0; i--) {
                Change change = step.changes.get(i);
                SpectraSettings.set(change.setting, change.before);
            }
        } finally {
            SpectraSettings.endBatch();
        }
        redo.push(step);
        return step.label;
    }

    String redo() {
        commit();
        last = null;
        Step step = redo.poll();
        if (step == null) return null;
        SpectraSettings.beginBatch();
        try {
            for (Change change : step.changes) SpectraSettings.set(change.setting, change.after);
        } finally {
            SpectraSettings.endBatch();
        }
        step.time = 0; // never merges with a later step
        undo.push(step);
        return step.label;
    }
}
