package renderer.client.spectra;

import com.mojang.blaze3d.platform.InputConstants;
import com.mojang.blaze3d.platform.cursor.CursorTypes;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.function.Predicate;
import net.minecraft.ChatFormatting;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.gui.GuiGraphicsExtractor;
import net.minecraft.client.gui.components.AbstractWidget;
import net.minecraft.client.gui.components.EditBox;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.client.gui.screens.options.controls.KeyBindsScreen;
import net.minecraft.client.input.CharacterEvent;
import net.minecraft.client.input.KeyEvent;
import net.minecraft.client.input.MouseButtonEvent;
import net.minecraft.network.chat.Component;
import net.minecraft.util.FormattedCharSequence;
import renderer.client.RendererClient;
import renderer.client.presentation.FlipGpuSurface;
import renderer.client.spectra.SpectraSettings.ActionKind;
import renderer.client.spectra.SpectraSettings.Category;
import renderer.client.spectra.SpectraSettings.Choice;
import renderer.client.spectra.SpectraSettings.Entry;
import renderer.client.spectra.SpectraSettings.Picks;
import renderer.client.spectra.SpectraSettings.Readout;
import renderer.client.spectra.SpectraSettings.Setting;
import renderer.client.spectra.SpectraSettings.Slider;
import renderer.client.spectra.SpectraSettings.Toggle;

// The Spectra menu. One custom-drawn tree: a header with status chips and
// search, the pages' tabs, a scrolling list of rows and a footer. The three
// EditBoxes are its only children; everything else is drawn and hit-tested
// here. Values apply as they change; nothing in an input or draw path throws.
public final class SpectraScreen extends Screen {
    // Slate surfaces. Sea glass marks selection, amber marks inactive controls.
    private static final int PANEL = 0xF411171D, RAISED = 0xFF1B242C, SCRIM = 0x73000000;
    private static final int EDGE = 0x24FFFFFF, EDGE_HI = 0x57FFFFFF, SHEEN = 0x0CFFFFFF;
    private static final int HOVER = 0x153BDDCA, SELECTED = 0xFF24403F, FIELD = 0xFF0F141A, HAIRLINE = 0x15FFFFFF;
    private static final int TEXT = 0xFFE0E8EB, TEXT_2 = 0xFFAFBFC9, TEXT_3 = 0xFF84949F, WHITE = 0xFFFFFFFF;
    private static final int ACCENT = 0xFF7AEDD0, ACCENT_DIM = 0xFF51BFA8, ACCENT_BG = 0x407AEDD0, ACCENT_LINE = 0xAA7AEDD0;
    private static final int WARN = 0xFFFFC26E, DANGER = 0xFFFF8D89, GOOD = ACCENT;
    private static final int TRACK = 0xFF41505C, TRACK_DIM = 0xFF2C3842, KNOB = 0xFFD8E3EC, DIM_FILL = 0xFF53626D;
    private static final int BAR = 0xFF171E26, INK = 0xFF0C2523, BUTTON = 0xFF2A3540;
    private static final int CARD_BG = 0xF80F141A, WELL_BG = 0xC40A0E13, ID = 0xFF5C6B75;
    private static final int PILL_BG = 0x227AEDD0, PILL_EDGE = 0x527AEDD0, PILL_TEXT = 0xFFC8FAEE;
    private static final int WARN_BG = 0x28FFC26E, WARN_EDGE = 0x70FFC26E, WARN_TEXT = 0xFFFFE0AA;
    private static final int DANGER_BG = 0x2AFF8D89, DANGER_EDGE = 0x77FF8D89;
    private static final String TITLE = "Spectra";
    // The Keys button's card: each key and what it does.
    private static final String KEYS = "Keys";
    private static final String[][] SHORTCUTS = {
        {"H", "Hold to hide the menu and see the picture"},
        {"B", "Hold to compare the tone with its defaults"},
        {"Shift", "Fine steps, and the full help on a row"},
        {"Ctrl", "Coarse steps"},
        {"Ctrl+F", "Search every page"},
        {"Ctrl+Z / Y", "Undo or redo"},
        {"Esc", "Close a popup, clear the search, or close"}};
    private static final String[] RR_SHORT = {"Off", "UP", "Perf", "Bal", "Qual", "DLAA"};
    private static final int DROP_ROW = 16;
    private static final long TOOLTIP_DELAY = 200, STATUS_MILLIS = 4000, WHEEL_LATCH = 400, CONFIRM_MILLIS = 3000;

    private static final int BASE = 0, POPUP = 1, MODAL = 2;
    private static final int A_NONE = 0, A_PRESETS = 1, A_UNDO = 2, A_RESET_CATEGORY = 3, A_RESET_ALL = 4, A_DONE = 5,
        A_MENU = 6;
    private static final int A_REFERENCE = 10, A_LOAD = 11, A_SAVE = 12, A_DELETE = 13, A_SAVE_NEW = 14;
    private static final int A_EXPORT = 15, A_FOLDER = 16, A_PROMPT_SAVE = 20, A_PROMPT_CANCEL = 21;
    private static final int A_CLEAR_SEARCH = 30, A_MODIFIED = 31, A_ROW = 40, A_TAB = 50, A_GROUP = 51,
        A_SECTION = 52, A_MORE = 53, A_RESET_SECTION = 54, A_DROP = 60, A_PICKS = 61, A_BOOST = 62;

    // Presets, Undo, the menu's own settings and the keys' help on the left;
    // Reset page and Done on the right.
    private static final int[] FOOTER_ACTIONS = {A_PRESETS, A_UNDO, A_MENU, A_NONE, A_RESET_CATEGORY, A_DONE};
    private static final String[] FOOTER_TIPS = {"Reference, your presets, export and import, and Reset all", null,
        "This menu's own settings: the key that opens it and whether it pauses the game", KEYS, null,
        "Close. Changes are already applied and saved (Esc or the Spectra key)"};
    // The pages on the tabs; the menu's own settings open from the footer.
    private static final Category[] TABS = Arrays.stream(Category.values())
        .filter(category -> category != Category.INTERFACE).toArray(Category[]::new);
    private static final String[] POPUP_LABELS = {"Save new…", "Export", "Open folder"};
    private static final int[] POPUP_ACTIONS = {A_SAVE_NEW, A_EXPORT, A_FOLDER};
    private static final String[] POPUP_TIPS = {
        "Save the current look under a new name; the display, frame and menu settings are left out",
        "Write Spectra's own settings to a timestamped file in the preset folder",
        "Open the preset folder; put exported files there to import them"};
    private static final String[] COUNTS = new String[100];
    private static final String GROUP_TIP = "Open this category and clear the filter";

    static {
        for (int i = 0; i < COUNTS.length; i++) COUNTS[i] = Integer.toString(i);
    }

    private enum Kind { GROUP, SECTION, ROW, MORE, EMPTY }
    private enum Area { SEARCH, TABS, LIST }

    private static final class Item {
        final Kind kind;
        final Entry entry;
        final Category category;
        final Component heading;
        // A section heading's or More row's section, as its settings name it.
        String section;
        // A More row's settings.
        List<Entry> more = List.of();
        int y, h, matchFrom = -1, matchTo = -1;
        long lastHover;
        String label = "", shown = "";
        double shownFor = Double.NaN;

        Item(Kind kind, Entry entry, Category category, String text) {
            this.kind = kind;
            this.entry = entry;
            this.category = category;
            this.heading = kind == Kind.SECTION ? Component.literal(text).withStyle(ChatFormatting.BOLD) : null;
        }
    }

    private static final class Hit {
        int x0, y0, x1, y1, action, arg, layer;
        String tip;

        boolean contains(double x, double y) { return x >= x0 && x < x1 && y >= y0 && y < y1; }
    }

    // Session memory; the last category and its scroll also persist.
    private static Category lastCategory, lastTab = Category.GRAPHICS;
    private static final int[] lastScroll = new int[Category.values().length];

    private final Screen parent;
    private final SpectraHistory history = SpectraHistory.SESSION;
    private EditBox search, valueEditor, promptBox;
    private Category category;
    private boolean modifiedOnly;
    private String[] terms = new String[0];
    private final List<Item> items = new ArrayList<>();
    private final int[] modifiedCounts = new int[Category.values().length];
    private final int[] matchCounts = new int[Category.values().length];
    private int contentHeight, pendingScroll, seenRevision = -1, seenRefusals = SpectraSettings.refusals();
    // The category's entries hidden when its list was built (hiddenMask()),
    // and a rebuild the revision asked for that still waits.
    private long hiddenMask;
    private boolean rebuildPending;
    private double scroll, scrollTarget, wheelAccum;
    private Object wheelTarget;
    private long lastFrameNanos, lastListScroll, frameMillis;

    // Layout.
    private boolean compact, stackedHeader, keyboardFocus;
    private float captionScale;
    // The menu's own units: at GUI scale 3 and up it draws one step finer
    // than the GUI (2/3 at 3), still whole pixels per unit.
    private float ui = 1;
    private int vw, vh;
    private int margin, rowH;
    private int panelX0, panelX1, headerY0, headerY1, footerY0, footerY1;
    private int tabsY0, tabsY1, listX0, listX1, listY0, listY1, inner0, inner1;
    private final int[] tabX = new int[TABS.length + 1];
    private int colLabel0, colLabel1, colCtrl0, colCtrl1, colValue0, colValue1, colReset0, colReset1;
    private int searchX0, searchX1, searchY0, searchY1, pillX0, pillX1, chipsX0, chipsX1;
    private int popX0, popX1, popY0, popY1, popRows;
    private int presetsX0, presetsX1;
    private final int[] footerX0 = new int[FOOTER_ACTIONS.length], footerX1 = new int[FOOTER_ACTIONS.length];
    private final String[] footerLabel = new String[FOOTER_ACTIONS.length];
    private int footerBtnY0, footerBtnY1;
    private record Segments(int[] edges, String[] labels) { }
    private static final Segments NO_SEGMENTS = new Segments(null, null);
    private final Map<Object, Segments> segmentCache = new HashMap<>();

    // Interaction.
    private Area area = Area.LIST;
    private int focusIndex = -1;
    private Slider dragSetting;
    private boolean dragFine, scrollbarDrag;
    private double dragAnchorX, dragAnchorPos, scrollbarGrab;
    private EditBox textDrag;
    private Slider editing;
    private Item editingItem;
    private int peekKey = -1, abKey = -1;
    private boolean presetsOpen, promptOpen;
    // The list open under a row: a choice's options, or a slider's picks.
    private Setting dropFor;
    private int dropX0, dropX1, dropY0, dropY1;
    private List<SpectraPresets.Preset> presets = List.of();
    private String[][] presetTips = new String[0][];
    private int presetScroll, confirmAction = A_NONE;
    private String confirmName, promptError = "", status = "";
    private long confirmUntil, statusUntil;
    private int statusColor = TEXT_2;
    private Object hoverKey;
    private long hoverSince;
    private long lastCardMillis;
    private boolean quickHover;

    // Header chips: output, Ray Reconstruction, Spectra Boost (a click
    // switches it), FPS.
    private static final int CHIPS = 4, BOOST_CHIP = 2;
    private final String[] chipFull = new String[CHIPS], chipShort = new String[CHIPS], chipShown = new String[CHIPS];
    private final String[] chipTip = new String[CHIPS];
    private String chipTipFor;
    private final int[] chipX0 = new int[CHIPS], chipX1 = new int[CHIPS], chipColor = {TEXT_2, TEXT_2, TEXT_2, TEXT_3};
    private int chipFps = -1;
    private String undoTipFor, undoTip = "Nothing to undo", resetTip = "";
    private Category resetTipFor;

    private final Hit[] hits = new Hit[128];
    private int hitCount, clipY0 = Integer.MIN_VALUE, clipY1 = Integer.MAX_VALUE;

    public SpectraScreen(Screen parent) {
        super(Component.literal(TITLE));
        this.parent = parent;
        for (int i = 0; i < hits.length; i++) hits[i] = new Hit();
        Category start = Category.GRAPHICS;
        int startScroll = 0;
        if (lastCategory == null) {
            Category saved = Category.byId(SpectraSettings.uiCategory());
            if (saved != null) {
                lastCategory = saved;
                lastScroll[saved.ordinal()] = SpectraSettings.uiScroll();
            }
        }
        if (lastCategory != null) {
            start = lastCategory;
            startScroll = lastScroll[start.ordinal()];
        }
        category = start;
        pendingScroll = startScroll;
    }

    // ------------------------------------------------------------ lifecycle

    @Override
    protected void init() {
        try {
            if (search == null) {
                search = field(64);
                search.setResponder(this::onSearch);
                valueEditor = field(24);
                valueEditor.setVisible(false);
                promptBox = field(48);
                promptBox.setVisible(false);
            }
            clearWidgets();
            addWidget(search);
            addWidget(valueEditor);
            addWidget(promptBox);
            layout();
            rebuild();
            scroll = scrollTarget = Math.clamp(pendingScroll, 0, maxScroll());
            refreshDynamic();
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra layout failed");
        }
    }

    private EditBox field(int maxLength) {
        EditBox box = new EditBox(font, 0, 0, 40, 10, Component.empty());
        box.setBordered(false);
        box.setTextShadow(false);
        box.setTextColor(TEXT);
        box.setMaxLength(maxLength);
        return box;
    }

    @Override
    protected void setInitialFocus() { }

    @Override
    protected void repositionElements() {
        try {
            layout();
            positionItems();
            scrollTarget = Math.clamp(scrollTarget, 0, maxScroll());
            scroll = scrollTarget;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra layout failed");
        }
    }

    @Override
    public boolean isPauseScreen() { return SpectraSettings.PAUSE_GAME.on(); }

    @Override
    public boolean shouldCloseOnEsc() { return false; }

    @Override
    public void onClose() {
        try { minecraft.gui.setScreen(parent); } catch (Throwable failure) { SpectraSettings.warnOnce("Could not close Spectra"); }
    }

    @Override
    public void removed() {
        try {
            if (editing != null) commitEdit(true);
            if (dragSetting != null) {
                history.commit();
                dragSetting = null;
            }
            endAb();
            peekKey = -1;
            lastCategory = category;
            lastScroll[category.ordinal()] = (int) Math.round(scrollTarget);
            SpectraSettings.rememberUi(category.id, lastScroll[category.ordinal()]);
            SpectraSettings.flush();
            SpectraSettings.saveLater();
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Could not close Spectra cleanly");
        }
    }

    @Override
    public void tick() {
        try {
            refreshDynamic();
            if (confirmName != null && System.currentTimeMillis() > confirmUntil) confirmName = null;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra tick failed");
        }
    }

    // O with no text field focused closes; during peek it is swallowed.
    boolean closeFromKey() {
        if (peekKey != -1) return true;
        if (textFocused()) return false;
        onClose();
        return true;
    }

    private boolean textFocused() {
        return promptOpen || editing != null || (search != null && search.isFocused());
    }

    // --------------------------------------------------------------- layout

    private void layout() {
        int scale = minecraft.getWindow().getGuiScale();
        ui = scale >= 3 ? (scale - 1) / (float) scale : 1;
        vw = (int) Math.floor(width / ui);
        vh = (int) Math.floor(height / ui);
        compact = vh < 320 || vw < 480;
        // Snap secondary captions to whole device pixels. Row labels stay at native scale.
        float device = scale * ui;
        captionScale = device >= 3 ? Math.round(device * 0.7f) / device : 1;
        margin = compact ? 4 : 12;
        rowH = compact ? 14 : 16;
        int available = Math.max(160, vw - 2 * margin);
        int panelW = Math.min(available, Math.clamp(vw * 30 / 100, 442, 560));
        panelX0 = margin;
        panelX1 = margin + panelW;
        headerY0 = margin;
        stackedHeader = panelW < 390;
        headerY1 = headerY0 + (stackedHeader ? 39 : compact ? 24 : 32);
        tabsY0 = headerY1;
        tabsY1 = tabsY0 + (compact ? 20 : 26);
        for (int i = 0; i <= TABS.length; i++) tabX[i] = panelX0 + 1 + (panelW - 2) * i / TABS.length;

        listX0 = panelX0 + 1;
        listX1 = panelX1 - 1;
        listY0 = tabsY1 + 1;
        inner0 = listX0 + (compact ? 10 : 14);
        inner1 = listX1 - 10;
        int cw = inner1 - inner0;
        colReset1 = inner1;
        colReset0 = inner1 - 9;
        colValue1 = colReset0 - 5;
        colValue0 = colValue1 - Math.clamp(cw * 18 / 100, 64, 82);
        colLabel0 = inner0;
        colLabel1 = inner0 + Math.clamp(cw * 36 / 100, 86, 182);
        colCtrl0 = colLabel1 + 6;
        colCtrl1 = Math.max(colCtrl0 + 30, colValue0 - 6);
        segmentCache.clear();

        int searchW = Math.clamp(panelW * 25 / 100, 78, 140);
        searchX1 = panelX1 - 9;
        searchX0 = searchX1 - searchW;
        searchY0 = stackedHeader ? headerY0 + 5 : (headerY0 + headerY1) / 2 - 8;
        searchY1 = searchY0 + 16;
        search.setX(searchX0 + 17);
        search.setY(searchY0 + 5);
        search.setWidth(searchW - 29);
        search.setHeight(9);
        pillX1 = searchX0 - 5;
        pillX0 = pillX1 - font.width("Modified") - 21;
        chipsX0 = panelX0 + (stackedHeader ? 5 : compact ? 74 : 91);
        chipsX1 = stackedHeader ? panelX1 - 5 : pillX0 - 5;
        layoutChips();

        String[] full = {"Presets ▴", "Undo", "Interface", "Keys", "Reset page", "Done"};
        String[] small = {"Presets", "Undo", "⚙", "?", "Reset", "Done"};
        int pad = compact ? 9 : 16, spacing = 4;
        String[] chosen = full;
        int total = 0;
        for (String label : full) total += font.width(label) + pad + spacing;
        if (total + 16 > panelW) chosen = small;
        System.arraycopy(chosen, 0, footerLabel, 0, FOOTER_ACTIONS.length);
        int x = panelX0 + 9;
        for (int i = 0; i < 4; i++) {
            footerX0[i] = x;
            footerX1[i] = x + font.width(chosen[i]) + pad;
            x = footerX1[i] + spacing;
        }
        x = panelX1 - 9;
        for (int i = FOOTER_ACTIONS.length - 1; i >= 4; i--) {
            footerX1[i] = x;
            footerX0[i] = x - font.width(chosen[i]) - pad;
            x = footerX0[i] - spacing;
        }
        presetsX0 = footerX0[0];
        presetsX1 = footerX1[0];
    }

    // Fit short pages to their content. Keep the controls at the top stationary.
    private void positionFooter() {
        int h = compact ? 24 : 32;
        footerY0 = Math.min(vh - margin - h, listY0 + contentHeight);
        footerY1 = footerY0 + h;
        listY1 = footerY0;
        footerBtnY0 = footerY0 + (compact ? 5 : 7);
        footerBtnY1 = footerY1 - (compact ? 5 : 7);
        layoutPopup();
    }

    private void layoutChips() {
        int count = CHIPS;
        while (count > 0) {
            for (int useShort = 0; useShort <= 1; useShort++) {
                int x = chipsX0;
                boolean fits = true;
                for (int i = 0; i < count; i++) {
                    String text = useShort == 1 ? chipShort[i] : chipFull[i];
                    if (i == BOOST_CHIP && text == null) {
                        chipShown[i] = null;
                        continue;
                    }
                    if (text == null) text = "";
                    int w = font.width(text) + 10;
                    if (x + w > chipsX1) {
                        fits = false;
                        break;
                    }
                    chipX0[i] = x;
                    chipX1[i] = x + w;
                    chipShown[i] = text;
                    x += w + 4;
                }
                if (fits) {
                    for (int i = count; i < CHIPS; i++) chipShown[i] = null;
                    return;
                }
            }
            count--;
        }
        Arrays.fill(chipShown, null);
    }

    private void layoutPopup() {
        int w = Math.min(306, panelX1 - panelX0 - 18);
        int fixed = 5 + 13 + 15 + 4 + 4 + 17 + 5;
        int room = Math.max(footerY0 - 2 - (headerY1 + 4), vh - margin - footerY1 - 2) - fixed;
        popRows = Math.max(1, Math.min(Math.max(1, presets.size()), room / 15));
        presetScroll = Math.clamp(presetScroll, 0, Math.max(0, presets.size() - popRows));
        int h = fixed + popRows * 15;
        popX0 = presetsX0;
        popX1 = popX0 + w;
        popY0 = footerY0 - 2 - h < headerY1 && footerY1 + 2 + h <= vh - margin
            ? footerY1 + 2 : Math.max(margin, footerY0 - 2 - h);
        popY1 = popY0 + h;
    }

    private void positionItems() {
        int y = 6;
        int labelW = colLabel1 - colLabel0;
        Kind previous = null;
        for (Item item : items) {
            item.h = switch (item.kind) {
                case GROUP -> 18;
                case SECTION -> compact ? 16 : 20;
                case MORE -> compact ? 14 : 16;
                case ROW -> rowH;
                case EMPTY -> 40;
            };
            if ((item.kind == Kind.GROUP || item.kind == Kind.SECTION) && previous != null) y += 4;
            previous = item.kind;
            item.y = y;
            y += item.h;
            if (item.kind == Kind.ROW) {
                int w = item.entry instanceof Toggle ? colValue1 - 26 - colLabel0 : labelW;
                item.label = ellipsize(item.entry.label, w);
            }
        }
        contentHeight = y + 7;
        positionFooter();
    }

    private int maxScroll() { return Math.max(0, contentHeight - (listY1 - listY0)); }

    // ------------------------------------------------------------- content

    private boolean filtering() { return terms.length > 0 || modifiedOnly; }

    private void onSearch(String text) {
        try {
            String query = text == null ? "" : text.strip().toLowerCase(Locale.ROOT);
            closeDrop();
            terms = query.isEmpty() ? new String[0] : query.split("\\s+");
            rebuild();
            scroll = scrollTarget = 0;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra search failed");
        }
    }

    private void rebuild() {
        Item focusedItem = focusIndex >= 0 && focusIndex < items.size() ? items.get(focusIndex) : null;
        Entry focused = focusedItem != null ? focusedItem.entry : null;
        Kind focusedKind = focusedItem != null ? focusedItem.kind : null;
        String focusedSection = focusedItem != null && focusedItem.entry == null ? focusedItem.section : null;
        items.clear();
        Arrays.fill(matchCounts, 0);
        if (!filtering()) {
            hiddenMask = hiddenMask();
            for (String section : category.sections) {
                Toggle master = null;
                List<Entry> rows = new ArrayList<>(), more = new ArrayList<>();
                for (Entry entry : SpectraSettings.ENTRIES) {
                    if (entry.category != category || !section.equals(entry.section)) continue;
                    if (entry instanceof Toggle toggle && toggle.heading) master = toggle;
                    else if (!entry.hidden()) (entry.more ? more : rows).add(entry);
                }
                if (master == null && rows.isEmpty() && more.isEmpty()) continue;
                Item heading = new Item(Kind.SECTION, master, category, section.toUpperCase(Locale.ROOT));
                heading.section = section;
                items.add(heading);
                for (Entry entry : rows) items.add(new Item(Kind.ROW, entry, category, null));
                if (more.isEmpty()) continue;
                Item disclosure = new Item(Kind.MORE, null, category, null);
                disclosure.section = section;
                disclosure.more = more;
                items.add(disclosure);
                if (SpectraSettings.sectionOpen(category, section)) {
                    for (Entry entry : more) items.add(new Item(Kind.ROW, entry, category, null));
                }
            }
        } else {
            for (Category c : Category.values()) {
                boolean grouped = false;
                for (Entry entry : SpectraSettings.ENTRIES) {
                    if (entry.category != c || !visibleInFilter(entry)) continue;
                    if (!grouped) {
                        items.add(new Item(Kind.GROUP, null, c, c.label));
                        grouped = true;
                    }
                    Item row = new Item(Kind.ROW, entry, c, null);
                    if (terms.length > 0) {
                        int at = entry.label.toLowerCase(Locale.ROOT).indexOf(terms[0]);
                        if (at >= 0) {
                            row.matchFrom = at;
                            row.matchTo = at + terms[0].length();
                        }
                    }
                    items.add(row);
                    matchCounts[c.ordinal()]++;
                }
            }
            if (items.isEmpty()) items.add(new Item(Kind.EMPTY, null, null, null));
        }
        positionItems();
        focusIndex = -1;
        for (int i = 0; i < items.size(); i++) {
            Item item = items.get(i);
            if (focused != null && item.entry == focused) focusIndex = i;
            if (focusedSection != null && item.kind == focusedKind && focusedSection.equals(item.section)) focusIndex = i;
            if (item.entry instanceof Readout readout) item.shown = readout.text();
        }
        scrollTarget = Math.clamp(scrollTarget, 0, maxScroll());
        scroll = Math.clamp(scroll, 0, maxScroll());
    }

    private boolean visibleInFilter(Entry entry) {
        if (terms.length > 0 && !entry.matches(terms)) return false;
        return !modifiedOnly || (entry instanceof Setting setting && setting.modified());
    }

    private void setCategory(Category next) {
        closeDrop();
        lastScroll[category.ordinal()] = (int) Math.round(scrollTarget);
        category = next;
        lastCategory = next;
        if (next != Category.INTERFACE) lastTab = next;
        if (filtering()) {
            for (Item item : items) {
                if (item.kind == Kind.GROUP && item.category == next) {
                    scrollTarget = Math.clamp(item.y - 4, 0, maxScroll());
                    return;
                }
            }
            return;
        }
        rebuild();
        scroll = scrollTarget = Math.clamp(lastScroll[next.ordinal()], 0, maxScroll());
    }

    private void syncRevision() {
        SpectraSettings.pullMirrors();
        int revision = SpectraSettings.revision();
        if (revision != seenRevision) {
            seenRevision = revision;
            Arrays.fill(modifiedCounts, 0);
            for (Setting setting : SpectraSettings.SETTINGS) if (setting.modified()) modifiedCounts[setting.category.ordinal()]++;
            if (modifiedOnly || (!filtering() && hiddenMask() != hiddenMask)) rebuildPending = true;
        }
        // Not under a drag or an edit: the rebuild waits for it to end.
        if (rebuildPending && dragSetting == null && editing == null) {
            rebuildPending = false;
            rebuild();
        }
    }

    // The current category's hidden entries (Entry.hidden), a bit each.
    private long hiddenMask() {
        long mask = 0;
        int bit = 0;
        for (Entry entry : SpectraSettings.ENTRIES) {
            if (entry.category != category) continue;
            if (bit < Long.SIZE && entry.hidden()) mask |= 1L << bit;
            bit++;
        }
        return mask;
    }

    private void refreshDynamic() {
        int index = SpectraSettings.RAY_RECONSTRUCTION.index();
        String rr = "RR · " + SpectraSettings.RAY_RECONSTRUCTION.labels[index];
        String output = outputChip();
        boolean hdr = RendererClient.hdrOutputActive();
        String outputShort = hdr ? "HDR10" : "SDR";
        int fps = minecraft.getFps();
        boolean boost = SpectraSettings.BOOST.on();
        String boostStatus = SpectraSettings.boostStatus();
        // Left out where it does nothing (Setting.inert).
        String boostChip = SpectraSettings.BOOST.inert() ? null : boost ? "Boost" : "Boost off";
        boolean changed = !rr.equals(chipFull[1]) || !output.equals(chipFull[0]) || fps != chipFps
            || !Objects.equals(boostChip, chipFull[BOOST_CHIP]);
        if (changed) {
            chipFull[0] = output;
            chipShort[0] = outputShort;
            chipFull[1] = rr;
            chipShort[1] = "RR " + RR_SHORT[index];
            chipFull[BOOST_CHIP] = chipShort[BOOST_CHIP] = boostChip;
            chipFps = fps;
            chipFull[3] = fps + " fps";
            chipShort[3] = chipFull[3];
            chipColor[0] = hdr ? ACCENT : output.startsWith("SDR ·") ? DANGER : TEXT_2;
            chipTip[1] = "DLSS Ray Reconstruction: " + SpectraSettings.RAY_RECONSTRUCTION.labels[index]
                + (index == 0 ? "" : " · " + SpectraSettings.RAY_RECONSTRUCTION.details[index]);
            chipTip[3] = "Frames per second, as Minecraft counts them";
            layoutChips();
        }
        chipColor[BOOST_CHIP] = !boost ? TEXT_3 : boostStatus.startsWith("Boosting") ? ACCENT : TEXT_2;
        chipTip[BOOST_CHIP] = "Spectra Boost: " + boostStatus + ". Click to turn it " + (boost ? "off." : "on.");
        String active = SpectraSettings.activeOutputText();
        if (!active.equals(chipTipFor)) {
            chipTipFor = active;
            chipTip[0] = "Active output: " + active;
        }
        for (Item item : items) if (item.entry instanceof Readout readout) item.shown = readout.text();
    }

    private String outputChip() {
        if (RendererClient.hdrOutputActive()) {
            float peak = SpectraSettings.activePeak(SpectraSettings.measuredNits());
            return peak > 0 ? "HDR10 · " + Math.round(peak * 203.0) + " nits" : "HDR10";
        }
        if (!SpectraSettings.hdrRequested()) return "SDR";
        String reason = RendererClient.hdrFailureReason();
        if (reason != null && !reason.isEmpty()) return "SDR · HDR10 failed";
        return FlipGpuSurface.hdrAvailable() ? "HDR10 …" : "SDR · HDR10 unavailable";
    }

    // ------------------------------------------------------------ drawing

    @Override
    public void extractBackground(GuiGraphicsExtractor graphics) {
        try {
            if (minecraft.level == null) {
                super.extractBackground(graphics);
                return;
            }
            // In a world the image stays visible and unblurred.
            minecraft.gui.hud.extractDeferredSubtitles();
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra background failed");
        }
    }

    @Override
    public void extractRenderState(GuiGraphicsExtractor graphics) {
        try {
            // A drag sends what it changed once per frame, however many
            // drag events the frame had.
            SpectraSettings.flush();
            pollHeldKeys();
            hitCount = 0;
            if (peekKey != -1) return;
            graphics.pose().pushMatrix();
            graphics.pose().scale(ui, ui);
            try {
                frame(graphics, (int) Math.floor(graphics.mouseX() / ui), (int) Math.floor(graphics.mouseY() / ui));
            } finally {
                graphics.pose().popMatrix();
            }
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra drawing failed");
        }
    }

    private void pollHeldKeys() {
        if (peekKey != -1 && !InputConstants.isKeyDown(peekKey)) peekKey = -1;
        if (abKey != -1 && !InputConstants.isKeyDown(abKey)) endAb();
    }

    private void frame(GuiGraphicsExtractor g, int mx, int my) {
        long now = System.nanoTime();
        double dt = lastFrameNanos == 0 ? 0 : Math.min(0.1, (now - lastFrameNanos) / 1e9);
        lastFrameNanos = now;
        frameMillis = System.currentTimeMillis();
        if (Math.abs(scrollTarget - scroll) < 0.5) scroll = scrollTarget;
        else scroll += (scrollTarget - scroll) * Math.min(1, dt * 18);
        syncRevision();
        if (SpectraSettings.refusals() != seenRefusals) {
            seenRefusals = SpectraSettings.refusals();
            status(SpectraSettings.refusalText() + " · kept the last accepted values", WARN);
        }
        boolean overPopup = presetsOpen && inside(mx, my, popX0, popY0, popX1, popY1)
            || dropFor != null && inside(mx, my, dropX0, dropY0, dropX1, dropY1);
        int mouseLayer = promptOpen ? MODAL : overPopup ? POPUP : BASE;
        boolean hover = mouseLayer == BASE && dropFor == null;
        drawHeader(g, mx, my, hover);
        drawContent(g, mx, my, hover);
        drawFooter(g, mx, my, hover);
        if (presetsOpen) {
            g.nextStratum();
            drawPresets(g, mx, my, mouseLayer == POPUP);
        }
        if (dropFor != null) {
            g.nextStratum();
            drawDrop(g, mx, my, mouseLayer == POPUP);
        }
        if (promptOpen) {
            g.nextStratum();
            drawPrompt(g, mx, my);
        }
        if (SpectraSettings.reference()) {
            g.nextStratum();
            drawAbPill(g);
        }
        if (dragSetting != null) g.requestCursor(CursorTypes.RESIZE_EW);
        tooltip(g, mx, my, mouseLayer);
    }

    private void drawHeader(GuiGraphicsExtractor g, int mx, int my, boolean hover) {
        g.fill(panelX0 + 3, headerY0 + 3, panelX1 + 3, footerY1 + 3, 0x38050910);
        panel(g, panelX0, headerY0, panelX1, footerY1, PANEL, EDGE);
        g.fill(panelX0 + 1, headerY0 + 1, panelX1 - 1, headerY1, BAR);
        int cy = searchY0 + 8;
        // Three stepped rays, drawn on the same pixel grid as the navigation.
        for (int i = 0; i < 3; i++) {
            int color = i == 0 ? 0xFF6EABFF : i == 1 ? 0xFF53D9DF : ACCENT;
            int x = panelX0 + 9 + i * 5;
            for (int j = 0; j < 4; j++) {
                int y = cy - 6 + j * 3;
                g.fill(x + 3 - j, y, x + 7 - j, y + 3, color);
            }
        }
        g.pose().pushMatrix();
        g.pose().translate(panelX0 + 31, cy - (compact ? 3 : 5));
        if (!compact) g.pose().scale(4 / 3f, 4 / 3f);
        g.text(font, TITLE, 0, 0, WHITE, false);
        g.pose().popMatrix();
        int chipY = stackedHeader ? headerY1 - 9 : cy;
        for (int i = 0; i < CHIPS; i++) {
            if (chipShown[i] == null) continue;
            if (i > 0) g.fill(chipX0[i] - 2, chipY - 4, chipX0[i] - 1, chipY + 4, EDGE);
            g.text(font, chipShown[i], chipX0[i] + 5, chipY - 3, chipColor[i], false);
            addHit(BASE, chipX0[i], chipY - 8, chipX1[i], chipY + 8, i == BOOST_CHIP ? A_BOOST : A_NONE, i, chipTip[i]);
        }

        boolean overPill = hover && inside(mx, my, pillX0, searchY0, pillX1, searchY1);
        small(g, pillX0, searchY0, pillX1, searchY1, modifiedOnly ? SELECTED : overPill ? TRACK : BUTTON,
            modifiedOnly ? ACCENT_LINE : 0);
        diamond(g, pillX0 + 7, cy, ACCENT);
        g.text(font, "Modified", pillX0 + 14, cy - 3, modifiedOnly ? ACCENT : TEXT, false);
        addHit(BASE, pillX0, searchY0, pillX1, searchY1, A_MODIFIED, 0,
            modifiedOnly ? "Show all settings" : "Show only settings that differ from their defaults");
        if (overPill) g.requestCursor(CursorTypes.POINTING_HAND);

        boolean focused = search.isFocused();
        boolean overSearch = hover && inside(mx, my, searchX0, searchY0, searchX1, searchY1);
        small(g, searchX0, searchY0, searchX1, searchY1, FIELD, focused ? ACCENT_LINE : overSearch ? EDGE_HI : EDGE);
        icon(g, SEARCH_ICON, searchX0 + 4, cy - 4, focused ? ACCENT : TEXT_3);
        if (search.getValue().isEmpty() && !focused) {
            g.text(font, "Search", searchX0 + 17, cy - 3, TEXT_2, false);
            if (searchX1 - searchX0 >= 96) g.text(font, "Ctrl+F", searchX1 - font.width("Ctrl+F") - 6, cy - 3, TEXT_3, false);
        }
        search.extractRenderState(g);
        if (!search.getValue().isEmpty()) {
            int cx = searchX1 - 9;
            boolean over = overSearch && mx >= cx - 2;
            g.text(font, "×", cx, cy - 3, over ? WHITE : TEXT_3, false);
            addHit(BASE, cx - 2, searchY0, searchX1, searchY1, A_CLEAR_SEARCH, 0, "Clear the search");
            if (over) g.requestCursor(CursorTypes.POINTING_HAND);
        }
        if (overSearch && (search.getValue().isEmpty() || mx < searchX1 - 11)) g.requestCursor(CursorTypes.IBEAM);
    }

    private static void diamond(GuiGraphicsExtractor g, int x, int y, int color) {
        g.fill(x - 2, y, x + 3, y + 1, color);
        g.fill(x - 1, y - 1, x + 2, y + 2, color);
        g.fill(x, y - 2, x + 1, y + 3, color);
    }

    // Nine-pixel glyphs. Each row is a bit mask, emitted as horizontal runs.
    private static final int[] RESET_ICON = {0, 156, 226, 194, 241, 1, 66, 60, 0};
    private static final int[] SEARCH_ICON = {124, 130, 130, 130, 130, 124, 6, 3, 1};
    private static final int[][] TAB_ICONS = {
        {16, 108, 387, 365, 273, 273, 403, 124, 16},  // graphics
        {0, 511, 257, 257, 257, 257, 511, 16, 124},  // display
        {511, 257, 321, 261, 267, 337, 417, 257, 511},  // picture
        {0, 56, 198, 273, 313, 273, 198, 56, 0},  // eye
        {0, 6, 6, 32, 84, 138, 261, 257, 511},  // world
        {56, 68, 130, 130, 68, 40, 56, 0, 56},  // lights
    };

    private static void icon(GuiGraphicsExtractor g, int[] rows, int x, int y, int color) {
        for (int i = 0; i < rows.length; i++) {
            int bits = rows[i];
            while (bits != 0) {
                int start = Integer.numberOfTrailingZeros(bits);
                int end = start + Integer.numberOfTrailingZeros(~(bits >> start));
                g.fill(x + 9 - end, y + i, x + 9 - start, y + i + 1, color);
                bits &= -1 << end;
            }
        }
    }

    private void caption(GuiGraphicsExtractor g, String text, int x, int cy, int color) {
        g.pose().pushMatrix();
        g.pose().translate(x, cy - Math.round(3 * captionScale));
        g.pose().scale(captionScale, captionScale);
        g.text(font, text, 0, 0, color, false);
        g.pose().popMatrix();
    }

    private void drawTabs(GuiGraphicsExtractor g, int mx, int my, boolean hover) {
        boolean filter = filtering();
        int cy = (tabsY0 + tabsY1) / 2;
        g.fill(listX0, tabsY0, listX1, tabsY1, FIELD);
        g.fill(listX0, tabsY1, listX1, tabsY1 + 1, HAIRLINE);
        for (int i = 0; i < TABS.length; i++) {
            Category c = TABS[i];
            int x0 = tabX[i], x1 = tabX[i + 1], w = x1 - x0;
            boolean selected = !filter && c == category;
            boolean over = hover && inside(mx, my, x0, tabsY0, x1, tabsY1);
            if (selected || over) g.fill(x0, tabsY0, x1, tabsY1, selected ? SELECTED : BUTTON);
            if (selected) g.fill(x0, tabsY1 - 2, x1, tabsY1, ACCENT);
            if (keyboardFocus && area == Area.TABS && c == category && !textFocused()) outline(g, x0, tabsY0, x1, tabsY1, ACCENT_LINE);
            int count = filter ? matchCounts[c.ordinal()] : modifiedCounts[c.ordinal()];
            String badge = count > 0 ? COUNTS[Math.min(count, COUNTS.length - 1)] : null;
            int badgeW = badge == null ? 0 : Math.round(font.width(badge) * captionScale) + (w >= 67 ? 8 : 5);
            int iconW = w >= 74 && font.width(c.label) + badgeW + 18 <= w ? 15 : 0;
            String name = font.width(c.label) + badgeW + 3 > w && c == Category.GRAPHICS ? "Gfx" : c.label;
            String label = ellipsize(name, w - 3 - iconW - badgeW);
            int x = (x0 + x1 - font.width(label) - iconW - badgeW) / 2;
            if (iconW > 0) icon(g, TAB_ICONS[i], x, cy - 4, selected ? ACCENT : over ? WHITE : TEXT_2);
            x += iconW;
            g.text(font, label, x, cy - 3, selected ? ACCENT : over ? WHITE : TEXT_2, false);
            if (badge != null) {
                int left = x + font.width(label) + (w >= 67 ? 4 : 2);
                int right = x + font.width(label) + badgeW;
                int bh = captionScale == 1 ? 5 : 4;
                small(g, left, cy - bh, right, cy + bh + 1, selected ? ACCENT_BG : BUTTON, 0);
                caption(g, badge, left + (w >= 67 ? 2 : 1), cy, selected ? WHITE : TEXT_2);
            }
            String tip = over ? c.subtitle + "\n" + count + (filter ? " found" : " modified") : c.subtitle;
            addHit(BASE, x0, tabsY0, x1, tabsY1, A_TAB, c.ordinal(), tip);
            if (over) g.requestCursor(CursorTypes.POINTING_HAND);
        }
    }

    private void drawContent(GuiGraphicsExtractor g, int mx, int my, boolean hover) {
        drawTabs(g, mx, my, hover);
        boolean inList = hover && inside(mx, my, listX0, listY0, listX1 - 6, listY1);
        int hovered = inList && dragSetting == null && !scrollbarDrag ? itemAt(my) : -1;
        int base = listY0 - (int) Math.round(scroll);
        g.enableScissor(listX0, listY0, listX1, listY1);
        clipY0 = listY0;
        clipY1 = listY1;
        try {
            for (int i = 0; i < items.size(); i++) {
                Item item = items.get(i);
                int top = base + item.y;
                if (top + item.h <= listY0 || top >= listY1) continue;
                boolean over = i == hovered;
                switch (item.kind) {
                    case GROUP -> drawGroup(g, item, top, over);
                    case SECTION -> drawSection(g, item, i, top, mx, my, over);
                    case MORE -> drawMore(g, item, i, top, over);
                    case ROW -> drawRow(g, item, i, top, mx, my, over);
                    case EMPTY -> drawEmpty(g, top);
                }
            }
            if (editing != null && editingItem != null) drawEditor(g, base + editingItem.y, mx, my);
        } finally {
            clipY0 = Integer.MIN_VALUE;
            clipY1 = Integer.MAX_VALUE;
            g.disableScissor();
        }
        if (scroll > 0.5) g.fillGradient(listX0 + 1, listY0, listX1 - 1, listY0 + 8, 0xB00C0F13, 0x000C0F13);
        if (scroll < maxScroll() - 0.5) g.fillGradient(listX0 + 1, listY1 - 8, listX1 - 1, listY1, 0x000C0F13, 0xB00C0F13);
        int max = maxScroll();
        if (max > 0) {
            int tx0 = listX1 - 5, tx1 = listX1 - 2, ty0 = listY0 + 2, ty1 = listY1 - 2, trackH = ty1 - ty0;
            int thumbH = Math.max(16, trackH * (listY1 - listY0) / Math.max(1, contentHeight));
            int thumbY = ty0 + (int) Math.round((trackH - thumbH) * (scroll / max));
            boolean overBar = hover && inside(mx, my, tx0 - 3, ty0, listX1, ty1);
            g.fill(tx0, ty0, tx1, ty1, 0x10FFFFFF);
            g.fill(tx0, thumbY, tx1, thumbY + thumbH, scrollbarDrag || overBar ? 0xAAFFFFFF : 0x55FFFFFF);
        }
    }

    private boolean rowFocused(int index) {
        return keyboardFocus && area == Area.LIST && focusIndex == index && !textFocused();
    }

    private void drawGroup(GuiGraphicsExtractor g, Item item, int top, boolean over) {
        g.fill(listX0 + 5, top, listX1 - 8, top + item.h, over ? SELECTED : BUTTON);
        String label = item.category.label;
        int count = matchCounts[item.category.ordinal()];
        g.text(font, label, inner0, top + 5, over ? ACCENT : TEXT, false);
        String open = "Open page  ›";
        String number = COUNTS[Math.min(count, COUNTS.length - 1)];
        g.text(font, number, inner0 + font.width(label) + 7, top + 5, TEXT_2, false);
        if (over) g.text(font, open, colValue1 - font.width(open), top + 5, ACCENT, false);
        addHit(BASE, inner0, top, inner1, top + item.h, A_GROUP, item.category.ordinal(), GROUP_TIP);
        if (over) g.requestCursor(CursorTypes.POINTING_HAND);
    }

    // A section heading, with its switch when it has one and, on hover or
    // focus, a Reset for the section's changed settings.
    private void drawSection(GuiGraphicsExtractor g, Item item, int index, int top, int mx, int my, boolean over) {
        Toggle master = (Toggle) item.entry;
        int h = item.h, ty = top + (h - 7) / 2;
        boolean focused = rowFocused(index);
        if (master != null && over) g.fill(listX0 + 4, top, listX1 - 7, top + h, HOVER);
        if (focused) outline(g, listX0 + 3, top, listX1 - 7, top + h, ACCENT_LINE);
        boolean dim = master != null && (master.inert() || master.locked());
        g.pose().pushMatrix();
        g.pose().translate(inner0, top + h / 2 - Math.round(3 * captionScale));
        g.pose().scale(captionScale, captionScale);
        g.text(font, item.heading, 0, 0, dim ? TEXT_3 : master != null && over ? WHITE : TEXT_2, false);
        g.pose().popMatrix();
        int end = master == null ? inner1 : colValue1 - 24;
        int changed = over || focused ? changedIn(item.category, item.section) : 0;
        int resetX0 = changed > 0 ? end - font.width("Reset") - 10 : end;
        int ruleX = inner0 + Math.round(font.width(item.heading) * captionScale) + 7;
        if (ruleX < resetX0 - 4) g.fill(ruleX, top + h / 2, resetX0 - 4, top + h / 2 + 1, EDGE);
        if (master != null) {
            if (dim) small(g, ruleX - 5, ty + 2, ruleX - 1, ty + 6, WARN, 0);
            if (master.modified()) diamond(g, inner0 - 6, top + h / 2, dim ? ACCENT_DIM : ACCENT);
            drawToggle(g, master, top, ty, mx, top + h / 2, over, dim);
            addHit(BASE, listX0 + 3, top, listX1 - 7, top + h, A_SECTION, index, null);
            if (over && !master.locked()) g.requestCursor(CursorTypes.POINTING_HAND);
        }
        if (changed > 0) {
            button(g, BASE, resetX0, top + 2, end, top + h - 2, "Reset", A_RESET_SECTION, index,
                "Every " + item.section + " setting back to its default: " + changed + " changed (undoable)", true, TEXT,
                mx, my, true);
        }
    }

    // How many settings of a page's section differ from their defaults.
    private static int changedIn(Category category, String section) {
        int count = 0;
        for (Setting setting : SpectraSettings.SETTINGS) {
            if (setting.category == category && section.equals(setting.section) && setting.modified()) count++;
        }
        return count;
    }

    private static void chevron(GuiGraphicsExtractor g, int x, int y, boolean up, int color) {
        for (int i = 0; i < 4; i++) {
            int iy = y + (up ? 1 - i : i - 2);
            g.fill(x - 3 + i, iy, x - 2 + i, iy + 2, color);
            if (i < 3) g.fill(x + 3 - i, iy, x + 4 - i, iy + 2, color);
        }
    }

    // Show the number of advanced settings and any edits hidden behind the disclosure.
    private void drawMore(GuiGraphicsExtractor g, Item item, int index, int top, boolean over) {
        boolean open = SpectraSettings.sectionOpen(item.category, item.section);
        boolean focused = rowFocused(index);
        int ty = top + (item.h - 7) / 2;
        if (over) g.fill(listX0 + 3, top, listX1 - 7, top + item.h, HOVER);
        if (focused) outline(g, listX0 + 3, top, listX1 - 7, top + item.h, ACCENT_LINE);
        int colour = over || focused ? ACCENT : TEXT_2;
        String label = (open ? "Show less" : "More settings") + "  (" + item.more.size() + ")";
        g.text(font, label, inner0 + 11, ty, colour, false);
        chevron(g, inner0 + 4, ty + 3, open, colour);
        int modified = open ? 0 : modifiedIn(item.more);
        if (modified > 0) {
            String count = COUNTS[Math.min(modified, COUNTS.length - 1)];
            int x = inner1 - font.width(count + " modified");
            g.text(font, count, x, ty, ACCENT, false);
            g.text(font, " modified", x + font.width(count), ty, TEXT_3, false);
        }
        addHit(BASE, listX0 + 3, top, listX1 - 7, top + item.h, A_MORE, index,
            open ? "Hide the settings rarely changed" : "Show the settings rarely changed");
        if (over) g.requestCursor(CursorTypes.POINTING_HAND);
    }

    // How many of a More row's settings differ from their defaults.
    private static int modifiedIn(List<Entry> entries) {
        int count = 0;
        for (Entry entry : entries) if (entry instanceof Setting setting && setting.modified()) count++;
        return count;
    }

    private void toggleMore(int index) {
        if (index < 0 || index >= items.size()) return;
        Item item = items.get(index);
        if (item.kind != Kind.MORE) return;
        SpectraSettings.toggleSection(item.category, item.section);
        rebuild();
    }

    // A section heading's switch.
    private void toggleHeading(int index) {
        if (index < 0 || index >= items.size()) return;
        Item item = items.get(index);
        if (item.kind != Kind.SECTION || !(item.entry instanceof Toggle master)) return;
        if (master.locked()) {
            status(master.lockedReason, WARN);
            return;
        }
        change(master, master.on() ? 0 : 1, null);
    }

    private void drawEmpty(GuiGraphicsExtractor g, int top) {
        String first = modifiedOnly && terms.length == 0 ? "Every setting is at its default"
            : "No settings match “" + search.getValue().strip() + "”";
        String second = modifiedOnly ? "Click Modified to show everything" : "Esc in the search box clears it";
        first = ellipsize(first, inner1 - inner0);
        g.text(font, first, (inner0 + inner1 - font.width(first)) / 2, top + 10, TEXT_2, false);
        g.text(font, second, (inner0 + inner1 - font.width(second)) / 2, top + 22, TEXT_3, false);
    }

    private void drawRow(GuiGraphicsExtractor g, Item item, int index, int top, int mx, int my, boolean over) {
        Entry entry = item.entry;
        int bottom = top + rowH;
        boolean focused = rowFocused(index);
        // Respond immediately on entry. Fade only the wash as the pointer leaves.
        boolean active = over || dragSetting == entry || dropFor == entry;
        if (active) item.lastHover = frameMillis;
        long age = frameMillis - item.lastHover;
        if (age >= 0 && age < 100) {
            int alpha = (HOVER >>> 24) * (100 - (int) age) / 100;
            g.fill(listX0 + 3, top, listX1 - 7, bottom, alpha << 24 | (HOVER & 0xFFFFFF));
        }
        if (active) {
            int color = entry instanceof Setting s && (s.inert() || s.locked()) ? WARN : ACCENT;
            g.fill(listX1 - 8, top + 2, listX1 - 6, bottom - 2, color);
        }
        if (focused) outline(g, listX0 + 3, top, listX1 - 7, bottom, ACCENT_LINE);
        int ty = top + (rowH - 7) / 2;
        if (entry instanceof Setting setting) {
            boolean locked = setting.locked(), dim = locked || setting.inert();
            if (setting.modified()) diamond(g, inner0 - 7, top + rowH / 2, dim ? ACCENT_DIM : ACCENT);
            drawLabel(g, item, ty, dim ? TEXT_3 : over ? WHITE : TEXT);
            // An idle row says why on hover.
            if (dim) {
                int dot = colLabel0 + font.width(item.label) + 3;
                small(g, dot, ty + 2, dot + 4, ty + 6, WARN, 0);
            }
            if (setting instanceof Slider slider) drawSlider(g, item, slider, top, ty, mx, my, over, dim, focused);
            else if (setting instanceof Toggle toggle) drawToggle(g, toggle, top, ty, mx, top + rowH / 2, over, dim);
            else if (setting instanceof Choice choice) drawChoice(g, choice, top, ty, mx, my, over, dim);
            if (setting.modified() && !locked && (over || focused)) {
                boolean overReset = over && mx >= colReset0 - 2 && mx < colReset1 + 2;
                icon(g, RESET_ICON, colReset0, ty - 1, overReset ? ACCENT : TEXT_2);
                if (overReset) g.requestCursor(CursorTypes.POINTING_HAND);
            }
            if (setting.refusal != null && frameMillis < setting.refusalUntil) drawRefusal(g, setting.refusal, top, ty);
        } else if (entry instanceof Readout readout) {
            drawLabel(g, item, ty, TEXT_2);
            int right = colValue1;
            if (readout.action != null) {
                int w = font.width(readout.button) + 12;
                button(g, BASE, right - w, top + 3, right, bottom - 3, readout.button, A_ROW, index, null, true,
                    TEXT, mx, my, over);
                right -= w + 6;
            }
            String text = ellipsize(item.shown, right - colCtrl0);
            g.text(font, text, right - font.width(text), ty, TEXT_2, false);
        }
    }

    private void drawLabel(GuiGraphicsExtractor g, Item item, int ty, int color) {
        if (item.matchFrom >= 0 && item.matchTo <= item.entry.label.length()) {
            int from = font.width(item.entry.label.substring(0, item.matchFrom));
            int to = font.width(item.entry.label.substring(0, item.matchTo));
            int limit = font.width(item.label);
            if (from < limit) g.fill(colLabel0 + from - 1, ty - 1, colLabel0 + Math.min(to, limit) + 1, ty + 8, ACCENT_BG);
        }
        g.text(font, item.label, colLabel0, ty, color, false);
    }

    private void drawSlider(GuiGraphicsExtractor g, Item item, Slider slider, int top, int ty,
                            int mx, int my, boolean over, boolean dim, boolean focused) {
        int x0 = colCtrl0 + 3, x1 = trackEnd(slider), cy = top + rowH / 2;
        boolean overTrack = over && mx >= colCtrl0 && mx < x1 + 3;
        boolean active = !dim && (overTrack || dragSetting == slider || focused);
        // A swatch's colours stand in for the track and its fill.
        boolean painted = slider.swatch != null && drawSwatch(g, slider, x0, x1, cy, dim);
        if (!painted && slider.zeroLabel != null) {
            int detent = x0 + (int) Math.round(Slider.DETENT * (x1 - x0));
            g.fill(x0, cy - 1, detent - 1, cy + 1, TRACK_DIM);
            g.fill(detent + 1, cy - 1, x1, cy + 1, TRACK);
        } else if (!painted) {
            g.fill(x0, cy - 1, x1, cy + 1, TRACK);
        }
        int px = x0 + (int) Math.round(slider.position(slider.value) * (x1 - x0));
        int dx = x0 + (int) Math.round(slider.defaultPosition() * (x1 - x0));
        if (!painted && px > x0) {
            int color = dim ? DIM_FILL : active ? ACCENT : slider.modified() ? ACCENT_DIM : TEXT_3;
            g.fill(x0, cy - 1, px, cy + 1, color);
        }
        if (over || focused || dragSetting == slider) g.fill(dx, cy - 3, dx + 1, cy + 3, TEXT_2);
        int kh = active ? 5 : 4, knob = dim ? TEXT_3 : active ? WHITE : slider.modified() ? ACCENT : KNOB;
        small(g, px - 3, cy - kh, px + 3, cy + kh, knob, 0);
        if (overTrack && !dim && dragSetting == null) g.requestCursor(CursorTypes.RESIZE_EW);
        if (slider.picks != null) {
            int bx0 = x1 + 5, bx1 = colCtrl1;
            boolean overPicks = over && !dim && mx >= bx0 && mx < bx1;
            small(g, bx0, top + 2, bx1, top + rowH - 2, overPicks ? TRACK : BUTTON, 0);
            chevron(g, (bx0 + bx1) / 2, cy, false, overPicks ? WHITE : TEXT_2);
            addHit(BASE, bx0, top + 2, bx1, top + rowH - 2, dim ? A_NONE : A_PICKS, items.indexOf(item),
                "Typical scenes' exposures");
            if (overPicks) g.requestCursor(CursorTypes.POINTING_HAND);
        }
        if (editing == slider) return;
        String text = valueText(item, slider);
        int vx = colValue1 - font.width(text) - 5;
        boolean overValue = over && mx >= colValue0 && mx < colValue1 && !slider.locked();
        small(g, colValue0, top + 2, colValue1 - 1, top + rowH - 2, overValue ? BUTTON : FIELD, overValue ? EDGE_HI : 0);
        int color = overValue ? WHITE : dim ? TEXT_3 : slider.modified() ? ACCENT : TEXT;
        if (vx < colValue0 + 2) {
            text = ellipsize(text, colValue1 - colValue0 - 7);
            vx = colValue1 - font.width(text) - 5;
        }
        g.text(font, text, vx, ty, color, false);
        if (overValue) {
            g.requestCursor(CursorTypes.IBEAM);
        }
    }

    // Where a slider's track ends: short of its picks' button when it has one.
    private int trackEnd(Slider slider) {
        return colCtrl1 - 3 - (slider.picks != null ? 16 : 0);
    }

    // A slider's track painted with the colour it gives along it, in strips;
    // dimmed while it has no effect. False when the colours are unknown.
    private boolean drawSwatch(GuiGraphicsExtractor g, Slider slider, int x0, int x1, int cy, boolean dim) {
        int strips = Math.max(1, (x1 - x0) / 3);
        for (int i = 0; i < strips; i++) {
            int argb = slider.swatch.applyAsInt(slider.fromPosition((i + 0.5) / strips));
            if (argb == 0) return false;
            int sx0 = x0 + (x1 - x0) * i / strips, sx1 = x0 + (x1 - x0) * (i + 1) / strips;
            g.fill(sx0, cy - 1, sx1, cy + 2, dim ? (argb & 0x00FFFFFF) | 0x50000000 : argb);
        }
        return true;
    }

    private void drawToggle(GuiGraphicsExtractor g, Toggle toggle, int top, int ty, int mx, int cy, boolean over, boolean dim) {
        int sx1 = colValue1, sx0 = sx1 - 18, sy0 = cy - 5, sy1 = sy0 + 10;
        boolean on = toggle.on();
        boolean overSwitch = over && mx >= colLabel0 && mx < colValue1 && !toggle.locked();
        small(g, sx0, sy0, sx1, sy1, on ? (dim ? SELECTED : ACCENT_DIM) : TRACK, overSwitch ? WHITE : 0);
        int kx0 = on ? sx1 - 8 : sx0 + 2;
        small(g, kx0, sy0 + 2, kx0 + 6, sy1 - 2, dim ? TEXT_3 : on ? INK : KNOB, 0);
        if (overSwitch) g.requestCursor(CursorTypes.POINTING_HAND);
    }

    private void drawChoice(GuiGraphicsExtractor g, Choice choice, int top, int ty, int mx, int my, boolean over, boolean dim) {
        drawSegments(g, segments(choice), choice.labels, choice.index(), top, ty, mx, over, dim, choice.locked());
    }

    // A segmented control, or a box showing `selected` (none: −1) that opens
    // the choices' list when they are more than four or do not fit.
    private void drawSegments(GuiGraphicsExtractor g, Segments segments, String[] labels, int selected, int top, int ty,
                              int mx, boolean over, boolean dim, boolean locked) {
        int y0 = top + 2, y1 = top + rowH - 2;
        if (segments != null) {
            int[] edges = segments.edges();
            for (int i = 0; i < labels.length; i++) {
                int x0 = edges[i], x1 = edges[i + 1];
                boolean overSegment = over && !locked && mx >= x0 && mx < x1;
                boolean current = i == selected;
                int fill = current ? (dim ? TRACK : overSegment ? 0xFF356459 : 0xFF284A44)
                    : overSegment ? TRACK : dim ? 0xFF1C242B : 0xFF222C35;
                small(g, x0, y0, x1 - 1, y1, fill, 0);
                String label = segments.labels()[i];
                int color = current ? (dim ? TEXT_2 : ACCENT) : dim ? TEXT_3 : overSegment ? WHITE : TEXT_2;
                g.text(font, label, (x0 + x1 - font.width(label)) / 2, ty, color, false);
                if (overSegment) g.requestCursor(CursorTypes.POINTING_HAND);
            }
        } else {
            int x0 = colCtrl0, x1 = colValue1;
            boolean overControl = over && !locked && mx >= x0 && mx < x1;
            small(g, x0, y0, x1 - 1, y1, overControl ? TRACK : BUTTON, 0);
            String label = ellipsize(selected >= 0 ? labels[selected] : "—", x1 - x0 - 24);
            g.text(font, label, x0 + 6, ty, dim ? TEXT_3 : TEXT, false);
            chevron(g, x1 - 10, top + rowH / 2, false, overControl ? WHITE : TEXT_2);
            if (overControl) g.requestCursor(CursorTypes.POINTING_HAND);
        }
    }

    // The renderer refused this row's last value: a short warning over the
    // control while the refusal is fresh.
    private void drawRefusal(GuiGraphicsExtractor g, String text, int top, int ty) {
        int x1 = colValue1, x0 = Math.max(colCtrl0, x1 - font.width(text) - 12);
        small(g, x0, top + 2, x1, top + rowH - 2, RAISED, WARN);
        g.text(font, ellipsize(text, x1 - x0 - 12), x0 + 6, ty, WARN, false);
    }

    private void drawEditor(GuiGraphicsExtractor g, int top, int mx, int my) {
        int x0 = Math.min(colValue0, colValue1 - 64) - 4, x1 = colValue1 + 2;
        int y0 = top + 2, y1 = top + rowH - 2;
        small(g, x0, y0, x1, y1, 0xE0000000, ACCENT_LINE);
        valueEditor.setX(x0 + 4);
        valueEditor.setY(top + (rowH - 7) / 2);
        valueEditor.setWidth(x1 - x0 - 6);
        valueEditor.extractRenderState(g);
    }

    private void drawFooter(GuiGraphicsExtractor g, int mx, int my, boolean hover) {
        g.fill(panelX0 + 1, footerY0, panelX1 - 1, footerY1 - 1, BAR);
        g.fill(panelX0 + 1, footerY0, panelX1 - 1, footerY0 + 1, EDGE);
        syncUndoTip();
        if (resetTipFor != category) {
            resetTipFor = category;
            resetTip = "Every " + category.label + " setting back to its default (undoable)";
        }
        footerLabel[0] = presetsOpen ? footerLabel[0].replace('▴', '▾') : footerLabel[0].replace('▾', '▴');
        for (int i = 0; i < FOOTER_ACTIONS.length; i++) {
            String tip = i == 1 ? undoTip : FOOTER_ACTIONS[i] == A_RESET_CATEGORY ? resetTip : FOOTER_TIPS[i];
            if (FOOTER_ACTIONS[i] == A_DONE) {
                boolean over = hover && inside(mx, my, footerX0[i], footerBtnY0, footerX1[i], footerBtnY1);
                small(g, footerX0[i], footerBtnY0, footerX1[i], footerBtnY1, over ? WHITE : ACCENT, 0);
                String label = footerLabel[i];
                g.text(font, label, (footerX0[i] + footerX1[i] - font.width(label)) / 2,
                    footerBtnY0 + (footerBtnY1 - footerBtnY0 - 7) / 2, INK, false);
                addHit(BASE, footerX0[i], footerBtnY0, footerX1[i], footerBtnY1, A_DONE, 0, tip);
                if (over) g.requestCursor(CursorTypes.POINTING_HAND);
            } else {
                boolean enabled = i != 1 || history.canUndo();
                boolean lit = (i == 0 && presetsOpen) || (FOOTER_ACTIONS[i] == A_MENU && category == Category.INTERFACE);
                button(g, BASE, footerX0[i], footerBtnY0, footerX1[i], footerBtnY1, footerLabel[i], FOOTER_ACTIONS[i], 0, tip,
                    enabled, lit ? ACCENT : TEXT, mx, my, hover);
            }
        }
        // Long feedback can use the full width without covering the controls.
        int x0 = footerX1[3] + 8, x1 = footerX0[4] - 8;
        if (frameMillis < statusUntil && !status.isEmpty()) {
            int y = (footerY0 + footerY1) / 2 - 3;
            if (font.width(status) > x1 - x0) {
                x0 = inner0;
                x1 = inner1;
                y = footerY1 + 20 <= vh ? footerY1 + 8 : footerY0 - 12;
                small(g, x0 - 6, y - 5, x1 + 6, y + 12, RAISED, EDGE);
            }
            g.text(font, ellipsize(status, x1 - x0), x0, y, statusColor, false);
        } else {
            String hint = "Hold H to peek   ·   B to compare";
            int w = Math.round(font.width(hint) * captionScale);
            if (w <= x1 - x0) caption(g, hint, (x0 + x1 - w) / 2, (footerY0 + footerY1) / 2, TEXT_2);
        }
    }

    private void syncUndoTip() {
        String label = history.undoLabel();
        if (label == undoTipFor && undoTip != null) return;
        undoTipFor = label;
        undoTip = label == null ? "Nothing to undo · Ctrl+Y redoes" : "Undo " + label + " (Ctrl+Z) · Ctrl+Y redoes";
    }

    private void drawPresets(GuiGraphicsExtractor g, int mx, int my, boolean hover) {
        layoutPopup();
        g.fill(popX0 + 3, popY0 + 3, popX1 + 3, popY1 + 3, 0x60050910);
        panel(g, popX0, popY0, popX1, popY1, RAISED, EDGE_HI);
        int x0 = popX0 + 7, x1 = popX1 - 7, y = popY0 + 5;
        g.text(font, "Presets", x0, y + 1, ACCENT, false);
        String folder = ellipsize("config/spectra/presets", x1 - x0 - font.width("Presets") - 10);
        g.text(font, folder, x1 - font.width(folder), y + 1, TEXT_3, false);
        y += 13;
        g.text(font, SpectraPresets.REFERENCE, x0, y + 3, TEXT, false);
        g.text(font, "  ·  Default look", x0 + font.width(SpectraPresets.REFERENCE), y + 3, TEXT_3, false);
        int loadX0 = x1 - font.width("Load") - 8, resetX0 = loadX0 - 3 - font.width("Reset all") - 8;
        smallButton(g, loadX0, y + 1, x1, y + 13, "Load", A_REFERENCE, 0,
            "Load the built-in Reference: every look setting at its default", TEXT, mx, my, hover);
        smallButton(g, resetX0, y + 1, loadX0 - 3, y + 13, "Reset all", A_RESET_ALL, 0,
            "Every setting back to its default, the display's and the frames' too (undoable)", TEXT, mx, my, hover);
        y += 15;
        g.fill(x0, y + 1, x1, y + 2, HAIRLINE);
        y += 4;
        if (presets.isEmpty()) {
            g.text(font, "No saved presets yet", x0, y + 3, TEXT_3, false);
        }
        for (int row = 0; row < popRows && presetScroll + row < presets.size(); row++) {
            int index = presetScroll + row;
            SpectraPresets.Preset preset = presets.get(index);
            int ry = y + row * 15;
            boolean overRow = hover && inside(mx, my, popX0, ry, popX1, ry + 15);
            if (overRow) g.fill(popX0 + 2, ry, popX1 - 2, ry + 15, HOVER);
            int bx = x1;
            String[] tips = presetTips[index];
            boolean confirming = preset.name().equals(confirmName);
            boolean confirmDelete = confirming && confirmAction == A_DELETE, confirmSave = confirming && confirmAction == A_SAVE;
            String del = confirmDelete ? "Sure?" : "✕";
            int dw = font.width(del) + 8;
            smallButton(g, bx - dw, ry + 2, bx, ry + 13, del, A_DELETE, index, tips[confirmDelete ? 4 : 3],
                confirmDelete ? DANGER : TEXT_2, mx, my, hover);
            bx -= dw + 3;
            String save = confirmSave ? "Sure?" : "Save";
            int sw = font.width(save) + 8;
            smallButton(g, bx - sw, ry + 2, bx, ry + 13, save, A_SAVE, index, tips[confirmSave ? 2 : 1],
                confirmSave ? DANGER : TEXT, mx, my, hover);
            bx -= sw + 3;
            int lw = font.width("Load") + 8;
            smallButton(g, bx - lw, ry + 2, bx, ry + 13, "Load", A_LOAD, index, tips[0], TEXT, mx, my, hover);
            bx -= lw + 6;
            g.text(font, ellipsize(preset.name(), bx - x0), x0, ry + 4, TEXT, false);
            addHit(POPUP, popX0, ry, bx, ry + 15, A_LOAD, index, null);
        }
        if (presets.size() > popRows) {
            String more = (presetScroll + 1) + "–" + Math.min(presets.size(), presetScroll + popRows) + " of " + presets.size();
            g.text(font, more, x1 - font.width(more), popY1 - 33, TEXT_3, false);
        }
        int by = popY1 - 21;
        g.fill(x0, by - 3, x1, by - 2, HAIRLINE);
        int bx = x0;
        for (int i = 0; i < POPUP_LABELS.length; i++) {
            int w = font.width(POPUP_LABELS[i]) + 12;
            if (bx + w > x1) break;
            button(g, POPUP, bx, by, bx + w, by + 14, POPUP_LABELS[i], POPUP_ACTIONS[i], 0, POPUP_TIPS[i], true, TEXT, mx, my,
                hover);
            bx += w + 4;
        }
    }

    // The list under a row: each option, the one in effect marked, its detail
    // on hover.
    private void drawDrop(GuiGraphicsExtractor g, int mx, int my, boolean hover) {
        Setting setting = dropFor;
        Picks picks = setting instanceof Slider slider ? slider.picks : null;
        String[] labels = dropLabels(setting);
        String[] details = picks != null ? picks.details : ((Choice) setting).details;
        int selected = picks != null ? picks.index() : ((Choice) setting).index();
        g.fill(dropX0 + 3, dropY0 + 3, dropX1 + 3, dropY1 + 3, 0x60050910);
        panel(g, dropX0, dropY0, dropX1, dropY1, RAISED, EDGE_HI);
        for (int i = 0; i < labels.length; i++) {
            int y0 = dropY0 + 2 + i * DROP_ROW, y1 = y0 + DROP_ROW;
            boolean over = hover && inside(mx, my, dropX0, y0, dropX1, y1);
            if (over || i == selected) g.fill(dropX0 + 2, y0, dropX1 - 2, y1, over ? TRACK : SELECTED);
            if (i == selected) diamond(g, dropX0 + 8, y0 + DROP_ROW / 2, ACCENT);
            g.text(font, ellipsize(labels[i], dropX1 - dropX0 - 21), dropX0 + 15, y0 + 5,
                i == selected ? ACCENT : over ? WHITE : TEXT, false);
            addHit(POPUP, dropX0, y0, dropX1, y1, A_DROP, i, sentence(details[i]));
            if (over) g.requestCursor(CursorTypes.POINTING_HAND);
        }
    }

    // A choice's labels, or a slider's picks with their values.
    private String[] dropLabels(Setting setting) {
        if (setting instanceof Slider slider && slider.picks != null) {
            Picks picks = slider.picks;
            String[] labels = new String[picks.size()];
            for (int i = 0; i < labels.length; i++) labels[i] = picks.labels[i] + " · " + slider.format(picks.values[i]);
            return labels;
        }
        return ((Choice) setting).labels;
    }

    private static String sentence(String text) {
        return text.isEmpty() ? text : Character.toUpperCase(text.charAt(0)) + text.substring(1) + ".";
    }

    // Opens the list under its row, or over it where the screen ends.
    private void openDrop(Item item, Setting setting) {
        String[] labels = dropLabels(setting);
        int widest = 0;
        for (String label : labels) widest = Math.max(widest, font.width(label));
        int top = listY0 - (int) Math.round(scroll) + item.y, h = labels.length * DROP_ROW + 4;
        dropX1 = colValue1;
        dropX0 = Math.max(listX0 + 2, Math.min(colCtrl0, dropX1 - widest - 20));
        dropY0 = top + rowH;
        if (dropY0 + h > vh - margin && top - h >= margin) dropY0 = top - h;
        dropY0 = Math.clamp(dropY0, margin, Math.max(margin, vh - margin - h));
        dropY1 = dropY0 + h;
        dropFor = setting;
    }

    private void closeDrop() {
        dropFor = null;
    }

    private void choose(int index) {
        Setting setting = dropFor;
        closeDrop();
        if (setting instanceof Slider slider && slider.picks != null) pick(slider.picks, index);
        else if (setting instanceof Choice choice && !choice.locked() && change(choice, index, null)) clickSound();
    }

    private void drawPrompt(GuiGraphicsExtractor g, int mx, int my) {
        g.fill(0, 0, vw, vh, SCRIM);
        int w = Math.min(290, vw - 16), h = 78;
        int x0 = (vw - w) / 2, y0 = (vh - h) / 2, x1 = x0 + w, y1 = y0 + h;
        panel(g, x0, y0, x1, y1, RAISED, EDGE_HI);
        g.text(font, "Save preset", x0 + 10, y0 + 8, TEXT, false);
        g.text(font, ellipsize("Excludes display, frame and interface settings.", w - 20),
            x0 + 10, y0 + 20,
            TEXT_3, false);
        small(g, x0 + 10, y0 + 32, x1 - 10, y0 + 47, FIELD, ACCENT_LINE);
        promptBox.setX(x0 + 15);
        promptBox.setY(y0 + 36);
        promptBox.setWidth(w - 30);
        promptBox.extractRenderState(g);
        if (promptBox.getValue().isEmpty()) g.text(font, "Name", x0 + 15, y0 + 36, TEXT_3, false);
        if (!promptError.isEmpty()) g.text(font, ellipsize(promptError, w - 20), x0 + 10, y0 + 51, DANGER, false);
        int bw = font.width("Cancel") + 14, sw = font.width("Save") + 18;
        button(g, MODAL, x1 - 10 - sw, y1 - 17, x1 - 10, y1 - 4, "Save", A_PROMPT_SAVE, 0, "Save (Enter)", true, WHITE, mx, my, true);
        button(g, MODAL, x1 - 14 - sw - bw, y1 - 17, x1 - 14 - sw, y1 - 4, "Cancel", A_PROMPT_CANCEL, 0, "Cancel (Esc)", true,
            TEXT, mx, my, true);
    }

    private void drawAbPill(GuiGraphicsExtractor g) {
        String text = "A/B: Reference tone";
        int w = font.width(text) + 20, h = 15;
        int free0 = panelX1 + 8, free1 = vw - 8;
        int cx = free1 - free0 >= w + 16 ? (free0 + free1) / 2 : vw / 2;
        int y0 = margin + 4;
        small(g, cx - w / 2, y0, cx + w / 2, y0 + h, RAISED, ACCENT_LINE);
        g.fill(cx - w / 2 + 6, y0 + 6, cx - w / 2 + 9, y0 + 9, ACCENT);
        g.text(font, text, cx - w / 2 + 13, y0 + 4, TEXT, false);
    }

    private void tooltip(GuiGraphicsExtractor g, int mx, int my, int mouseLayer) {
        if (dragSetting != null || scrollbarDrag || editing != null || Math.abs(scrollTarget - scroll) > 1
                || (dropFor != null && mouseLayer == BASE)) {
            hoverKey = null;
            return;
        }
        Hit hit = hitAt(mx, my, mouseLayer);
        int anchor = hit != null ? (hit.y0 + hit.y1) / 2 : my;
        String tip = hit == null ? null : hit.tip;
        Entry entry = null;
        int option = -1;
        if (tip == null && mouseLayer == BASE && inside(mx, my, listX0, listY0, listX1 - 6, listY1)) {
            int index = itemAt(my);
            if (index >= 0) {
                Item item = items.get(index);
                anchor = listY0 - (int) Math.round(scroll) + item.y + item.h / 2;
                entry = item.entry;
                if (entry instanceof Choice choice) option = segmentAt(segments(choice), choice.size(), mx);
                if (item.kind == Kind.ROW && entry instanceof Setting setting && setting.modified() && !setting.locked()
                        && mx >= colReset0 - 2 && mx < colReset1 + 2) {
                    tip = "Reset " + entry.label + " to " + setting.format(setting.def);
                    entry = null;
                }
            }
        }
        Object key = entry != null ? entry : tip;
        if (key == null) {
            hoverKey = null;
            return;
        }
        if (!key.equals(hoverKey)) {
            hoverKey = key;
            hoverSince = frameMillis;
            quickHover = frameMillis - lastCardMillis < 120;
        }
        // A deliberate pause opens help. Moving to a neighbour then updates it quickly.
        if (!quickHover && frameMillis - hoverSince < TOOLTIP_DELAY) return;
        lastCardMillis = frameMillis;
        g.nextStratum();
        if (entry != null) drawEntryCard(g, entry, option, mx, anchor, true);
        else if (KEYS.equals(tip)) drawShortcutsCard(g, anchor);
        else if (!tip.isEmpty()) drawSimpleCard(g, tip, mx, anchor);
    }

    private int cardX(int cardW, int mx) {
        int sideX = panelX1 + 10;
        if (sideX + cardW <= vw - 8) return sideX;
        return Math.clamp(mx + 14, 8, Math.max(8, vw - cardW - 8));
    }

    private void drawEntryCard(GuiGraphicsExtractor g, Entry entry, int option, int mx, int anchorY, boolean rowAnchored) {
        boolean full = minecraft.hasShiftDown();
        int cardW = Math.min(248, Math.max(188, vw - panelX1 - 24));
        int innerW = cardW - 20;
        Setting setting = entry instanceof Setting s ? s : null;
        boolean locked = setting != null && setting.locked();
        boolean inert = setting != null && setting.inert();
        boolean modified = setting != null && setting.modified();

        String statusText = entry instanceof Readout readout ? readout.text() : entry.statusText();
        List<FormattedCharSequence> descLines = font.split(Component.literal(entry.description), innerW);
        List<FormattedCharSequence> statusLines = (statusText != null && !statusText.isEmpty())
            ? font.split(Component.literal(statusText), innerW - 10) : List.of();
        List<FormattedCharSequence> meaningLines = (full && setting != null && !setting.meaning.isEmpty())
            ? font.split(Component.literal(setting.meaning), innerW) : List.of();
        String warnText = locked ? setting.lockedReason : inert ? setting.inertText() : null;
        List<FormattedCharSequence> warnLines = (warnText != null && !warnText.isEmpty())
            ? font.split(Component.literal(warnText), innerW - 14) : List.of();

        List<List<FormattedCharSequence>> choiceBlocks = new ArrayList<>();
        List<Boolean> choiceCurrent = new ArrayList<>();
        if (setting instanceof Choice choice) {
            for (int i = 0; i < choice.size(); i++) {
                boolean cur = i == choice.index();
                if (!cur && !full && i != option) continue;
                choiceBlocks.add(font.split(Component.literal((cur ? "● " : "○ ") + choice.labels[i] + ": " + choice.details[i]), innerW - 8));
                choiceCurrent.add(cur || i == option);
            }
        }

        // Compute exact card height.
        int h = 10 + 14; // top pad + title row
        h += 4 + descLines.size() * 10;
        if (!statusLines.isEmpty()) h += 6 + statusLines.size() * 10 + 8;
        if (!warnLines.isEmpty()) h += 7 + 12 + warnLines.size() * 10 + 7;
        if (!choiceBlocks.isEmpty()) {
            h += 6 + 6;
            for (var block : choiceBlocks) h += block.size() * 10 + 2;
        }
        if (!meaningLines.isEmpty()) h += 6 + meaningLines.size() * 10;

        String defLine = null, rangeLine = null, hintLine = null, idLine = null;
        List<FormattedCharSequence> defWrapped = List.of(), rangeWrapped = List.of(), hintWrapped = List.of();
        if (setting != null) {
            String why = full && !setting.source.isEmpty() ? " — " + setting.source : "";
            String applies = setting.apply == SpectraSettings.Apply.DISPLAY ? " · reconfigures display" : "";
            defLine = "Default  " + setting.format(setting.def) + why + applies;
            defWrapped = font.split(Component.literal(defLine), innerW);
            if (setting instanceof Slider) {
                rangeLine = setting.domain();
                rangeWrapped = font.split(Component.literal(rangeLine), innerW);
            }
            if (full) {
                StringBuilder hb = new StringBuilder();
                if (setting.abSwapped()) hb.append("Hold B to A/B compare");
                if (setting instanceof Slider slider) {
                    if (!hb.isEmpty()) hb.append(" · ");
                    hb.append("Click value to type · double-click track to reset");
                    if (slider.picks != null) hb.append(" · ▾ for scenes");
                }
                if (!hb.isEmpty()) hintWrapped = font.split(Component.literal(hb.toString()), innerW);
                idLine = setting.id;
            } else if (!setting.meaning.isEmpty() || !setting.source.isEmpty() || setting instanceof Choice) {
                hintLine = "Hold Shift for technical details";
            }
            h += 8 + 1 + 6; // hairline separator
            h += defWrapped.size() * 10;
            if (!rangeWrapped.isEmpty()) h += 2 + rangeWrapped.size() * 10;
            if (!hintWrapped.isEmpty()) h += 4 + hintWrapped.size() * 10;
            if (hintLine != null) h += 13;
            if (idLine != null) h += 11;
        } else if (full) {
            idLine = entry.id;
            h += 14;
        }
        h += 8;

        int x0 = cardX(cardW, mx), x1 = x0 + cardW;
        int y0 = Math.clamp(anchorY - 18, margin, Math.max(margin, vh - margin - h));
        int y1 = y0 + h;

        int accentColor = locked ? DANGER : inert ? WARN : modified ? ACCENT : TEXT_3;
        int rimColor = locked ? DANGER_EDGE : inert ? WARN_EDGE : 0x3CFFFFFF;

        // Visual bridge linking the hovered row to its sidecar inspector card.
        if (rowAnchored && x0 > panelX1) {
            int bridgeY = Math.clamp(anchorY, y0 + 6, y1 - 6);
            g.fill(panelX1 + 1, bridgeY, x0 - 1, bridgeY + 1, accentColor);
            g.fill(panelX1, bridgeY - 1, panelX1 + 2, bridgeY + 2, accentColor);
        }

        dropShadow(g, x0, y0, x1, y1, 4);
        panel(g, x0, y0, x1, y1, CARD_BG, rimColor);
        g.fill(x0 + 1, y0 + 3, x0 + 3, y1 - 3, accentColor);

        int tx = x0 + 11, y = y0 + 10;

        // Header: contextual title + right-aligned semantic status badge.
        String badge = locked ? "Locked" : inert ? "Inactive" : modified ? "Modified" : setting != null ? "Default" : null;
        int badgeW = badge == null ? 0 : font.width(badge) + 10;
        boolean prefixSection = !entry.label.toLowerCase(Locale.ROOT).contains(entry.section.toLowerCase(Locale.ROOT))
            && !entry.section.equalsIgnoreCase("Menu") && !entry.section.equalsIgnoreCase("Quality")
            && !entry.section.equalsIgnoreCase("Tone") && !entry.section.equalsIgnoreCase("Loading");
        String fullTitle = prefixSection ? entry.section + " · " + entry.label : entry.label;
        int titleW = innerW - (badge == null ? 0 : badgeW + 6);
        String title = ellipsize(font.width(fullTitle) <= titleW ? fullTitle : entry.label, titleW);
        g.text(font, title, tx, y, WHITE, false);
        if (badge != null) {
            int bx1 = x1 - 9, bx0 = bx1 - badgeW;
            int bg = locked ? DANGER_BG : inert ? WARN_BG : modified ? PILL_BG : 0x16FFFFFF;
            int bd = locked ? DANGER_EDGE : inert ? WARN_EDGE : modified ? PILL_EDGE : 0x26FFFFFF;
            int fg = locked ? DANGER : inert ? WARN : modified ? PILL_TEXT : TEXT_3;
            small(g, bx0, y - 2, bx1, y + 9, bg, bd);
            g.text(font, badge, bx0 + 5, y, fg, false);
        }
        y += 14;

        // Description.
        for (FormattedCharSequence line : descLines) {
            g.text(font, line, tx, y, TEXT_2, false);
            y += 10;
        }

        // Live status block.
        if (!statusLines.isEmpty()) {
            y += 5;
            int sh = statusLines.size() * 10 + 7;
            small(g, tx, y, x1 - 9, y + sh, WELL_BG, HAIRLINE);
            int sy = y + 4;
            for (FormattedCharSequence line : statusLines) {
                g.text(font, line, tx + 5, sy, TEXT, false);
                sy += 10;
            }
            y += sh + 1;
        }

        // Prominent amber/red callout banner for inactive or locked settings.
        if (!warnLines.isEmpty()) {
            y += 6;
            int wh = 12 + warnLines.size() * 10 + 6;
            int bg = locked ? DANGER_BG : WARN_BG;
            int bd = locked ? DANGER_EDGE : WARN_EDGE;
            int bar = locked ? DANGER : WARN;
            small(g, tx, y, x1 - 9, y + wh, bg, bd);
            g.fill(tx + 1, y + 2, tx + 3, y + wh - 2, bar);
            g.text(font, locked ? "Locked" : "No effect right now", tx + 7, y + 4, bar, false);
            int wy = y + 15;
            for (FormattedCharSequence line : warnLines) {
                g.text(font, line, tx + 7, wy, locked ? WHITE : WARN_TEXT, false);
                wy += 10;
            }
            y += wh + 1;
        }

        // Choice option details.
        if (!choiceBlocks.isEmpty()) {
            y += 5;
            int ch = 6;
            for (var block : choiceBlocks) ch += block.size() * 10 + 2;
            small(g, tx, y, x1 - 9, y + ch, 0x0CFFFFFF, HAIRLINE);
            int cy = y + 4;
            for (int i = 0; i < choiceBlocks.size(); i++) {
                int col = choiceCurrent.get(i) ? TEXT : TEXT_3;
                for (FormattedCharSequence line : choiceBlocks.get(i)) {
                    g.text(font, line, tx + 4, cy, col, false);
                    cy += 10;
                }
                cy += 2;
            }
            y += ch + 1;
        }

        // Shift-expanded deep explanation.
        if (!meaningLines.isEmpty()) {
            y += 6;
            for (FormattedCharSequence line : meaningLines) {
                g.text(font, line, tx, y, TEXT_2, false);
                y += 10;
            }
        }

        // Metadata footer.
        if (setting != null) {
            y += 7;
            g.fill(tx, y, x1 - 9, y + 1, HAIRLINE);
            y += 6;
            for (FormattedCharSequence line : defWrapped) {
                g.text(font, line, tx, y, TEXT_2, false);
                y += 10;
            }
            if (!rangeWrapped.isEmpty()) {
                y += 2;
                for (FormattedCharSequence line : rangeWrapped) {
                    g.text(font, line, tx, y, TEXT_3, false);
                    y += 10;
                }
            }
            if (!hintWrapped.isEmpty()) {
                y += 4;
                for (FormattedCharSequence line : hintWrapped) {
                    g.text(font, line, tx, y, TEXT_3, false);
                    y += 10;
                }
            }
            if (hintLine != null) {
                y += 4;
                int kw = font.width("Shift") + 8;
                small(g, tx, y - 2, tx + kw, y + 9, 0x16FFFFFF, 0x26FFFFFF);
                g.text(font, "Shift", tx + 4, y, TEXT_2, false);
                g.text(font, "for technical details", tx + kw + 5, y, TEXT_3, false);
                y += 10;
            }
            if (idLine != null) {
                y += 2;
                g.text(font, idLine, tx, y, ID, false);
            }
        } else if (idLine != null) {
            y += 5;
            g.text(font, idLine, tx, y, ID, false);
        }
    }

    private void drawSimpleCard(GuiGraphicsExtractor g, String tip, int mx, int anchorY) {
        int cardW = Math.min(232, Math.max(160, vw - panelX1 - 24));
        List<FormattedCharSequence> lines = font.split(Component.literal(tip), cardW - 18);
        int maxLineW = 0;
        for (FormattedCharSequence line : lines) maxLineW = Math.max(maxLineW, font.width(line));
        int w = Math.min(cardW, maxLineW + 20);
        int h = lines.size() * 10 + 14;
        int x0 = cardX(w, mx), x1 = x0 + w;
        int y0 = Math.clamp(anchorY - h / 2, margin, Math.max(margin, vh - margin - h));
        int y1 = y0 + h;
        dropShadow(g, x0, y0, x1, y1, 3);
        panel(g, x0, y0, x1, y1, CARD_BG, 0x36FFFFFF);
        g.fill(x0 + 1, y0 + 3, x0 + 3, y1 - 3, ACCENT);
        int y = y0 + 7;
        for (FormattedCharSequence line : lines) {
            g.text(font, line, x0 + 10, y, TEXT, false);
            y += 10;
        }
    }

    // Structured 2-column keyboard shortcuts inspector card for the '?' button.
    private void drawShortcutsCard(GuiGraphicsExtractor g, int anchorY) {
        int keyColW = 0, descW = 0;
        for (String[] row : SHORTCUTS) {
            keyColW = Math.max(keyColW, font.width(row[0]) + 16);
            descW = Math.max(descW, font.width(row[1]));
        }
        int w = keyColW + descW + 24;
        int h = 25 + SHORTCUTS.length * 15 + 8;
        int x0 = cardX(w, footerX0[2]), x1 = x0 + w;
        int y0 = Math.clamp(anchorY - h + 16, margin, Math.max(margin, vh - margin - h));
        int y1 = y0 + h;
        dropShadow(g, x0, y0, x1, y1, 4);
        panel(g, x0, y0, x1, y1, CARD_BG, 0x3AFFFFFF);
        g.fill(x0 + 1, y0 + 3, x0 + 3, y1 - 3, ACCENT);
        g.text(font, "Keyboard shortcuts", x0 + 11, y0 + 9, WHITE, false);
        g.fill(x0 + 11, y0 + 21, x1 - 10, y0 + 22, HAIRLINE);
        int y = y0 + 27;
        for (String[] row : SHORTCUTS) {
            int kw = font.width(row[0]) + 8;
            small(g, x0 + 11, y - 2, x0 + 11 + kw, y + 9, WELL_BG, EDGE);
            g.text(font, row[0], x0 + 15, y, PILL_TEXT, false);
            g.text(font, row[1], x0 + 11 + keyColW, y, TEXT_2, false);
            y += 15;
        }
    }

    private static void dropShadow(GuiGraphicsExtractor g, int x0, int y0, int x1, int y1, int spread) {
        for (int i = spread; i >= 1; i--) {
            int a = (spread - i + 1) * 18;
            int col = a << 24;
            g.fill(x0 - i + 1, y0 - i + 2, x1 + i + 1, y1 + i + 2, col);
        }
    }


    // ------------------------------------------------------------ drawing kit

    private void button(GuiGraphicsExtractor g, int layer, int x0, int y0, int x1, int y1, String text, int action, int arg,
                        String tip, boolean enabled, int color, int mx, int my, boolean hoverable) {
        boolean over = hoverable && enabled && inside(mx, my, x0, y0, x1, y1) && inClip(my);
        small(g, x0, y0, x1, y1, over ? TRACK : enabled ? BUTTON : FIELD, 0);
        g.text(font, text, (x0 + x1 - font.width(text)) / 2, y0 + (y1 - y0 - 7) / 2, enabled ? color : TEXT_3, false);
        addHit(layer, x0, y0, x1, y1, enabled ? action : A_NONE, arg, tip);
        if (over) g.requestCursor(CursorTypes.POINTING_HAND);
    }

    private void smallButton(GuiGraphicsExtractor g, int x0, int y0, int x1, int y1, String text, int action, int arg,
                             String tip, int color, int mx, int my, boolean hoverable) {
        boolean over = hoverable && inside(mx, my, x0, y0, x1, y1);
        small(g, x0, y0, x1, y1, over ? TRACK : BUTTON, 0);
        g.text(font, text, (x0 + x1 - font.width(text)) / 2, y0 + (y1 - y0 - 7) / 2, over ? WHITE : color, false);
        addHit(POPUP, x0, y0, x1, y1, action, arg, tip);
        if (over) g.requestCursor(CursorTypes.POINTING_HAND);
    }

    private boolean inClip(double y) { return y >= clipY0 && y < clipY1; }

    private void addHit(int layer, int x0, int y0, int x1, int y1, int action, int arg, String tip) {
        if (hitCount == hits.length) return;
        y0 = Math.max(y0, clipY0);
        y1 = Math.min(y1, clipY1);
        if (y1 <= y0) return;
        Hit hit = hits[hitCount++];
        hit.layer = layer;
        hit.x0 = x0;
        hit.y0 = y0;
        hit.x1 = x1;
        hit.y1 = y1;
        hit.action = action;
        hit.arg = arg;
        hit.tip = tip;
    }

    private Hit hitAt(double x, double y, int layer) {
        for (int i = hitCount - 1; i >= 0; i--) {
            Hit hit = hits[i];
            if (hit.layer == layer && hit.contains(x, y)) return hit;
        }
        return null;
    }

    private static boolean inside(double x, double y, int x0, int y0, int x1, int y1) {
        return x >= x0 && x < x1 && y >= y0 && y < y1;
    }

    // Two-pixel rounded panel with a hairline edge and a faint top sheen.
    private static void panel(GuiGraphicsExtractor g, int x0, int y0, int x1, int y1, int fill, int edge) {
        g.fill(x0 + 2, y0, x1 - 2, y1, fill);
        g.fill(x0 + 1, y0 + 1, x0 + 2, y1 - 1, fill);
        g.fill(x1 - 2, y0 + 1, x1 - 1, y1 - 1, fill);
        g.fill(x0, y0 + 2, x0 + 1, y1 - 2, fill);
        g.fill(x1 - 1, y0 + 2, x1, y1 - 2, fill);
        g.fill(x0 + 2, y0, x1 - 2, y0 + 1, edge);
        g.fill(x0 + 2, y1 - 1, x1 - 2, y1, edge);
        g.fill(x0, y0 + 2, x0 + 1, y1 - 2, edge);
        g.fill(x1 - 1, y0 + 2, x1, y1 - 2, edge);
        g.fill(x0 + 1, y0 + 1, x0 + 2, y0 + 2, edge);
        g.fill(x1 - 2, y0 + 1, x1 - 1, y0 + 2, edge);
        g.fill(x0 + 1, y1 - 2, x0 + 2, y1 - 1, edge);
        g.fill(x1 - 2, y1 - 2, x1 - 1, y1 - 1, edge);
        g.fill(x0 + 2, y0 + 1, x1 - 2, y0 + 2, SHEEN);
    }

    // One-pixel rounded box; edge 0 draws none.
    private static void small(GuiGraphicsExtractor g, int x0, int y0, int x1, int y1, int fill, int edge) {
        if (x1 - x0 < 3 || y1 - y0 < 3) {
            g.fill(x0, y0, x1, y1, fill);
            return;
        }
        g.fill(x0 + 1, y0, x1 - 1, y1, fill);
        g.fill(x0, y0 + 1, x0 + 1, y1 - 1, fill);
        g.fill(x1 - 1, y0 + 1, x1, y1 - 1, fill);
        if (edge != 0) outline(g, x0, y0, x1, y1, edge);
    }

    private static void outline(GuiGraphicsExtractor g, int x0, int y0, int x1, int y1, int color) {
        g.fill(x0 + 1, y0, x1 - 1, y0 + 1, color);
        g.fill(x0 + 1, y1 - 1, x1 - 1, y1, color);
        g.fill(x0, y0 + 1, x0 + 1, y1 - 1, color);
        g.fill(x1 - 1, y0 + 1, x1, y1 - 1, color);
    }

    private String ellipsize(String text, int width) {
        if (text == null || width <= 0) return "";
        if (font.width(text) <= width) return text;
        return font.plainSubstrByWidth(text, Math.max(0, width - font.width("…"))) + "…";
    }

    private String valueText(Item item, Setting setting) {
        if (item.shownFor != setting.value) {
            item.shown = setting.format(setting.value);
            item.shownFor = setting.value;
        }
        return item.shown;
    }

    // A choice's segments: up to four that fit, else null.
    private Segments segments(Choice choice) {
        Segments cached = segmentCache.get(choice);
        if (cached == null) {
            int[] edges = choice.size() > 4 ? null : fit(choice.labels);
            cached = edges == null ? NO_SEGMENTS : new Segments(edges, choice.labels);
            segmentCache.put(choice, cached);
        }
        return cached == NO_SEGMENTS ? null : cached;
    }

    private int[] fit(String[] labels) {
        int span = colValue1 - colCtrl0, n = labels.length, widest = 0, total = 0;
        int[] widths = new int[n];
        for (int i = 0; i < n; i++) {
            widths[i] = font.width(labels[i]) + 10;
            widest = Math.max(widest, widths[i]);
            total += widths[i];
        }
        if (total > span) return null;
        int[] edges = new int[n + 1];
        boolean uniform = widest * n <= span;
        int x = colCtrl0;
        for (int i = 0; i < n; i++) {
            edges[i] = x + (uniform ? span : span - total) * i / n;
            if (!uniform) x += widths[i];
        }
        edges[n] = colValue1;
        return edges;
    }

    private int itemAt(double y) {
        if (y < listY0 || y >= listY1) return -1;
        double contentY = y - (listY0 - Math.round(scroll));
        for (int i = 0; i < items.size(); i++) {
            Item item = items.get(i);
            if (contentY >= item.y && contentY < item.y + item.h) return i;
        }
        return -1;
    }

    // ---------------------------------------------------------------- input

    @Override
    public boolean keyPressed(KeyEvent event) {
        try {
            return key(event);
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra key handling failed");
            return true;
        } finally {
            SpectraSettings.flush();
        }
    }

    @Override
    public boolean keyReleased(KeyEvent event) {
        try {
            if (event.key() == peekKey) peekKey = -1;
            if (event.key() == abKey) endAb();
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra key handling failed");
        }
        return true;
    }

    @Override
    public boolean charTyped(CharacterEvent event) {
        try {
            if (peekKey != -1) return true;
            EditBox target = promptOpen ? promptBox : editing != null ? valueEditor : search.isFocused() ? search : null;
            return target != null && target.charTyped(event);
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra text input failed");
            return true;
        }
    }

    private static int letter(KeyEvent event) {
        int code = event.keycode();
        return code >= 'A' && code <= 'Z' ? code + 32 : code;
    }

    private boolean key(KeyEvent event) {
        if (peekKey != -1) return true;
        if (event.isUp() || event.isDown() || event.isLeft() || event.isRight() || event.key() == InputConstants.KEY_TAB
                || event.isConfirmation() || event.key() == InputConstants.KEY_SPACE) keyboardFocus = true;
        if (dropFor != null) {
            closeDrop();
            if (event.isEscape()) return true;
        }
        if (promptOpen) {
            if (event.isEscape()) closePrompt();
            else if (event.isConfirmation()) submitPrompt();
            else promptBox.keyPressed(event);
            return true;
        }
        if (editing != null) {
            if (event.isEscape()) cancelEdit();
            else if (event.isConfirmation() || event.key() == InputConstants.KEY_TAB) commitEdit(false);
            else valueEditor.keyPressed(event);
            return true;
        }
        boolean ctrl = event.hasControlDownWithQuirk(), shift = event.hasShiftDown();
        int letter = letter(event);
        if (ctrl && letter == 'f') {
            focusSearch();
            return true;
        }
        if (search.isFocused()) return searchKey(event);
        if (ctrl && (letter == 'y' || (letter == 'z' && shift))) {
            redo();
            return true;
        }
        if (ctrl && letter == 'z') {
            undo();
            return true;
        }
        if (event.isEscape()) {
            if (presetsOpen) presetsOpen = false;
            else onClose();
            return true;
        }
        if (!ctrl && !event.hasAltDown()) {
            if (letter == 'h') {
                peekKey = event.key();
                return true;
            }
            if (letter == 'b') {
                if (abKey == -1) {
                    abKey = event.key();
                    SpectraSettings.setReference(true);
                }
                return true;
            }
        }
        if (event.key() == InputConstants.KEY_TAB) {
            cycleArea(shift ? -1 : 1);
            return true;
        }
        return area == Area.TABS ? tabsKey(event) : listKey(event);
    }

    private boolean searchKey(KeyEvent event) {
        if (event.isEscape()) {
            if (!search.getValue().isEmpty()) search.setValue("");
            else setFocused(null);
            return true;
        }
        if (event.isConfirmation() || event.isDown() || event.key() == InputConstants.KEY_TAB) {
            setFocused(null);
            area = Area.LIST;
            moveFocus(1, true);
            return true;
        }
        search.keyPressed(event);
        return true;
    }

    private boolean tabsKey(KeyEvent event) {
        if (event.isLeft() || event.isRight()) {
            int at = Arrays.asList(TABS).indexOf(category);
            int next = at < 0 ? 0 : Math.clamp(at + (event.isLeft() ? -1 : 1), 0, TABS.length - 1);
            if (filtering()) clearFilter();
            setCategory(TABS[next]);
            return true;
        }
        if (event.isDown() || event.isConfirmation()) {
            area = Area.LIST;
            moveFocus(1, true);
            return true;
        }
        return false;
    }

    private boolean listKey(KeyEvent event) {
        int page = Math.max(1, (listY1 - listY0) / rowH - 1);
        int key = event.key();
        if (event.isUp()) {
            if (!moveFocus(-1, false)) area = Area.TABS;
        }
        else if (event.isDown()) moveFocus(1, false);
        else if (key == InputConstants.KEY_PAGEUP) moveFocus(-page, false);
        else if (key == InputConstants.KEY_PAGEDOWN) moveFocus(page, false);
        else if (key == InputConstants.KEY_HOME) moveFocus(1, true);
        else if (key == InputConstants.KEY_END) moveFocus(-1, true);
        else if (event.isLeft() || event.isRight()) {
            if (focusIndex < 0) return true;
            stepFocused(event.isLeft() ? -1 : 1);
        } else if (event.isConfirmation() || key == InputConstants.KEY_SPACE) {
            activateFocused();
        } else if (key == InputConstants.KEY_DELETE || key == InputConstants.KEY_BACKSPACE) {
            if (focusIndex >= 0 && items.get(focusIndex).entry instanceof Setting setting) reset(setting);
        } else {
            return false;
        }
        return true;
    }

    private void cycleArea(int direction) {
        Area[] order = Area.values();
        area = order[(area.ordinal() + direction + order.length) % order.length];
        if (area == Area.SEARCH) {
            focusSearch();
        } else {
            setFocused(null);
            if (area == Area.LIST && focusIndex < 0) moveFocus(1, true);
        }
    }

    private boolean focusable(Item item) {
        return (item.kind == Kind.SECTION && item.entry != null) || item.kind == Kind.MORE
            || (item.kind == Kind.ROW && !(item.entry instanceof Readout readout && readout.action == null));
    }

    // Moves |delta| focusable rows; fromEdge starts outside the first (delta
    // > 0) or last (delta < 0) row.
    // True when the focus moved.
    private boolean moveFocus(int delta, boolean fromEdge) {
        if (items.isEmpty()) return false;
        boolean valid = focusIndex >= 0 && focusIndex < items.size();
        int index = fromEdge || !valid ? (delta > 0 ? -1 : items.size()) : focusIndex;
        int step = delta > 0 ? 1 : -1, remaining = Math.abs(delta), found = fromEdge || !valid ? -1 : focusIndex;
        while (remaining > 0) {
            index += step;
            if (index < 0 || index >= items.size()) break;
            if (focusable(items.get(index))) {
                found = index;
                remaining--;
            }
        }
        if (found < 0 || found >= items.size() || !focusable(items.get(found)) || found == focusIndex && !fromEdge) {
            return false;
        }
        focusIndex = found;
        keyboardFocus = true;
        area = Area.LIST;
        reveal(found);
        return true;
    }

    private void reveal(int index) {
        if (index < 0 || index >= items.size()) return;
        Item item = items.get(index);
        int top = item.y;
        if (index > 0 && items.get(index - 1).kind != Kind.ROW) top = items.get(index - 1).y;
        int view = listY1 - listY0;
        if (top < scrollTarget + 2) scrollTarget = top - 2;
        else if (item.y + item.h > scrollTarget + view - 2) scrollTarget = item.y + item.h - view + 2;
        scrollTarget = Math.clamp(scrollTarget, 0, maxScroll());
    }

    private double stepSize(Slider slider) {
        if (minecraft.hasShiftDown()) return slider.fine;
        if (minecraft.hasControlDown()) return slider.coarse;
        return slider.normal;
    }

    private void stepFocused(int direction) {
        if (focusIndex < 0) return;
        Item item = items.get(focusIndex);
        if (item.kind == Kind.MORE) {
            if ((direction > 0) != SpectraSettings.sectionOpen(item.category, item.section)) toggleMore(focusIndex);
            return;
        }
        if (item.kind == Kind.SECTION) {
            if (item.entry instanceof Toggle master && (direction > 0) != master.on()) toggleHeading(focusIndex);
            return;
        }
        Entry entry = item.entry;
        if (entry instanceof Setting setting && !setting.locked()) stepSetting(setting, direction, "key:" + setting.id);
    }

    private void stepSetting(Setting setting, int direction, String mergeKey) {
        if (setting instanceof Slider slider) {
            change(slider, slider.step(slider.value, direction, stepSize(slider)), mergeKey);
        } else if (setting instanceof Choice choice) {
            change(choice, Math.clamp(choice.index() + direction, 0, choice.size() - 1), mergeKey);
        } else if (setting instanceof Toggle toggle) {
            change(toggle, direction > 0 ? 1 : 0, null);
        }
    }

    private void activateFocused() {
        if (focusIndex < 0) return;
        Item item = items.get(focusIndex);
        if (item.kind == Kind.MORE) {
            toggleMore(focusIndex);
            clickSound();
            return;
        }
        if (item.kind == Kind.SECTION) {
            toggleHeading(focusIndex);
            clickSound();
            return;
        }
        Entry entry = item.entry;
        if (entry instanceof Setting setting && setting.locked()) {
            status(setting.lockedReason, WARN);
        } else if (entry instanceof Slider slider) {
            startEdit(slider, item);
        } else if (entry instanceof Toggle toggle) {
            change(toggle, toggle.on() ? 0 : 1, null);
            clickSound();
        } else if (entry instanceof Choice choice) {
            change(choice, (choice.index() + 1) % choice.size(), null);
            clickSound();
        } else if (entry instanceof Readout readout && readout.action != null) {
            run(readout.action);
        }
    }

    // A mouse event in the menu's own units.
    private MouseButtonEvent virtual(MouseButtonEvent event) {
        return ui == 1 ? event : new MouseButtonEvent(event.x() / ui, event.y() / ui, event.buttonInfo());
    }

    @Override
    public boolean mouseClicked(MouseButtonEvent event, boolean doubleClick) {
        try {
            return click(virtual(event), doubleClick);
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra click handling failed");
            return true;
        } finally {
            SpectraSettings.flush();
        }
    }

    private boolean click(MouseButtonEvent event, boolean doubleClick) {
        if (peekKey != -1) return true;
        keyboardFocus = false;
        double x = event.x(), y = event.y();
        KeyMapping mapping = Spectra.mapping();
        if (mapping != null && mapping.matchesMouse(event) && !textFocused()) {
            onClose();
            return true;
        }
        if (promptOpen) {
            if (inside(x, y, promptBox.getX() - 5, promptBox.getY() - 4, promptBox.getX() + promptBox.getWidth() + 5,
                    promptBox.getY() + 11)) {
                promptBox.mouseClicked(event, doubleClick);
                textDrag = promptBox;
            } else {
                Hit hit = hitAt(x, y, MODAL);
                if (hit != null) perform(hit);
            }
            return true;
        }
        if (editing != null) {
            if (inside(x, y, valueEditor.getX() - 4, valueEditor.getY() - 4, valueEditor.getX() + valueEditor.getWidth() + 4,
                    valueEditor.getY() + 11)) {
                valueEditor.mouseClicked(event, doubleClick);
                textDrag = valueEditor;
                return true;
            }
            commitEdit(true);
        }
        if (dropFor != null) {
            Hit hit = hitAt(x, y, POPUP);
            if (hit != null && hit.action == A_DROP) choose(hit.arg);
            else closeDrop();
            return true;
        }
        if (presetsOpen) {
            Hit hit = hitAt(x, y, POPUP);
            if (hit != null) {
                perform(hit);
                return true;
            }
            if (inside(x, y, popX0, popY0, popX1, popY1)) return true;
            presetsOpen = false;
            if (inside(x, y, presetsX0, footerBtnY0, presetsX1, footerBtnY1)) return true;
        }
        if (event.button() != InputConstants.MOUSE_BUTTON_LEFT) return false;
        if (inside(x, y, searchX0, searchY0, searchX1 - (search.getValue().isEmpty() ? 0 : 11), searchY1)) {
            focusSearch();
            search.mouseClicked(event, doubleClick);
            textDrag = search;
            return true;
        }
        if (search.isFocused()) setFocused(null);
        int max = maxScroll();
        if (max > 0 && inside(x, y, listX1 - 8, listY0, listX1, listY1)) {
            int trackH = listY1 - listY0 - 4;
            int thumbH = Math.max(16, trackH * (listY1 - listY0) / Math.max(1, contentHeight));
            double thumbY = listY0 + 2 + (trackH - thumbH) * (scroll / max);
            scrollbarDrag = true;
            scrollbarGrab = y >= thumbY && y < thumbY + thumbH ? y - thumbY : thumbH / 2.0;
            dragScrollbar(y);
            return true;
        }
        Hit hit = hitAt(x, y, BASE);
        if (hit != null && hit.action != A_ROW) {
            perform(hit);
            return true;
        }
        int index = inside(x, y, listX0, listY0, listX1, listY1) ? itemAt(y) : -1;
        if (index >= 0 && items.get(index).kind == Kind.ROW) {
            clickRow(index, x, doubleClick, hit);
            return true;
        }
        return hit != null || inside(x, y, panelX0, headerY0, panelX1, footerY1);
    }

    private void clickRow(int index, double x, boolean doubleClick, Hit hit) {
        Item item = items.get(index);
        focusIndex = index;
        area = Area.LIST;
        Entry entry = item.entry;
        if (hit != null && hit.action == A_ROW) {
            perform(hit);
            return;
        }
        if (!(entry instanceof Setting setting)) return;
        if (setting.locked()) {
            status(setting.lockedReason, WARN);
            return;
        }
        if (setting.modified() && x >= colReset0 - 2 && x < colReset1 + 2) {
            reset(setting);
            return;
        }
        if (setting instanceof Slider slider) {
            if (x >= colValue0 && x < colValue1) {
                startEdit(slider, item);
            } else if (x >= colCtrl0 && x < trackEnd(slider) + 3) {
                if (doubleClick) {
                    change(slider, slider.def, null);
                    return;
                }
                dragSetting = slider;
                dragFine = minecraft.hasShiftDown();
                dragAnchorX = x;
                dragAnchorPos = slider.position(slider.value);
                history.begin(slider.label, null);
                if (!dragFine) applyDrag(x);
            }
        } else if (setting instanceof Toggle toggle) {
            if (x >= colLabel0 && x < colValue1) {
                change(toggle, toggle.on() ? 0 : 1, null);
                clickSound();
            }
        } else if (setting instanceof Choice choice) {
            Segments segments = segments(choice);
            if (segments != null) {
                int at = segmentAt(segments, choice.size(), x);
                if (at >= 0 && change(choice, at, null)) clickSound();
            } else if (x >= colCtrl0 && x < colValue1) {
                openDrop(item, choice);
                clickSound();
            }
        }
    }

    private static int segmentAt(Segments segments, int count, double x) {
        if (segments == null) return -1;
        int[] edges = segments.edges();
        for (int i = 0; i < count; i++) if (x >= edges[i] && x < edges[i + 1]) return i;
        return -1;
    }

    // A quick pick: the slider's value and the mode it applies in, as one
    // undoable change.
    private void pick(Picks picks, int index) {
        if (index < 0 || index >= picks.size() || picks.mode.locked() || picks.target.locked()) return;
        history.commit();
        history.begin(picks.target.label + " · " + picks.labels[index], null);
        double modeBefore = picks.mode.value;
        if (SpectraSettings.set(picks.mode, picks.modeIndex)) history.record(picks.mode, modeBefore, picks.mode.value);
        double before = picks.target.value;
        if (SpectraSettings.set(picks.target, picks.values[index])) history.record(picks.target, before, picks.target.value);
        history.commit();
        clickSound();
    }

    private void applyDrag(double x) {
        Slider slider = dragSetting;
        int x0 = colCtrl0 + 3, x1 = trackEnd(slider);
        boolean fine = minecraft.hasShiftDown();
        if (fine != dragFine) {
            dragFine = fine;
            dragAnchorX = x;
            dragAnchorPos = slider.position(slider.value);
        }
        double position = fine ? dragAnchorPos + (x - dragAnchorX) / Math.max(1, x1 - x0) * 0.1
            : (x - x0) / Math.max(1, x1 - x0);
        double value = slider.fromPosition(position);
        if (minecraft.hasControlDown()) value = slider.snap(value);
        double before = slider.value;
        if (SpectraSettings.set(slider, value)) history.record(slider, before, slider.value);
    }

    private void dragScrollbar(double y) {
        int trackH = listY1 - listY0 - 4;
        int thumbH = Math.max(16, trackH * (listY1 - listY0) / Math.max(1, contentHeight));
        double t = (y - scrollbarGrab - (listY0 + 2)) / Math.max(1, trackH - thumbH);
        scroll = scrollTarget = Math.clamp(t, 0, 1) * maxScroll();
    }

    @Override
    public boolean mouseDragged(MouseButtonEvent event, double dx, double dy) {
        try {
            event = virtual(event);
            dx /= ui;
            dy /= ui;
            if (peekKey != -1) return true;
            if (dragSetting != null) {
                applyDrag(event.x());
                return true;
            }
            if (scrollbarDrag) {
                dragScrollbar(event.y());
                return true;
            }
            return textDrag != null && textDrag.isFocused() && textDrag.mouseDragged(event, dx, dy);
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra drag handling failed");
            return true;
        }
    }

    @Override
    public boolean mouseReleased(MouseButtonEvent event) {
        try {
            event = virtual(event);
            if (dragSetting != null) {
                history.commit();
                dragSetting = null;
            }
            scrollbarDrag = false;
            if (textDrag != null) textDrag.mouseReleased(event);
            textDrag = null;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra release handling failed");
        } finally {
            SpectraSettings.flush();
        }
        return true;
    }

    @Override
    public boolean mouseScrolled(double x, double y, double scrollX, double scrollY) {
        try {
            x /= ui;
            y /= ui;
            if (peekKey != -1 || promptOpen) return true;
            closeDrop();
            double delta = scrollY != 0 ? scrollY : scrollX;
            if (delta == 0) return true;
            if (presetsOpen && inside(x, y, popX0, popY0, popX1, popY1)) {
                presetScroll = Math.clamp(presetScroll - (int) Math.signum(delta), 0, Math.max(0, presets.size() - popRows));
                return true;
            }
            if (!inside(x, y, listX0, listY0, listX1, listY1)) return false;
            long now = System.currentTimeMillis();
            int index = itemAt(y);
            Entry entry = index >= 0 ? items.get(index).entry : null;
            boolean overControl = x >= colCtrl0 && x < colValue1;
            if (now - lastListScroll >= WHEEL_LATCH && overControl && dragSetting == null
                    && (entry instanceof Slider || entry instanceof Choice) && !((Setting) entry).locked()) {
                if (wheelTarget != entry) {
                    wheelTarget = entry;
                    wheelAccum = 0;
                }
                wheelAccum += delta;
                int steps = (int) wheelAccum;
                wheelAccum -= steps;
                for (int i = 0; i < Math.abs(steps); i++) stepSetting((Setting) entry, steps > 0 ? 1 : -1, "wheel:" + entry.id);
                return true;
            }
            wheelTarget = null;
            scrollTarget = Math.clamp(scrollTarget - delta * rowH * 1.5, 0, maxScroll());
            lastListScroll = now;
            return true;
        } catch (Throwable failure) {
            SpectraSettings.warnOnce("Spectra scroll handling failed");
            return true;
        } finally {
            SpectraSettings.flush();
        }
    }

    // ------------------------------------------------------------- actions

    private void perform(Hit hit) {
        int arg = hit.arg;
        switch (hit.action) {
            case A_PRESETS -> togglePresets();
            case A_UNDO -> undo();
            case A_RESET_CATEGORY -> resetMany(setting -> setting.category == category, "Reset " + category.label);
            case A_RESET_ALL -> resetMany(setting -> true, "Reset all");
            case A_RESET_SECTION -> {
                if (arg >= 0 && arg < items.size()) {
                    Item item = items.get(arg);
                    resetMany(setting -> setting.category == item.category && item.section.equals(setting.section),
                        "Reset " + item.section);
                }
            }
            case A_DONE -> onClose();
            case A_REFERENCE -> loadValues(SpectraPresets.reference(), SpectraPresets.REFERENCE, 0);
            case A_LOAD -> loadPreset(arg);
            case A_SAVE -> {
                if (confirmed(A_SAVE, arg)) savePreset(presetName(arg), true);
            }
            case A_DELETE -> {
                if (confirmed(A_DELETE, arg)) deletePreset(arg);
            }
            case A_SAVE_NEW -> openPrompt();
            case A_EXPORT -> exportAll();
            case A_FOLDER -> SpectraPresets.openFolder();
            case A_PROMPT_SAVE -> submitPrompt();
            case A_PROMPT_CANCEL -> closePrompt();
            case A_CLEAR_SEARCH -> {
                search.setValue("");
                setFocused(null);
            }
            case A_MODIFIED -> {
                modifiedOnly = !modifiedOnly;
                rebuild();
                scroll = scrollTarget = 0;
            }
            case A_TAB -> {
                area = Area.TABS;
                setCategory(Category.values()[arg]);
            }
            case A_MENU -> {
                if (filtering()) clearFilter();
                setCategory(category == Category.INTERFACE ? lastTab : Category.INTERFACE);
            }
            case A_GROUP -> {
                clearFilter();
                setCategory(Category.values()[arg]);
            }
            case A_SECTION -> toggleHeading(arg);
            case A_MORE -> toggleMore(arg);
            case A_PICKS -> {
                if (arg >= 0 && arg < items.size() && items.get(arg).entry instanceof Slider slider) openDrop(items.get(arg), slider);
            }
            case A_BOOST -> {
                Toggle boost = SpectraSettings.BOOST;
                if (change(boost, boost.on() ? 0 : 1, null)) status(boost.label + (boost.on() ? " on" : " off"), TEXT_2);
            }
            case A_ROW -> {
                if (arg >= 0 && arg < items.size()) {
                    Entry entry = items.get(arg).entry;
                    if (entry instanceof Readout readout && readout.action != null) run(readout.action);
                }
            }
            default -> { }
        }
        if (hit.action != A_NONE && hit.action != A_TAB && hit.action != A_ROW) clickSound();
    }

    private void run(ActionKind kind) {
        clickSound();
        if (kind == ActionKind.SHOW_SETUP) renderer.client.setup.RuntimeFiles.showOnNextLaunch();
        if (kind == ActionKind.OPEN_KEY_BINDS) minecraft.gui.setScreen(new KeyBindsScreen(this, minecraft.options));
    }

    private void clearFilter() {
        modifiedOnly = false;
        if (!search.getValue().isEmpty()) search.setValue("");
        terms = new String[0];
        rebuild();
    }

    private void focusSearch() {
        area = Area.SEARCH;
        setFocused(search);
        search.moveCursorToEnd(false);
        search.setHighlightPos(0);
    }

    // One undoable change; true when the value changed.
    private boolean change(Setting setting, double value, String mergeKey) {
        double before = setting.value;
        boolean open = history.recording();
        if (!open) history.begin(setting.label, mergeKey);
        boolean changed = SpectraSettings.set(setting, value);
        if (changed) history.record(setting, before, setting.value);
        if (!open) history.commit();
        return changed;
    }

    private void reset(Setting setting) {
        if (setting.mirrored()) return;
        if (change(setting, setting.def, null)) status(setting.label + " reset to " + setting.format(setting.value), TEXT_2);
    }

    // Every setting `which` takes back to its default.
    private void resetMany(Predicate<Setting> which, String label) {
        Map<Setting, Double> values = new LinkedHashMap<>();
        for (Setting setting : SpectraSettings.SETTINGS) {
            if (!setting.mirrored() && which.test(setting)) {
                values.put(setting, setting.def);
            }
        }
        int changed = apply(values, label);
        status(changed == 0 ? "Already at defaults" : label + " · Ctrl+Z undoes", TEXT_2);
    }

    private int apply(Map<Setting, Double> values, String label) {
        history.commit();
        history.begin(label, null);
        int changed = 0;
        // Set as a whole: a window or range may only hold together once all of
        // it is in.
        SpectraSettings.beginBatch();
        try {
            for (Map.Entry<Setting, Double> entry : values.entrySet()) {
                Setting setting = entry.getKey();
                double before = setting.value;
                if (SpectraSettings.set(setting, entry.getValue())) {
                    history.record(setting, before, setting.value);
                    changed++;
                }
            }
        } finally {
            SpectraSettings.endBatch();
        }
        history.commit();
        return changed;
    }

    private void undo() {
        dragSetting = null; // an undo mid-drag ends the drag; its step is what is undone
        String label = history.undo();
        status(label == null ? "Nothing to undo" : "Undid " + label, label == null ? TEXT_3 : TEXT_2);
    }

    private void redo() {
        dragSetting = null;
        String label = history.redo();
        status(label == null ? "Nothing to redo" : "Redid " + label, label == null ? TEXT_3 : TEXT_2);
    }

    private void status(String text, int color) {
        status = text == null ? "" : text;
        statusColor = color;
        statusUntil = System.currentTimeMillis() + STATUS_MILLIS;
    }

    private void clickSound() {
        try { AbstractWidget.playButtonClickSound(minecraft.getSoundManager()); } catch (Throwable ignored) { }
    }

    private void endAb() {
        if (abKey == -1 && !SpectraSettings.reference()) return;
        abKey = -1;
        SpectraSettings.setReference(false);
    }

    // ------------------------------------------------------- value editing

    private void startEdit(Slider slider, Item item) {
        if (slider.locked()) return;
        editing = slider;
        editingItem = item;
        valueEditor.setVisible(true);
        valueEditor.setValue(slider.zeroLabel != null && slider.value == 0 ? slider.zeroLabel : slider.bare(slider.value));
        setFocused(valueEditor);
        valueEditor.moveCursorToEnd(false);
        valueEditor.setHighlightPos(0);
        reveal(items.indexOf(item));
    }

    private void cancelEdit() {
        editing = null;
        editingItem = null;
        valueEditor.setVisible(false);
        setFocused(null);
    }

    private void commitEdit(boolean quiet) {
        Slider slider = editing;
        if (slider == null) return;
        String text = valueEditor.getValue().strip().toLowerCase(Locale.ROOT).replace(',', '.');
        double parsed;
        if (slider.zeroLabel != null && (text.startsWith("auto") || text.equals(slider.zeroLabel.toLowerCase(Locale.ROOT)))) {
            parsed = 0;
        } else {
            String number = text.replace("nits", "").replace("×", "").replace("x", "").strip();
            try {
                parsed = Double.parseDouble(number);
            } catch (NumberFormatException invalid) {
                parsed = Double.NaN;
            }
        }
        if (Double.isNaN(parsed) || Double.isInfinite(parsed)) {
            if (quiet) {
                cancelEdit();
            } else {
                status("Not a number: " + valueEditor.getValue(), DANGER);
            }
            return;
        }
        cancelEdit();
        boolean limited = slider.zeroLabel != null && parsed <= 0 ? parsed < 0
            : parsed < slider.hardMin || parsed > slider.hardMax;
        double wanted = slider.sanitize(parsed);
        change(slider, wanted, null);
        // A value can also stop at a partner setting (a window's other edge).
        if (!quiet && (limited || slider.value != wanted)) {
            status(slider.label + " limited to " + slider.format(slider.value), WARN);
        }
    }

    // -------------------------------------------------------------- presets

    private void togglePresets() {
        presetsOpen = !presetsOpen;
        if (presetsOpen) refreshPresets();
    }

    private void refreshPresets() {
        presets = SpectraPresets.list();
        presetTips = new String[presets.size()][];
        for (int i = 0; i < presetTips.length; i++) {
            String name = presets.get(i).name();
            presetTips[i] = new String[] {"Load " + name, "Overwrite " + name + " with the current look",
                "Click again to overwrite " + name, "Delete " + name, "Click again to delete " + name};
        }
        confirmName = null;
        layoutPopup();
    }

    private String presetName(int index) {
        return index >= 0 && index < presets.size() ? presets.get(index).name() : "";
    }

    // Overwrite and delete take a second click on the same button within
    // CONFIRM_MILLIS; true on that second click.
    private boolean confirmed(int action, int index) {
        String name = presetName(index);
        if (name.isEmpty()) return false;
        long now = System.currentTimeMillis();
        if (action == confirmAction && name.equals(confirmName) && now <= confirmUntil) {
            confirmName = null;
            return true;
        }
        confirmAction = action;
        confirmName = name;
        confirmUntil = now + CONFIRM_MILLIS;
        return false;
    }

    private void loadPreset(int index) {
        if (index < 0 || index >= presets.size()) return;
        SpectraPresets.Preset preset = presets.get(index);
        int[] invalid = new int[1];
        Map<Setting, Double> values = SpectraPresets.read(preset, invalid);
        if (values == null) {
            status("Could not read " + preset.name(), DANGER);
            return;
        }
        loadValues(values, preset.name(), invalid[0]);
    }

    private void loadValues(Map<Setting, Double> values, String name, int invalid) {
        apply(values, "Load " + name);
        SpectraSettings.resendRenderer();
        status("Loaded " + name + (invalid > 0 ? " · " + invalid + " invalid entries skipped" : ""), invalid > 0 ? WARN : GOOD);
    }

    private void savePreset(String name, boolean overwrite) {
        if (SpectraPresets.save(name)) {
            status((overwrite ? "Overwrote " : "Saved ") + name, GOOD);
            refreshPresets();
        } else {
            status("Could not save " + name, DANGER);
        }
    }

    private void deletePreset(int index) {
        if (index < 0 || index >= presets.size()) return;
        SpectraPresets.Preset preset = presets.get(index);
        if (SpectraPresets.delete(preset)) status("Deleted " + preset.name(), TEXT_2);
        else status("Could not delete " + preset.name(), DANGER);
        refreshPresets();
    }

    private void exportAll() {
        String name = SpectraPresets.export();
        if (name == null) {
            status("Could not export the settings", DANGER);
            return;
        }
        status("Exported to " + name + ".json", GOOD);
        refreshPresets();
    }

    private void openPrompt() {
        promptOpen = true;
        promptError = "";
        promptBox.setVisible(true);
        promptBox.setValue("");
        setFocused(promptBox);
    }

    private void closePrompt() {
        promptOpen = false;
        promptBox.setVisible(false);
        setFocused(null);
    }

    private void submitPrompt() {
        String name = promptBox.getValue().strip();
        String problem = SpectraPresets.validate(name);
        if (problem == null && SpectraPresets.exists(name)) problem = "Exists; use Save on its row to overwrite it";
        if (problem != null) {
            promptError = problem;
            return;
        }
        closePrompt();
        savePreset(name, false);
    }
}
