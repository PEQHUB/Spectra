package renderer.client.bench;

import java.util.ArrayList;
import java.util.List;

// One of everything vanilla draws in a world that is not terrain, in rows on a floor in the
// sky over the standard world's spawn, each row held still and shot from its south side: what
// the trace and vanilla over it show, against the same route under vanilla's own renderer
// (tools/bench.ps1 -VanillaReference). Nothing moves by itself: mobs have no AI, what falls
// or flies has no gravity.
final class BenchCoverage {
    private BenchCoverage() {}

    private static final int FLOOR_Y = 150;
    private static final int WEST_X = -66;
    private static final int NORTH_Z = 20;
    private static final int PER_ROW = 12;
    private static final int ACROSS = 3;
    private static final int DOWN = 6;
    private static final String MOB = "NoAI:1b,Silent:1b,PersistenceRequired:1b,Invulnerable:1b,Rotation:[0f,0f]";
    private static final String STILL = "NoGravity:1b,Silent:1b,Invulnerable:1b";

    private static final String GLINT = "\"minecraft:enchantment_glint_override\":1b";

    private static final class Scene {
        final List<String> commands = new ArrayList<>();
        final List<int[]> cracks = new ArrayList<>();
        int placed;

        int x() {
            return WEST_X + placed % PER_ROW * ACROSS;
        }

        int z() {
            return NORTH_Z + placed / PER_ROW * DOWN;
        }

        void newRow() {
            if (placed % PER_ROW != 0) {
                placed += PER_ROW - placed % PER_ROW;
            }
        }

        // A block entity's block on the floor, facing the camera where it has a facing.
        void block(String state) {
            at(0, 1, 0, state);
            placed++;
        }

        void at(int dx, int dy, int dz, String state) {
            commands.add("setblock " + (x() + dx) + " " + (FLOOR_Y + dy) + " " + (z() + dz) + " " + state);
        }

        void entity(String type, double dy, String nbt) {
            entityAt(type, 0.5, dy, 0.5, nbt);
            placed++;
        }

        void entityAt(String type, double dx, double dy, double dz, String nbt) {
            commands.add("summon " + type + " " + (x() + dx) + " " + (FLOOR_Y + dy) + " " + (z() + dz) + " {" + nbt + "}");
        }

        void mob(String type, String nbt) {
            entity(type, 1.0, nbt.isEmpty() ? MOB : MOB + "," + nbt);
        }

        // A thrown or dropped thing, hung a block over the floor.
        void still(String type, String nbt) {
            entity(type, 2.0, nbt.isEmpty() ? STILL : STILL + "," + nbt);
        }

        void item(String id, String components) {
            still("minecraft:item", "Age:-32768s,PickupDelay:32767s,Item:{id:\"" + id + "\",count:1" + components + "}");
        }

        // A block on the floor, breaking.
        void cracked(String state) {
            cracks.add(new int[] {x(), FLOOR_Y + 1, z()});
            block(state);
        }
    }

    // A stack with a glint: its components, then any others.
    private static String shiny(String id, String... components) {
        return "{id:\"" + id + "\",count:1,components:{" + GLINT + (components.length == 0 ? "" : "," + components[0]) + "}}";
    }

    private static Scene scene() {
        Scene s = new Scene();
        int rows = 12;
        s.commands.add("fill " + (WEST_X - 3) + " " + FLOOR_Y + " " + (NORTH_Z - 3) + " " + (WEST_X + PER_ROW * ACROSS) + " "
            + FLOOR_Y + " " + (NORTH_Z + rows * DOWN) + " minecraft:smooth_stone");

        // Chests, boxes and heads.
        s.block("minecraft:chest[facing=south]");
        s.block("minecraft:trapped_chest[facing=south]");
        s.block("minecraft:ender_chest[facing=south]");
        s.block("minecraft:copper_chest[facing=south]");
        s.block("minecraft:shulker_box");
        s.block("minecraft:purple_shulker_box");
        s.block("minecraft:skeleton_skull[rotation=0]");
        s.block("minecraft:wither_skeleton_skull[rotation=0]");
        s.block("minecraft:zombie_head[rotation=0]");
        s.block("minecraft:creeper_head[rotation=0]");
        s.block("minecraft:piglin_head[rotation=0]");
        s.block("minecraft:dragon_head[rotation=0]");

        // Signs with their text, banners with their patterns, beds.
        s.block("minecraft:oak_sign[rotation=0]{front_text:{messages:[\"Oak sign\",\"second line\",\"third\",\"fourth\"]}}");
        s.block("minecraft:crimson_sign[rotation=0]{front_text:{has_glowing_text:1b,color:\"yellow\",messages:[\"Glowing\",\"text\",\"\",\"\"]}}");
        s.at(0, 1, -1, "minecraft:stone");
        s.at(0, 2, -1, "minecraft:stone");
        s.at(0, 2, 0, "minecraft:spruce_wall_sign[facing=south]{front_text:{messages:[\"Wall\",\"sign\",\"\",\"\"]}}");
        s.at(0, 1, 0, "minecraft:cherry_wall_hanging_sign[facing=east]{front_text:{messages:[\"Wall\",\"hanging\",\"\",\"\"]}}");
        s.placed++;
        s.at(0, 3, 0, "minecraft:stone");
        s.at(0, 2, 0, "minecraft:birch_hanging_sign[rotation=0,attached=false]{front_text:{messages:[\"Hanging\",\"sign\",\"\",\"\"]}}");
        s.placed++;
        s.block("minecraft:white_banner[rotation=0]");
        s.block("minecraft:white_banner[rotation=0]{patterns:[{pattern:\"minecraft:stripe_top\",color:\"red\"},{pattern:\"minecraft:cross\",color:\"blue\"},{pattern:\"minecraft:border\",color:\"black\"}]}");
        s.at(0, 3, -1, "minecraft:stone");
        s.at(0, 3, 0, "minecraft:red_wall_banner[facing=south]{patterns:[{pattern:\"minecraft:creeper\",color:\"yellow\"}]}");
        s.placed++;
        s.at(0, 1, -1, "minecraft:red_bed[facing=north,part=head]");
        s.block("minecraft:red_bed[facing=north,part=foot]");
        s.at(0, 1, -1, "minecraft:blue_bed[facing=east,part=foot]");
        s.block("minecraft:blue_bed[facing=east,part=head]");
        s.block("minecraft:decorated_pot[facing=south]");
        s.block("minecraft:decorated_pot[facing=north]{sherds:[\"minecraft:angler_pottery_sherd\",\"minecraft:blade_pottery_sherd\",\"minecraft:brick\",\"minecraft:heart_pottery_sherd\"]}");
        s.newRow();

        // What animates by itself, what holds an item or an entity, beams and portals.
        s.block("minecraft:enchanting_table");
        s.block("minecraft:lectern[facing=south,has_book=true]{Book:{id:\"minecraft:written_book\",count:1}}");
        s.block("minecraft:bell[attachment=floor,facing=south]");
        s.block("minecraft:conduit[waterlogged=false]");
        s.block("minecraft:campfire[facing=south,lit=true]{Items:[{Slot:0b,id:\"minecraft:beef\",count:1},{Slot:1b,id:\"minecraft:potato\",count:1},{Slot:2b,id:\"minecraft:cod\",count:1},{Slot:3b,id:\"minecraft:chicken\",count:1}]}");
        s.block("minecraft:soul_campfire[facing=south,lit=true]{Items:[{Slot:0b,id:\"minecraft:rabbit\",count:1}]}");
        s.block("minecraft:spawner{SpawnData:{entity:{id:\"minecraft:pig\"}}}");
        s.block("minecraft:trial_spawner{spawn_data:{entity:{id:\"minecraft:zombie\"}}}");
        s.block("minecraft:vault");
        s.block("minecraft:oak_shelf[facing=south,powered=true,side_chain=unconnected]{Items:[{Slot:0b,id:\"minecraft:apple\",count:1},{Slot:1b,id:\"minecraft:diamond_block\",count:1},{Slot:2b,id:\"minecraft:shield\",count:1}]}");
        s.block("minecraft:copper_golem_statue[facing=south]");
        s.block("minecraft:suspicious_sand[dusted=2]{item:{id:\"minecraft:diamond\",count:1}}");
        s.commands.add("fill " + (s.x() - 1) + " " + FLOOR_Y + " " + (s.z() - 1) + " " + (s.x() + 1) + " " + FLOOR_Y + " "
            + (s.z() + 1) + " minecraft:iron_block");
        s.block("minecraft:beacon");
        s.block("minecraft:end_gateway{Age:0L}");
        s.block("minecraft:end_portal");
        s.at(0, 1, 0, "minecraft:piston[facing=up]");
        s.at(0, 2, 0, "minecraft:oak_planks");
        s.at(1, 1, 0, "minecraft:redstone_block");
        s.placed++;
        s.block("minecraft:structure_block[mode=save]{mode:\"SAVE\",posX:1,posY:0,posZ:1,sizeX:2,sizeY:2,sizeZ:2,showboundingbox:1b}");
        s.newRow();

        // Items: flat, as a block, with a special model, enchanted, seen through.
        s.item("minecraft:apple", "");
        s.item("minecraft:diamond_block", "");
        s.item("minecraft:white_stained_glass", "");
        s.item("minecraft:golden_apple", ",components:{\"minecraft:enchantment_glint_override\":1b}");
        s.item("minecraft:shield", "");
        s.item("minecraft:trident", "");
        s.item("minecraft:chest", "");
        s.item("minecraft:player_head", "");
        s.item("minecraft:white_banner", "");
        s.item("minecraft:grass_block", "");
        s.item("minecraft:leather_chestplate", ",components:{\"minecraft:dyed_color\":3949738}");
        s.item("minecraft:compass", "");
        s.commands.add("gamerule entity_drops false");
        s.newRow();

        // Frames, paintings and displays.
        s.at(0, 2, -1, "minecraft:stone");
        s.entityAt("minecraft:item_frame", 0.5, 2.5, 0.0, "Facing:3b,Item:{id:\"minecraft:apple\",count:1}");
        s.placed++;
        s.at(0, 2, -1, "minecraft:stone");
        s.entityAt("minecraft:glow_item_frame", 0.5, 2.5, 0.0, "Facing:3b,Item:{id:\"minecraft:diamond_block\",count:1}");
        s.placed++;
        s.at(0, 2, -1, "minecraft:stone");
        s.entityAt("minecraft:item_frame", 0.5, 2.5, 0.0, "Facing:3b,Item:{id:\"minecraft:filled_map\",count:1,components:{\"minecraft:map_id\":0}}");
        s.placed++;
        s.commands.add("fill " + (s.x() - 1) + " " + (FLOOR_Y + 1) + " " + (s.z() - 1) + " " + (s.x() + 1) + " " + (FLOOR_Y + 3)
            + " " + (s.z() - 1) + " minecraft:stone");
        s.entityAt("minecraft:painting", 0.5, 2.5, 0.0, "facing:3b,variant:\"minecraft:kebab\"");
        s.placed++;
        s.entity("minecraft:armor_stand", 1.0, MOB + ",ShowArms:1b,CustomName:\"Named stand\",CustomNameVisible:1b,"
            + "equipment:{mainhand:{id:\"minecraft:diamond_sword\",count:1},head:{id:\"minecraft:iron_helmet\",count:1},"
            + "chest:{id:\"minecraft:diamond_chestplate\",count:1}}");
        s.entity("minecraft:block_display", 1.0, "block_state:\"minecraft:oak_log\"");
        s.entity("minecraft:item_display", 2.0, "item:{id:\"minecraft:diamond\",count:1}");
        s.entity("minecraft:text_display", 2.0, "text:\"Text display\",billboard:\"center\"");
        s.entity("minecraft:falling_block", 1.0, STILL + ",Time:1,BlockState:\"minecraft:sand\"");
        s.entity("minecraft:falling_block", 1.0, STILL + ",Time:1,BlockState:\"minecraft:anvil\"");
        s.entity("minecraft:tnt", 1.0, "NoGravity:1b,fuse:32000s");
        s.entity("minecraft:end_crystal", 1.0, "ShowBottom:1b,beam_target:[I;" + (s.x() - 3) + "," + (FLOOR_Y + 6) + "," + s.z() + "]");
        s.newRow();

        // Vehicles, and what vehicles carry.
        s.entity("minecraft:minecart", 1.0, STILL);
        s.entity("minecraft:chest_minecart", 1.0, STILL);
        s.entity("minecraft:tnt_minecart", 1.0, STILL);
        s.entity("minecraft:furnace_minecart", 1.0, STILL);
        s.entity("minecraft:hopper_minecart", 1.0, STILL);
        s.entity("minecraft:spawner_minecart", 1.0, STILL);
        s.entity("minecraft:oak_boat", 1.0, STILL);
        s.entity("minecraft:oak_chest_boat", 1.0, STILL);
        s.entity("minecraft:bamboo_raft", 1.0, STILL);
        s.at(0, 1, -2, "minecraft:oak_fence");
        s.mob("minecraft:cow", "leash:[I;" + s.x() + "," + (FLOOR_Y + 1) + "," + (s.z() - 2) + "]");
        s.mob("minecraft:pig", "CustomName:\"Named pig\",CustomNameVisible:1b");
        s.mob("minecraft:pig", "Fire:32000s");
        s.newRow();

        // What flies.
        s.still("minecraft:arrow", "pickup:0b,life:-32768s");
        s.still("minecraft:spectral_arrow", "pickup:0b,life:-32768s");
        s.still("minecraft:trident", "pickup:0b");
        s.still("minecraft:snowball", "Item:{id:\"minecraft:snowball\",count:1}");
        s.still("minecraft:ender_pearl", "Item:{id:\"minecraft:ender_pearl\",count:1}");
        s.still("minecraft:firework_rocket", "Life:0,LifeTime:32000");
        s.still("minecraft:small_fireball", "");
        s.still("minecraft:wither_skull", "");
        s.still("minecraft:dragon_fireball", "");
        s.still("minecraft:shulker_bullet", "");
        s.still("minecraft:wind_charge", "");
        s.still("minecraft:experience_orb", "Value:20s,Age:-32768s");
        s.newRow();

        // Mobs: plain and with layers, with what they hold and wear, their glow and overlays.
        s.mob("minecraft:sheep", "Color:14b");
        s.mob("minecraft:villager", "");
        s.mob("minecraft:zombie", "equipment:{mainhand:{id:\"minecraft:iron_sword\",count:1}}");
        s.mob("minecraft:skeleton", "equipment:{mainhand:{id:\"minecraft:bow\",count:1}}");
        s.mob("minecraft:creeper", "powered:1b");
        s.mob("minecraft:spider", "");
        s.mob("minecraft:enderman", "carriedBlockState:\"minecraft:grass_block\"");
        s.mob("minecraft:iron_golem", "");
        s.mob("minecraft:snow_golem", "");
        s.mob("minecraft:slime", "Size:2");
        s.mob("minecraft:mooshroom", "");
        s.mob("minecraft:zombie", "Glowing:1b");
        s.newRow();

        s.mob("minecraft:blaze", "");
        s.mob("minecraft:shulker", "");
        s.mob("minecraft:guardian", "");
        s.mob("minecraft:horse", "equipment:{saddle:{id:\"minecraft:saddle\",count:1},body:{id:\"minecraft:diamond_horse_armor\",count:1}}");
        s.mob("minecraft:wolf", "CollarColor:14b,Owner:[I;1,2,3,4]");
        s.mob("minecraft:allay", "");
        s.mob("minecraft:axolotl", "");
        s.mob("minecraft:glow_squid", "");
        s.mob("minecraft:warden", "");
        s.mob("minecraft:copper_golem", "");
        s.mob("minecraft:mannequin", "description:\"Mannequin\",hide_description:0b");
        s.mob("minecraft:evoker", "");
        s.newRow();

        s.mob("minecraft:wither", "");
        s.placed += 2;
        s.mob("minecraft:ghast", "");
        s.placed += 2;
        s.mob("minecraft:ender_dragon", "");
        s.newRow();

        // Enchanted, on what vanilla draws its glint on; and what breaks.
        s.item("minecraft:diamond_sword", ",components:{" + GLINT + "}");
        s.item("minecraft:enchanted_book", "");
        s.item("minecraft:diamond_block", ",components:{" + GLINT + "}");
        s.item("minecraft:compass", ",components:{" + GLINT + "}");
        s.item("minecraft:white_stained_glass", ",components:{" + GLINT + "}");
        s.entity("minecraft:armor_stand", 1.0, MOB + ",ShowArms:1b,equipment:{mainhand:" + shiny("minecraft:diamond_sword")
            + ",head:" + shiny("minecraft:diamond_helmet") + ",chest:" + shiny("minecraft:diamond_chestplate")
            + ",legs:" + shiny("minecraft:diamond_leggings") + ",feet:" + shiny("minecraft:diamond_boots") + "}");
        String trim = "\"minecraft:trim\":{pattern:\"minecraft:coast\",material:\"minecraft:gold\"}";
        s.entity("minecraft:armor_stand", 1.0, MOB + ",ShowArms:1b,equipment:{offhand:"
            + shiny("minecraft:shield", "\"minecraft:base_color\":\"blue\",\"minecraft:banner_patterns\":[{pattern:\"minecraft:cross\",color:\"red\"}]")
            + ",chest:" + shiny("minecraft:iron_chestplate", trim) + ",legs:" + shiny("minecraft:iron_leggings", trim) + "}");
        s.entity("minecraft:armor_stand", 1.0, MOB + ",ShowArms:1b,equipment:{chest:" + shiny("minecraft:elytra") + "}");
        s.mob("minecraft:zombie", "equipment:{head:" + shiny("minecraft:golden_helmet") + ",chest:" + shiny("minecraft:golden_chestplate") + "}");
        s.at(0, 2, -1, "minecraft:stone");
        s.entityAt("minecraft:item_frame", 0.5, 2.5, 0.0, "Facing:3b,Item:{id:\"minecraft:enchanted_book\",count:1}");
        s.placed++;
        s.cracked("minecraft:stone");
        s.cracked("minecraft:chest[facing=south]");
        return s;
    }

    static List<BenchRoute.Step> route() {
        Scene s = scene();
        List<BenchRoute.Step> steps = new ArrayList<>();
        steps.add(new BenchRoute.Settle("spawn", 100));
        steps.add(new BenchRoute.Commands("coverage", s.commands));
        double middle = WEST_X + (PER_ROW - 1) * ACROSS * 0.5 + 0.5;
        int rows = (s.placed - 1) / PER_ROW + 1;
        // A beacon's beam takes up to 4 s to show: the first view waits for it.
        steps.add(new BenchRoute.Place("coverage", middle, FLOOR_Y + 7.0, NORTH_Z + 22.0, 180.0f, 22.0f));
        steps.add(new BenchRoute.Turn("coverage", 0.0f, 5.0));
        for (int row = 0; row < rows; row++) {
            steps.add(new BenchRoute.Place("coverage", middle, FLOOR_Y + 5.0, NORTH_Z + row * DOWN + 17.0, 180.0f, 14.0f));
            steps.add(new BenchRoute.Settle("row-" + row, 20));
        }
        // The last row closer, breaking as it is shot (what breaks and is not told again stops
        // after 20 s), the world border, then the night and what changes how it looks.
        for (int[] crack : s.cracks) {
            steps.add(new BenchRoute.Crack("coverage", crack[0], crack[1], crack[2], 6));
        }
        steps.add(new BenchRoute.Place("coverage", middle - 10.0, FLOOR_Y + 3.0, NORTH_Z + (rows - 1) * DOWN + 6.0, 180.0f, 10.0f));
        steps.add(new BenchRoute.Settle("enchanted-items", 20));
        steps.add(new BenchRoute.Place("coverage", middle + 8.0, FLOOR_Y + 3.0, NORTH_Z + (rows - 1) * DOWN + 6.0, 180.0f, 10.0f));
        steps.add(new BenchRoute.Settle("enchanted-worn", 20));
        steps.add(new BenchRoute.Commands("coverage", List.of(
            "worldborder center " + middle + " " + (NORTH_Z + 10), "worldborder set 30")));
        steps.add(new BenchRoute.Place("coverage", middle, FLOOR_Y + 5.0, NORTH_Z + 20.0, 180.0f, 14.0f));
        steps.add(new BenchRoute.Settle("border", 20));
        steps.add(new BenchRoute.Commands("coverage", List.of("worldborder set 59999968", "time set midnight")));
        steps.add(new BenchRoute.Settle("midnight", 40));
        steps.add(new BenchRoute.Commands("coverage", List.of("effect give @a minecraft:night_vision 999 0 true")));
        steps.add(new BenchRoute.Settle("night-vision", 20));
        steps.add(new BenchRoute.Commands("coverage", List.of("effect clear @a", "time set noon", "effect give @a minecraft:blindness 999 0 true")));
        steps.add(new BenchRoute.Settle("blindness", 40));
        steps.add(new BenchRoute.Commands("coverage", List.of("effect clear @a", "effect give @a minecraft:darkness 999 0 true")));
        steps.add(new BenchRoute.Settle("darkness", 40));
        // The other dimensions, from a floor of their own.
        steps.add(new BenchRoute.Commands("coverage", List.of("effect clear @a", "execute in minecraft:the_nether run tp @a 0.5 120 0.5")));
        steps.add(new BenchRoute.Place("coverage", 0.5, 120.0, 0.5, 180.0f, 20.0f));
        steps.add(new BenchRoute.Settle("nether", 400));
        steps.add(new BenchRoute.Commands("coverage", List.of("execute in minecraft:the_end run tp @a 0.5 90 0.5")));
        steps.add(new BenchRoute.Place("coverage", 0.5, 90.0, 0.5, 180.0f, 10.0f));
        steps.add(new BenchRoute.Settle("end", 400));
        return steps;
    }
}
