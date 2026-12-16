package renderer.client.cem;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Map;

/**
 * OptiFine's part names for each entity model (OptiFineDoc cem_model.txt)
 * against the names of the parts Minecraft 26.4 bakes, where they differ
 * ("leg1=right_hind_leg"). A model with no entry names its parts as
 * Minecraft does. The pairs follow Entity Model Features' OptiFine mappings
 * for Minecraft 26.x (Traben-0/Entity_Model_Features, EMFModelMappings, its
 * "MC >= 26.1" branches), which track OptiFine; a rabbit's leg groups also
 * answer to front_legs and back_legs, as Patrix names them.
 */
final class CemPartNames {
    private static final Map<String, Map<String, String>> MODELS = new HashMap<>();

    private CemPartNames() {}

    /**
     * The OptiFine names of a model's parts and the parts they name, in
     * order; null when the model has no entry. A model OptiFine falls back
     * from (a baby, a boat of one wood) takes the entry of the model it
     * falls back to, an armour layer the biped's.
     */
    static Map<String, String> of(String model) {
        for (String name = model; name != null; name = CemModels.fallback(name)) {
            Map<String, String> names = MODELS.get(name);
            if (names != null) {
                return names;
            }
        }
        for (String suffix : new String[] {"_boots", "_chestplate", "_helmet", "_leggings"}) {
            if (model.endsWith(suffix)) {
                return MODELS.get("helmet");
            }
        }
        return null;
    }

    private static void add(String pairs, String... models) {
        Map<String, String> names = new LinkedHashMap<>();
        for (String pair : pairs.split(" ")) {
            int equals = pair.indexOf('=');
            names.put(equals < 0 ? pair : pair.substring(0, equals), equals < 0 ? pair : pair.substring(equals + 1));
        }
        for (String model : models) {
            MODELS.put(model, names);
        }
    }

    static {
        add("body head left_arm left_wing right_arm right_wing",
            "allay", "vex");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body cube front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear left_ear_cube right_ear right_ear_cube tail",
            "armadillo");
        add("base=base_plate body head headwear=hat left=left_body_stick left_arm left_leg right=right_body_stick right_arm right_leg waist=shoulder_stick",
            "armor_stand", "armor_stand_small");
        add("back cross_1 cross_2",
            "arrow", "spectral_arrow");
        add("body head left_gills leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg right_gills tail top_gills",
            "axolotl", "axolotl_baby");
        add("slate=flag stand=pole top=bar",
            "banner");
        add("body feet head left_wing outer_left_wing=left_wing_tip outer_right_wing=right_wing_tip right_wing",
            "bat");
        add("foot=main leg3=left_leg leg4=right_leg",
            "bed_foot");
        add("head=main leg1=left_leg leg2=right_leg",
            "bed_head");
        add("back_legs body=bone front_legs left_antenna left_wing middle_legs right_antenna right_wing stinger torso=body",
            "bee");
        add("back_legs body=bone front_legs left_wing middle_legs right_wing stinger torso=body",
            "bee_baby");
        add("cross_1 cross_2",
            "bee_stinger");
        add("base=bell_base body=bell_body",
            "bell");
        add("head stick1=part0 stick10=part9 stick11=part10 stick12=part11 stick2=part1 stick3=part2 stick4=part3 stick5=part4 stick6=part5 stick7=part6 stick8=part7 stick9=part8",
            "blaze");
        add("back bottom front left paddle_left=left_paddle paddle_right=right_paddle right",
            "boat");
        add("water_patch",
            "boat_water_patch");
        add("body head headwear=hat left_arm left_leg right_arm right_leg",
            "bogged", "bogged_outer", "boots", "boots_baby", "chestplate", "chestplate_baby", "drowned", "drowned_baby", "drowned_baby_outer", "drowned_outer", "enderman", "giant", "helmet", "helmet_baby", "husk", "husk_baby", "inner_armor", "leggings", "outer_armor", "parched", "skeleton", "stray", "stray_outer", "wither_skeleton", "zombie", "zombie_baby", "zombie_pigman", "zombie_villager", "zombie_villager_baby");
        add("book_spine=seam cover_left=right_lid cover_right=left_lid flipping_page_left=flip_page2 flipping_page_right=flip_page1 pages_left=right_pages pages_right=left_pages",
            "book");
        add("body head rods wind_body wind_bottom wind_middle=wind_mid wind_top",
            "breeze", "breeze_eyes", "breeze_wind");
        add("charge=wind_charge core=projectile cube1=cube_r1 cube2=cube_r2 wind",
            "breeze_wind_charge", "wind_charge");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head hump left_ear right_ear tail",
            "camel", "camel_husk");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear right_ear tail",
            "camel_baby");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body bridle front_left_leg=left_front_leg front_right_leg=right_front_leg head hump left_ear reins right_ear saddle tail",
            "camel_baby_saddle", "camel_husk_baby_saddle", "camel_husk_saddle", "camel_saddle");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head tail=tail1 tail2",
            "cat", "cat_baby", "cat_baby_collar", "cat_collar", "ocelot", "ocelot_baby");
        add("body=body1 head leg1=right_hind_leg leg2=left_hind_leg leg3=right_middle_hind_leg leg4=left_middle_hind_leg leg5=right_middle_front_leg leg6=left_middle_front_leg leg7=right_front_leg leg8=left_front_leg neck=body0",
            "cave_spider", "spider");
        add("base=bottom knob=lock lid",
            "chest", "chest_left", "chest_right", "double_chest_left", "double_chest_right", "ender_chest", "ender_double_chest_left", "ender_double_chest_right", "trapped_chest", "trapped_chest_left", "trapped_chest_right", "trapped_double_chest_left", "trapped_double_chest_right");
        add("back bottom chest_base=chest_bottom chest_knob=chest_lock chest_lid front left paddle_left=left_paddle paddle_right=right_paddle right",
            "chest_boat");
        add("back bottom front left right",
            "chest_minecart", "command_block_minecart", "furnace_minecart", "hopper_minecart", "minecart", "spawner_minecart", "tnt_minecart");
        add("bottom chest_base=chest_bottom chest_knob=chest_lock chest_lid paddle_left=left_paddle paddle_right=right_paddle",
            "chest_raft");
        add("bill=beak body chin=red_thing head left_leg left_wing right_leg right_wing",
            "chicken", "cold_chicken", "warm_chicken");
        add("body left_leg left_wing right_leg right_wing",
            "chicken_baby", "cold_chicken_baby", "warm_chicken_baby");
        add("body fin_back=top_fin fin_left=left_fin fin_right=right_fin head nose tail=tail_fin",
            "cod");
        add("body head leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg",
            "cold_cow", "cold_cow_baby", "cold_pig", "cold_pig_baby", "cow", "cow_baby", "creeper", "creeper_charge", "mooshroom", "mooshroom_baby", "panda", "panda_baby", "pig", "pig_baby", "pig_baby_saddle", "pig_saddle", "polar_bear", "polar_bear_baby", "sheep", "sheep_baby", "sheep_baby_wool", "sheep_baby_wool_undercoat", "sheep_wool", "sheep_wool_undercoat", "turtle_baby", "warm_cow", "warm_cow_baby", "warm_pig", "warm_pig_baby");
        add("cage=shell",
            "conduit_cage");
        add("eye",
            "conduit_eye");
        add("base=shell",
            "conduit_shell");
        add("wind",
            "conduit_wind");
        add("bottom neck top",
            "decorated_pot_base");
        add("back front left right",
            "decorated_pot_sides");
        add("back_fin body head left_fin right_fin tail tail_fin",
            "dolphin", "dolphin_baby");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_chest left_ear mane mouth=upper_mouth neck=head_parts right_chest right_ear tail",
            "donkey", "mule");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_chest left_ear neck=head_parts right_chest right_ear tail",
            "donkey_baby", "mule_baby");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head headpiece=head_saddle left_bit=left_saddle_mouth left_ear left_rein=left_saddle_line mane mouth=upper_mouth neck=head_parts noseband=mouth_saddle_wrap right_bit=right_saddle_mouth right_ear right_rein=right_saddle_line saddle tail",
            "donkey_saddle", "horse_saddle", "mule_saddle", "skeleton_horse_saddle", "zombie_horse_saddle");
        add("back_left_foot=left_hind_foot back_left_leg=left_hind_leg back_left_shin=left_hind_leg_tip back_right_foot=right_hind_foot back_right_leg=right_hind_leg back_right_shin=right_hind_leg_tip body front_left_foot=left_front_foot front_left_leg=left_front_leg front_left_shin=left_front_leg_tip front_right_foot=right_front_foot front_right_leg=right_front_leg front_right_shin=right_front_leg_tip head jaw left_wing left_wing_tip neck1=neck0 neck2=neck1 neck3=neck2 neck4=neck3 neck5=neck4 right_wing right_wing_tip tail1=tail0 tail10=tail9 tail11=tail10 tail12=tail11 tail2=tail1 tail3=tail2 tail4=tail3 tail5=tail4 tail6=tail5 tail7=tail6 tail8=tail7 tail9=tail8",
            "dragon");
        add("body=head eye spine1=spike0 spine10=spike9 spine11=spike10 spine12=spike11 spine2=spike1 spine3=spike2 spine4=spike3 spine5=spike4 spine6=spike5 spine7=spike6 spine8=spike7 spine9=spike8 tail1=tail0 tail2=tail1 tail3=tail2",
            "elder_guardian", "guardian");
        add("base cube inner_glass outer_glass",
            "end_crystal");
        add("body1=segment0 body2=segment1 body3=segment2 body4=segment3",
            "endermite");
        add("arms body head headwear=hat left_arm left_leg nose right_arm right_leg",
            "evoker", "illusioner", "pillager", "vindicator");
        add("base lower_jaw upper_jaw",
            "evoker_fangs");
        add("body head leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg tail",
            "fox", "fox_baby", "wolf_baby", "wolf_baby_armor", "wolf_baby_collar");
        add("body croaking_body eyes head left_arm left_leg right_arm right_leg tongue",
            "frog");
        add("body tentacle1=tentacle0 tentacle2=tentacle1 tentacle3=tentacle2 tentacle4=tentacle3 tentacle5=tentacle4 tentacle6=tentacle5 tentacle7=tentacle6 tentacle8=tentacle7 tentacle9=tentacle8",
            "ghast", "happy_ghast", "happy_ghast_ropes");
        add("body tentacle1=tentacle0 tentacle2=tentacle1 tentacle3=tentacle2 tentacle4=tentacle3 tentacle5=tentacle4 tentacle6=tentacle5 tentacle7=tentacle6 tentacle8=tentacle7",
            "glow_squid", "glow_squid_baby", "squid", "squid_baby");
        add("body head left_horn leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg nose right_horn",
            "goat", "goat_baby");
        add("board plank",
            "hanging_sign");
        add("body inner_body tentacle1=tentacle0 tentacle2=tentacle1 tentacle3=tentacle2 tentacle4=tentacle3 tentacle5=tentacle4 tentacle6=tentacle5 tentacle7=tentacle6 tentacle8=tentacle7 tentacle9=tentacle8",
            "happy_ghast_baby", "happy_ghast_baby_ropes");
        add("body=harness goggles",
            "happy_ghast_baby_harness", "happy_ghast_harness");
        add("head",
            "head_creeper", "head_player", "head_skeleton", "head_wither_skeleton", "head_zombie", "wither_skull");
        add("head jaw",
            "head_dragon");
        add("head left_ear right_ear",
            "head_piglin");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear mane right_ear",
            "hoglin", "zoglin");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear right_ear",
            "hoglin_baby", "zoglin_baby");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear mane mouth=upper_mouth neck=head_parts right_ear tail",
            "horse", "horse_armor", "skeleton_horse", "skeleton_horse_armor", "zombie_horse", "zombie_horse_armor");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear neck=head_parts right_ear tail",
            "horse_baby", "skeleton_horse_baby", "zombie_horse_baby");
        add("body head left_arm left_leg right_arm right_leg",
            "iron_golem");
        add("knot",
            "lead_knot");
        add("body=waist left_leg right_arm right_leg",
            "leggings_baby");
        add("body chest_left=left_chest chest_right=right_chest head leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg",
            "llama", "llama_baby", "llama_baby_decor", "llama_decor", "trader_llama", "trader_llama_baby", "trader_llama_baby_decor", "trader_llama_decor");
        add("body=main",
            "llama_spit");
        add("core=inside_cube segment1=cube0 segment2=cube1 segment3=cube2 segment4=cube3 segment5=cube4 segment6=cube5 segment7=cube6 segment8=cube7",
            "magma_cube");
        add("body inner_mouth lower_mouth shell upper_mouth",
            "nautilus", "nautilus_baby", "zombie_nautilus");
        add("shell",
            "nautilus_saddle", "zombie_nautilus_saddle");
        add("body head left_leg left_wing right_leg right_wing tail",
            "parrot");
        add("body head left_wing=left_wing_base left_wing_tip right_wing=right_wing_base right_wing_tip tail=tail_base tail2=tail_tip",
            "phantom");
        add("body cloak ear head headwear=hat jacket left_arm left_ear left_leg left_pants left_sleeve right_arm right_ear right_leg right_pants right_sleeve",
            "piglin", "piglin_brute", "zombified_piglin");
        add("body ear head headwear=hat left_arm left_ear left_ear_r1 left_leg right_arm right_ear right_ear_r1 right_leg",
            "piglin_baby", "zombified_piglin_baby");
        add("body cloak ear head headwear=hat jacket left_arm left_leg left_pants left_sleeve right_arm right_leg right_pants right_sleeve",
            "player", "player_slim");
        add("cape",
            "player_cape");
        add("left_ear right_ear",
            "player_ears");
        add("body fin_left=left_blue_fin fin_right=right_blue_fin spikes_back_bottom=bottom_back_fin spikes_back_left=left_back_fin spikes_back_right=right_back_fin spikes_back_top=top_back_fin spikes_front_bottom=bottom_front_fin spikes_front_left=left_front_fin spikes_front_right=right_front_fin spikes_front_top=top_front_fin spikes_middle_bottom=bottom_middle_fin spikes_middle_top=top_middle_fin",
            "puffer_fish_big");
        add("body fin_left=left_blue_fin fin_right=right_blue_fin spikes_back_bottom=bottom_back_fin spikes_back_left=left_back_fin spikes_back_right=right_back_fin spikes_back_top=top_back_fin spikes_front_bottom=bottom_front_fin spikes_front_left=left_front_fin spikes_front_right=right_front_fin spikes_front_top=top_front_fin",
            "puffer_fish_medium");
        add("body eye_left=left_eye eye_right=right_eye fin_left=left_fin fin_right=right_fin tail=back_fin",
            "puffer_fish_small");
        add("back_legs=backlegs backlegs body front_legs=frontlegs frontlegs head left_arm=left_front_leg left_ear left_foot=left_haunch left_thigh=left_hind_leg right_arm=right_front_leg right_ear right_foot=right_haunch right_thigh=right_hind_leg tail",
            "rabbit");
        add("back_legs=backlegs backlegs body=body_r1 front_legs=frontlegs frontlegs head left_arm=left_front_leg left_ear left_foot=left_haunch left_thigh=left_hind_leg right_arm=right_front_leg right_ear right_foot=right_haunch right_thigh=right_hind_leg tail=tail_r1",
            "rabbit_baby");
        add("bottom paddle_left=left_paddle paddle_right=right_paddle",
            "raft");
        add("body head jaw=mouth leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg neck",
            "ravager");
        add("body_back body_front fin_back_1=top_front_fin fin_back_2=top_back_fin fin_left=left_fin fin_right=right_fin head tail=back_fin",
            "salmon", "salmon_large", "salmon_small");
        add("handle plate",
            "shield");
        add("base head lid",
            "shulker");
        add("base lid",
            "shulker_box");
        add("bullet=main",
            "shulker_bullet");
        add("board=root stick",
            "sign");
        add("body1=segment0 body2=segment1 body3=segment2 body4=segment3 body5=segment4 body6=segment5 body7=segment6 wing1=layer0 wing2=layer1 wing3=layer2",
            "silverfish");
        add("body=cube left_eye mouth right_eye",
            "slime");
        add("body=cube",
            "slime_outer");
        add("back_left_leg=left_hind_leg back_right_leg=right_hind_leg body bone front_left_leg=left_front_leg front_right_leg=right_front_leg head left_ear lower_beak middle_left_leg=left_mid_leg middle_right_leg=right_mid_leg nose right_ear",
            "sniffer", "sniffer_baby");
        add("body=upper_body body_bottom=lower_body head left_hand=left_arm right_hand=right_arm",
            "snow_golem");
        add("box1=box0 box2=box1",
            "spin_attack");
        add("body hair_left_bottom=left_bottom_bristle hair_left_middle=left_middle_bristle hair_left_top=left_top_bristle hair_right_bottom=right_bottom_bristle hair_right_middle=right_middle_bristle hair_right_top=right_top_bristle left_leg right_leg",
            "strider", "strider_saddle");
        add("body tail",
            "tadpole");
        add("base body=pole left_spike middle_spike right_spike",
            "trident");
        add("body fin_left=left_fin fin_right=right_fin fin_top=top_fin tail",
            "tropical_fish_a", "tropical_fish_pattern_a");
        add("body fin_bottom=bottom_fin fin_left=left_fin fin_right=right_fin fin_top=top_fin tail",
            "tropical_fish_b", "tropical_fish_pattern_b");
        add("body body2=egg_belly head leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg",
            "turtle");
        add("arms body bodywear=jacket head headwear=hat headwear2=hat_rim left_leg nose right_leg",
            "villager", "wandering_trader");
        add("arms body bodywear=bb_main head headwear=hat headwear2=hat_rim left_leg nose right_leg",
            "villager_baby");
        add("board=root",
            "wall_sign");
        add("body=bone head left_arm left_leg left_ribcage left_tendril right_arm right_leg right_ribcage right_tendril torso=body",
            "warden", "warden_bioluminescent", "warden_heart", "warden_pulsating_spots", "warden_tendrils");
        add("arms body bodywear=jacket head headwear=hat headwear2=hat_rim left_leg mole nose right_leg",
            "witch");
        add("body1=shoulders body2=ribcage body3=tail head1=center_head head2=right_head head3=left_head",
            "wither", "wither_armor");
        add("body head leg1=right_hind_leg leg2=left_hind_leg leg3=right_front_leg leg4=left_front_leg mane=upper_body tail",
            "wolf", "wolf_armor", "wolf_collar");
        add("body coral=root inner_mouth lower_mouth shell upper_mouth",
            "zombie_nautilus_coral");
    }
}
