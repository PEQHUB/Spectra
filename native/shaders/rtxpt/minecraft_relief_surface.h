// The relief surface (minecraft_relief_surface.hlsl, minecraft_relief_trace.hlsli,
// rtxpt/relief_surface.h): what its passes and the rays share with the host,
// which includes RTXPT's SampleConstantBuffer.h before it for donut::math's
// types.

#ifndef MINECRAFT_RELIEF_SURFACE_H
#define MINECRAFT_RELIEF_SURFACE_H

// What a block's quads meet of its faces' planes is kept in squares and
// columns of RELIEF_CELLS a block's edge.
#define RELIEF_CELLS 32u

// The halo: the section's 16^3 blocks and the RELIEF_HALO_SHELL-block shell
// of its 26 neighbours, RELIEF_HALO_SIDE^3 blocks: whether a face of the
// section's own is carved, and how, reads the blocks one around its block,
// and whether the face beside it across an edge is, the blocks one around
// that. For each block and face direction an entry of RELIEF_HALO_ENTRY_BYTES
// (the face's sprite; flags with the row its quad is of; how its texture
// lies on it as its shell takes it; its quad and the count of quads on it),
// then a word for each block, then each block's RELIEF_HALO_CONTACT_WORDS:
// for each of its six faces' planes, the RELIEF_CONTACT_SIDE^2 squares of the
// plane its quads meet (a bit each, two words), then the columns of cells
// along x and along z its quads span, then the height (m, as float bits) its
// fluid stands to, 0 where it holds none.
#define RELIEF_HALO_SHELL 2
#define RELIEF_HALO_SIDE 20u
#define RELIEF_HALO_BLOCKS (RELIEF_HALO_SIDE * RELIEF_HALO_SIDE * RELIEF_HALO_SIDE)
#define RELIEF_HALO_ENTRY_BYTES 32u
#define RELIEF_HALO_ENTRIES (RELIEF_HALO_BLOCKS * 6u)
#define RELIEF_CONTACT_SIDE 8u
#define RELIEF_HALO_CONTACT_WORDS 15u
#define RELIEF_HALO_FLUID_WORD 14u
#define RELIEF_HALO_BYTES (RELIEF_HALO_ENTRIES * RELIEF_HALO_ENTRY_BYTES \
    + RELIEF_HALO_BLOCKS * 4u * (1u + RELIEF_HALO_CONTACT_WORDS))
// The flags word of a halo entry: its flags in the low byte, the row (custom
// index) of the section whose quad it is above them.
#define RELIEF_ENTRY_ROW_SHIFT 8u
// The section's own blocks.
#define RELIEF_OWN_BLOCKS 4096u

// The control buffer of a section the surface is made for, its header host
// visible: a header of RELIEF_CONTROL_HEADER_WORDS words, then for each
// shell the halo block it is of, its direction above them (bits 16 on) and
// RELIEF_NAMED_FLAT where it is flat.
// The header's first words are the markers that a stage's passes ran.
#define RELIEF_CONTROL_HEADER_WORDS 16u
#define RELIEF_WORD_CLASSIFIED 0u
#define RELIEF_WORD_BUILT 1u
// The shells: the section's own faces that are carved, and the faces their
// blocks show beside them that stay flat.
#define RELIEF_WORD_SHELLS 2u
// The RELIEF_QUAD_* of all the section's quads, ORed.
#define RELIEF_WORD_QUAD_FLAGS 3u
// The section's own blocks that rest on a carved top and drop onto its
// carving (ReliefFlatCopy): a section with no face of its own to carve is
// still made for them.
#define RELIEF_WORD_DEPENDENTS 4u
// Faces of the section's own with heights that stay flat: their texture is
// laid on them as no square of whole texels, a power of two of them a side.
#define RELIEF_WORD_OMITTED 5u
// The deepest column of the section's shells, in 1/255 of the depth unit.
#define RELIEF_WORD_DEEPEST 6u
// Of the faces in the halo that would be carved near the camera, whether
// they are or are too far to show (ReliefSurfacePush.params.w): the deepest
// column of the deepest, in 1/255 of the depth unit, and 256 less that of
// the shallowest; 0 without such a face. A section is decided again only
// when the camera's move can change one of them.
#define RELIEF_WORD_HEIGHTS_MOST 7u
#define RELIEF_WORD_HEIGHTS_LEAST 8u
// Number of inside corners cut through exposed end faces. The second
// counter allocates their pairs of edge profiles during emission.
#define RELIEF_WORD_CORNERS 9u
#define RELIEF_WORD_EMITTED_CORNERS 10u
// How far past its cell of RELIEF_VIEW_CELL blocks the camera goes before
// the faces are decided from its next (blocks): a step back and forth across
// a cell's side decides nothing again.
#define RELIEF_VIEW_CELL 16
#define RELIEF_VIEW_CELL_MARGIN 4.0
#define RELIEF_CONTROL_SHELLS RELIEF_CONTROL_HEADER_WORDS
#define RELIEF_NAMED_FLAT 0x80000u
#define RELIEF_NAMED_CORNERS_SHIFT 20u
#define RELIEF_MAX_SHELLS (RELIEF_OWN_BLOCKS * 6u)
#define RELIEF_CONTROL_WORDS (RELIEF_CONTROL_SHELLS + RELIEF_MAX_SHELLS)

// A quad whose hits the any-hit shader must test: translucent, or cut out.
#define RELIEF_QUAD_ANY_HIT 2u
#define RELIEF_QUAD_TRANSLUCENT 4u

// ReliefSurfacePush.shape.z: the quads populating the halo are the section's
// own.
#define RELIEF_FLAG_OWN 2u

// How a face is carved (R2_SETTING_RELIEF_FILTER), as shader packs offer it
// for a pack's heights:
// - pixelated: a column a texel, lit by the normal map (BSL, Complementary,
//   Bliss, Photon, Solas);
// - smooth: the depths blended between the texels' centres, lit by the
//   normal map (SEUS PTGI HRR 2.1's SMOOTH_PARALLAX);
// - columns: a column a texel, its sides lit as the walls they are
//   (Complementary's and Shrimple's "Sharp").
#define RELIEF_MODE_PIXELATED 0u
#define RELIEF_MODE_SMOOTH 1u
#define RELIEF_MODE_COLUMNS 2u
// The setting's fourth way: by the texels across a block's face, columns
// below RELIEF_AUTO_SMOOTH_TEXELS and smooth from it.
#define RELIEF_FILTER_AUTO 3u
#define RELIEF_AUTO_SMOOTH_TEXELS 128u

// What rays meet (the row's sprite_records, scene/section_hit_blob.h): the
// section's shells, then their boxes, the geometry of the boxes' BLAS.
//
// A shell, RELIEF_SHELL_BYTES: a face of a block of the section's own whose
// block has carved faces. A carved face's box is its square by the deepest
// column into the block of its own and of the faces of its direction carved
// beside it, whose steps down to it it closes. A face the block shows that
// stays flat (RELIEF_SHELL_FLAT), its box its square, is cut where the
// block's carving cuts, as a block's every face is. The shells of a block lie
// in a run, by direction. a.xyz: the block's world position (ints); a.w: its
// direction (RELIEF_SHELL_DIRECTION), its block's shells (a bit per
// direction), which of its edges -u, +u, -v, +v meet the carving of the face
// of its direction beside it (a bit each), which continue into an inside
// corner (a bit each),
// log2 of the texels across its
// square, its texture's axes (u's world axis, u reversed, v's world axis, v
// reversed), whether its heights wrap past its square's edges (its texture
// tiles), its RELIEF_MODE_* and whether it is flat. b.x: its bounds' page and
// layer (texture/texture_mips.h, build_relief_bounds) and its deepest column,
// in 1/255 of the depth unit; b.y: the texel its square starts at in its
// texture (x, y; 16 bits each); b.z: its quad, and its box's floor below its
// face in 1/255 of the depth unit; b.w: a byte for each of its edges -u, +u,
// -v, +v: where it meets a carving beside it, the level below the face both
// rise or sink to at the edge, in 1/255 of the depth unit; else how far
// (1/256 m) below the block top a solid neighbour's side begins. This preserves
// exact sixteenths of a block. RELIEF_SHELL_NO_WALL where nothing is solid.
// On a continuing edge the byte is instead the perpendicular face's
// deepest column in 1/255 of the depth unit. Its last column and ours
// extend across the old block boundary to meet at a right angle.
//
// RELIEF_SHELL_TRIM: the low 24 bits of b.z are a positive offset from
// this shell in 16-byte units to a list after the boxes. Each inside
// corner at this face has two uint4s there, the two incident faces'
// EntryShellWords and the original quad with the list length above it.
#define RELIEF_CORNER_BYTES 32u
#define RELIEF_SHELL_BYTES 32u
#define RELIEF_SHELL_DIRECTION 7u
#define RELIEF_SHELL_RUN_SHIFT 3u
#define RELIEF_SHELL_LEVELS_SHIFT 9u
#define RELIEF_SHELL_EXTEND_SHIFT 13u
#define RELIEF_SHELL_SIZE_SHIFT 17u
#define RELIEF_SHELL_AXES_SHIFT 21u
#define RELIEF_SHELL_WRAPS 0x8000000u
#define RELIEF_SHELL_MODE_SHIFT 28u
#define RELIEF_SHELL_FLAT 0x40000000u
#define RELIEF_SHELL_TRIM 0x80000000u
#define RELIEF_PAGE_LAYER_MASK 0xFFFFFFu
#define RELIEF_SHELL_DEEPEST_SHIFT 24u
#define RELIEF_SHELL_QUAD_MASK 0xFFFFFFu
#define RELIEF_SHELL_FLOOR_SHIFT 24u
#define RELIEF_SHELL_NO_WALL 255u
#define RELIEF_WALL_UNITS 256.0
// How far in from an edge (m) the carving rises or sinks to meet what lies
// beyond it.
#define RELIEF_EDGE_BAND 0.125
// A box, VkAabbPositionsKHR.
#define RELIEF_BOX_BYTES 24u
// How far a shell's box reaches below its deepest column (m).
#define RELIEF_SHELL_SKIN 1.0e-3

// A halo entry, past its sprite and flags: for a face with the pack's
// heights laid on it as its shell takes them, the shell's a.w fields of the
// face alone (its direction, size, axes, wrap and mode), its b.x and b.y;
// the height of the highest full-width opaque contact on this side (byte
// 20), its quad (byte 24) and the count of quads on the face (byte 28).

// What a ray's hit on a shell carries (ReliefIntersect), in its attributes:
// x the word, the direction the surface faces with RELIEF_HIT_CURVED where it
// lies on a smooth surface, as a float that is a normal number; y the plane
// it lies on along that direction's axis (world), where it is flat.
#define RELIEF_HIT_DIRECTION 7u
#define RELIEF_HIT_CURVED 8u
#define RELIEF_HIT_WORD 0x40000000u

struct ReliefSurfacePush
{
    // The section's materials (xy) and its quads' UVs (zw), as device
    // addresses in low and high words.
    uint4 records;
    // The texture store's records (xy) and the flat BLAS's positions (zw),
    // three float3 a triangle.
    uint4 store;
    // The control buffer (xy) and the halo (zw).
    uint4 control;
    // What rays meet (xy): the shells, then their boxes. z: the shells'
    // count.
    uint4 mesh;
    // The flat BLAS's copy (xy), the carved faces' quads inactive.
    uint4 flat;
    // x: the quads of the section that populates; y: its row (custom
    // index); z: RELIEF_FLAG_*; w: the sections about the section's own the
    // halo is populated from, its own among them, a bit each: bit
    // (dy + 1) * 9 + (dz + 1) * 3 + (dx + 1) for the one dx, dy, dz away.
    uint4 shape;
    // xyz: the section's world block origin (16 * its section coordinate).
    // w: half a pixel of the camera's picture (rad), as float bits, by which
    // a face too shallow to show where it is stays flat; 0 carves them all.
    int4 origin;
    // x: the depth (m) a height map's whole range carves, as float bits;
    // y: the filter, a RELIEF_MODE_* or RELIEF_FILTER_AUTO; z: 1 where the
    // heights the loader worked out from normal maps (kTextureFlagDerivedRelief)
    // are carved too, 0 where the pack's own alone are; w: the camera's cell
    // of RELIEF_VIEW_CELL blocks less the section's own, a byte an axis (x
    // lowest), 128 more.
    uint4 params;
};

#endif // MINECRAFT_RELIEF_SURFACE_H
