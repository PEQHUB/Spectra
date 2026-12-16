struct FaceGeometry {
    std::array<std::array<float, 3>, 4> positions;
    std::array<float, 3> normal;
    std::array<float, 4> default_uv;  // [u1, v1, u2, v2] in 0..16 texture space
};

// Box corners per face, ordered so (p1-p0) x (p2-p0) points OUTWARD (verified by
// the geometry test). from = (fx,fy,fz) = min corner, to = (tx,ty,tz) = max corner.
FaceGeometry face_geometry(CubeFace face, const std::array<float, 3>& f, const std::array<float, 3>& t) {
    const float fx = f[0], fy = f[1], fz = f[2];
    const float tx = t[0], ty = t[1], tz = t[2];
    FaceGeometry g{};
    switch (face) {
        case CubeFace::Down:
            g.positions = {{{fx, fy, tz}, {fx, fy, fz}, {tx, fy, fz}, {tx, fy, tz}}};
            g.normal = {0.0f, -1.0f, 0.0f};
            g.default_uv = {fx, 16.0f-tz, tx, 16.0f-fz};
            break;
        case CubeFace::Up:
            g.positions = {{{fx, ty, fz}, {fx, ty, tz}, {tx, ty, tz}, {tx, ty, fz}}};
            g.normal = {0.0f, 1.0f, 0.0f};
            g.default_uv = {fx, fz, tx, tz};       // u<-X, v<-Z
            break;
        case CubeFace::North:
            g.positions = {{{tx, ty, fz}, {tx, fy, fz}, {fx, fy, fz}, {fx, ty, fz}}};
            g.normal = {0.0f, 0.0f, -1.0f};
            g.default_uv = {16.0f-tx, 16.0f-ty, 16.0f-fx, 16.0f-fy};
            break;
        case CubeFace::South:
            g.positions = {{{fx, ty, tz}, {fx, fy, tz}, {tx, fy, tz}, {tx, ty, tz}}};
            g.normal = {0.0f, 0.0f, 1.0f};
            g.default_uv = {fx, 16.0f-ty, tx, 16.0f-fy};
            break;
        case CubeFace::West:
            g.positions = {{{fx, ty, fz}, {fx, fy, fz}, {fx, fy, tz}, {fx, ty, tz}}};
            g.normal = {-1.0f, 0.0f, 0.0f};
            g.default_uv = {fz, 16.0f-ty, tz, 16.0f-fy};
            break;
        case CubeFace::East:
            g.positions = {{{tx, ty, tz}, {tx, fy, tz}, {tx, fy, fz}, {tx, ty, fz}}};
            g.normal = {1.0f, 0.0f, 0.0f};
            g.default_uv = {16.0f-tz, 16.0f-ty, 16.0f-fz, 16.0f-fy};
            break;
    }
    return g;
}

