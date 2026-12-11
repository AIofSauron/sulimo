// course_build.hpp -- the course path's construction at COURSE entry, in C++:
// flight_client/course_path.py's CoursePath.__init__ (the approach segment from the hover point
// joined onto the race path) and course_progress.CourseProgress's tables.
//
// In the Python process the path is built by course_path.py (scipy's BPoly) and handed to the
// C++ tracker as tables. A guidance node has no Python, and the approach depends on where the
// drone hovers, so the node builds it here from the race path's tables (the configuration
// bundle carries them: pq1_spline's own output) and the map's crossings.
//
// Numerics: the approach is the same quintic (position, tangent and curvature matched at both
// ends), evaluated in the Hermite basis rather than scipy's Bernstein one, so its samples agree
// with the Python's to rounding, not bit for bit: the second tolerance tier of the design
// (<= 1e-12 relative), held by flight_client/test_course_build_native.py. Everything downstream
// of the tables (the tracker's lookups) is the bit-exact stage-3 code.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "control_core.hpp"

namespace ctl {

struct RaceKnot {
    std::string name;
    long gate_id = -1;                 // -1: not a gate knot
    V3 pos{0.0, 0.0, 0.0};
};

struct RaceTables {                    // pq1_spline.Path, from the first gate knot on (course_path.race_path)
    std::vector<V3> pts, T, dT;
    std::vector<double> s, s_knot;
    double length = 0.0;
    std::vector<RaceKnot> knots;
};

struct MapCrossing {                   // one entry of course_map_pq1.json's `gates`
    long gate_id = 0, lap = 0;
    std::string lap_gate;
    V3 centre{0.0, 0.0, 0.0}, axis{0.0, 0.0, 0.0};
};

struct BuiltCourse {
    CoursePath path;
    std::vector<double> s_knot;                    // the race knots' arc lengths on the joined path
    std::map<std::string, double> s_gate;          // by knot name
    std::map<long, double> s_of_gate_id;
    double approach_length = 0.0;
};

// CoursePath(hover_ned, race, stop_past_m=..., stop_after_gate=...). Throws std::invalid_argument
// where the Python raises ValueError (the hover point on the first knot, an unknown stop gate).
BuiltCourse build_course(const RaceTables& race, const V3& hover_ned, double stop_past_m, const std::string& stop_after_gate,
                         int samples = 400, double min_approach_m = 0.5, double run_out_m = 2.0);

// CoursePath.progress(): the crossing stations and the openings, state at zero
CourseProgress build_progress(const BuiltCourse& course, const std::vector<MapCrossing>& gates);

}  // namespace ctl
