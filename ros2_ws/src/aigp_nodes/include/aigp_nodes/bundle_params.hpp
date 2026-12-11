// bundle_params.hpp -- the nodes' parameters come from the bundle, and the DDS transport is set from it (2026-11-20).
//
// ONE RUN FILE fully determines a run (seqlib/run_file.py): the bundle's `node_params` has EVERY output-affecting parameter of every
// node (run_file.NODE_PARAMS), with its source, and its `ros` section the DDS domain id, the RMW expected and the Fast DDS profile.
//
//   aigp::init(argc, argv)          replaces rclcpp::init: the domain id of the bundle named by `--aigp-bundle FILE` (a plain argument the
//                                   launch puts before --ros-args) is set through rclcpp::InitOptions -- no ROS_DOMAIN_ID -- and the RMW
//                                   actually in use is read from the rmw API (rmw_get_implementation_identifier) and WARNED about when it
//                                   is not the one the bundle expects (only an environment variable can pick it, which is not allowed:
//                                   recorded, never set).
//   aigp::BundleParams p(node, bundle)  p.get<T>("name", dev_default): the value is the bundle's node_params.<node>.<name>. A bundle that
//                                   has node_params but not this parameter makes the node REFUSE TO START with a message naming it; a
//                                   code default is used only with `dev_defaults:=true` (unit tests, development), and then says so. The
//                                   ROS parameter of the same name (a launch's explicit value) still wins, and is recorded as overridden.
//   p.json()                        every parameter the node used: value, the bundle's value, overridden -- emitted as an event so the
//                                   run's log says exactly what each node ran with.
#pragma once
#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <rmw/rmw.h>
#include <yaml-cpp/yaml.h>

#include "aigp_nodes/sha256.hpp"

namespace aigp {

inline std::string json_escape(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += std::string("\\") + c;
        else if (c == '\n') o += "\\n";
        else if (static_cast<unsigned char>(c) < 0x20) o += " ";
        else o += c;
    }
    return o + "\"";
}

inline std::string bundle_arg(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--ros-args") break;
        if (std::string(argv[i]) == "--aigp-bundle" && i + 1 < argc) return argv[i + 1];
    }
    return "";
}

struct RosRuntime {
    bool pinned = false;            // the domain id was set from a bundle
    size_t domain_id = 0;           // as the context reports it
    std::string rmw, rmw_expected, fastdds_profile_expected, cwd, profile_file, profile_sha256, bundle;
    std::string json() const {
        std::ostringstream o;
        o << "{\"domain_id\": " << domain_id << ", \"domain_pinned_by_bundle\": " << (pinned ? "true" : "false") << ", \"rmw\": " << json_escape(rmw)
          << ", \"rmw_expected\": " << json_escape(rmw_expected) << ", \"rmw_matches\": " << (rmw_expected.empty() || rmw == rmw_expected ? "true" : "false")
          << ", \"fastdds_profile_expected\": " << json_escape(fastdds_profile_expected) << ", \"cwd\": " << json_escape(cwd)
          << ", \"fastdds_profile_file\": " << json_escape(profile_file) << ", \"fastdds_profile_sha256\": " << json_escape(profile_sha256)
          << ", \"bundle\": " << json_escape(bundle) << "}";
        return o.str();
    }
};
inline RosRuntime& ros_runtime() {
    static RosRuntime r;
    return r;
}

// rclcpp::init with the bundle's DDS domain id
inline void init(int argc, char** argv) {
    RosRuntime& rt = ros_runtime();
    rclcpp::InitOptions io;
    const std::string path = bundle_arg(argc, argv);
    YAML::Node ros;
    if (!path.empty()) {
        const YAML::Node b = YAML::LoadFile(path);
        ros = b["ros"];
        if (!ros || !ros["domain_id"])
            throw std::runtime_error("the bundle " + path + " has no ros.domain_id (tools/ros2/bundle.py writes it; make the bundle again)");
        io.set_domain_id(ros["domain_id"].as<size_t>());
        rt.pinned = true, rt.bundle = path;
    } else {
        std::fprintf(stderr, "aigp: no --aigp-bundle argument: the DDS domain id is NOT pinned (development only; a launch always passes it)\n");
    }
    // a localhost-only run (the drone's graph, Neel 2026-12-05): EVERY process starts in config/fastdds_local, whose profile turns the
    // builtin transports off (shared memory + UDP on 127.0.0.1 only). A process anywhere else would use Fast DDS's defaults (multicast on
    // every interface) and open the graph to the network: it refuses to start, before any DDS participant exists
    if (ros && ros["fastdds_profile"] && ros["fastdds_profile"].as<std::string>() == "local") {
        std::error_code ec0;
        const std::filesystem::path here = std::filesystem::current_path(ec0);
        if (here.filename().string() != "fastdds_local" || !std::filesystem::exists(here / "DEFAULT_FASTRTPS_PROFILES.xml", ec0))
            throw std::runtime_error("the run is localhost-only (ros: fastdds_profile local) but this process started in " + here.string() +
                                     ", not in config/fastdds_local with its DEFAULT_FASTRTPS_PROFILES.xml (the launch starts every process there)");
    }
    rclcpp::init(argc, argv, io);
    rt.domain_id = rclcpp::contexts::get_global_default_context()->get_domain_id();
    rt.rmw = rmw_get_implementation_identifier();
    if (ros) {
        rt.rmw_expected = ros["rmw"] ? ros["rmw"].as<std::string>() : "";
        rt.fastdds_profile_expected = ros["fastdds_profile"] ? ros["fastdds_profile"].as<std::string>() : "";
        if (ros["domain_id"].as<size_t>() != rt.domain_id)
            throw std::runtime_error("the DDS domain id is " + std::to_string(rt.domain_id) + ", the bundle says " + std::to_string(ros["domain_id"].as<size_t>()));
    }
    std::error_code ec;
    rt.cwd = std::filesystem::current_path(ec).string();
    const std::string prof = rt.cwd + "/DEFAULT_FASTRTPS_PROFILES.xml";
    if (std::filesystem::exists(prof, ec)) rt.profile_file = prof, rt.profile_sha256 = sha256_file(prof);
    if (!rt.rmw_expected.empty() && rt.rmw != rt.rmw_expected) {
        if (rt.fastdds_profile_expected == "local")        // the profile that keeps the graph on the drone is Fast DDS's
            throw std::runtime_error("the RMW in use is " + rt.rmw + ", the run file expects " + rt.rmw_expected +
                                     ": the localhost-only profile (ros: fastdds_profile local) applies to that one only");
        std::fprintf(stderr, "aigp: WARNING the RMW in use is %s, the run file expects %s (only an environment variable picks it: recorded, not set)\n",
                     rt.rmw.c_str(), rt.rmw_expected.c_str());
    }
    bool in_shm_dir = false;           // --aigp-shm-dir 1: the launch starts THIS process in config/fastdds_shm (the camera and GSC processes); the others need no profile
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--aigp-shm-dir") in_shm_dir = true;
    if (in_shm_dir && rt.fastdds_profile_expected == "shm" && rt.profile_file.empty())
        throw std::runtime_error("the run expects the Fast DDS shared-memory profile but " + prof + " does not exist (the launch starts this process in config/fastdds_shm)");
    if (rt.fastdds_profile_expected == "none" && !rt.profile_file.empty())
        std::fprintf(stderr, "aigp: WARNING %s exists and Fast DDS will load it, the run file says fastdds_profile none\n", prof.c_str());
}

class BundleParams {
   public:
    BundleParams(rclcpp::Node& node, const YAML::Node& bundle, const std::string& bundle_path = "") : node_(node), path_(bundle_path) {
        if (path_.empty() && node.has_parameter("bundle")) path_ = node.get_parameter("bundle").as_string();
        dev_ = node.declare_parameter<bool>("dev_defaults", false);
        const YAML::Node np = bundle["node_params"];
        if (np) {
            section_ = np[node.get_name()];
            from_bundle_ = true;
        } else if (!dev_) {
            throw std::runtime_error(std::string(node.get_name()) + ": the bundle" + (path_.empty() ? "" : " " + path_) +
                                     " has no node_params (it was made before 2026-11-20): refusing to start, a node does not run on code defaults. Make the bundle again "
                                     "(tools/ros2/bundle.py, or launch with run:= / args:=), or dev_defaults:=true for a unit test");
        }
    }
    template <typename T>
    T get(const std::string& name, const T& dev_default) {
        T bundle_value = dev_default;
        if (from_bundle_) {
            const YAML::Node v = section_ ? section_[name] : YAML::Node();
            if (!v || v.IsNull())
                throw std::runtime_error(std::string(node_.get_name()) + ": the bundle" + (path_.empty() ? "" : " " + path_) + " has no node_params." + node_.get_name() + "." +
                                         name + ": refusing to start (every output-affecting parameter is in the bundle: run_file.NODE_PARAMS; a code default is not used). Add it to the run "
                                         "file's node_params / launch section, or make the bundle again");
            try {
                bundle_value = v.as<T>();
            } catch (const YAML::Exception& e) {
                throw std::runtime_error(std::string(node_.get_name()) + ": node_params." + node_.get_name() + "." + name + " in the bundle is not the right type: " + e.what());
            }
        }
        const T got = node_.declare_parameter<T>(name, bundle_value);
        const bool over = !(got == bundle_value);
        if (over)
            RCLCPP_WARN(node_.get_logger(), "parameter %s is given explicitly by the launch (%s), not the bundle's value (%s)", name.c_str(),
                        str(got).c_str(), str(bundle_value).c_str());
        used_[name] = "{\"value\": " + jv(got) + ", \"bundle\": " + (from_bundle_ ? jv(bundle_value) : std::string("null")) + ", \"overridden\": " + (over ? "true" : "false") +
                      (from_bundle_ ? "" : ", \"code_default\": true") + "}";
        return got;
    }
    std::string json() const {
        std::string o = "{\"node\": " + json_escape(node_.get_name()) + ", \"from_bundle\": " + (from_bundle_ ? "true" : "false") + ", \"params\": {";
        bool first = true;
        for (const auto& kv : used_) {
            o += std::string(first ? "" : ", ") + json_escape(kv.first) + ": " + kv.second;
            first = false;
        }
        return o + "}, \"ros\": " + ros_runtime().json() + "}";
    }
    bool from_bundle() const { return from_bundle_; }

   private:
    static std::string str(const std::string& s) { return s; }
    static std::string str(bool b) { return b ? "true" : "false"; }
    template <typename T>
    static std::string str(const T& v) {
        std::ostringstream o;
        o.precision(17);
        o << v;
        return o.str();
    }
    static std::string jv(const std::string& s) { return json_escape(s); }
    static std::string jv(bool b) { return b ? "true" : "false"; }
    template <typename T>
    static std::string jv(const T& v) {
        return str(v);
    }
    rclcpp::Node& node_;
    std::string path_;
    YAML::Node section_;
    bool from_bundle_ = false, dev_ = false;
    std::map<std::string, std::string> used_;
};

}  // namespace aigp
