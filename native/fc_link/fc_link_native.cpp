// _fc_link_native: the pybind11 face of native/fc_link (fc_link_core.hpp, serial_link.hpp).
// The Python that uses it is onboard/msp/fc_link_native.py; the switch is --native-fc
// (params FC_LINK_NATIVE). Every value crosses as the type the Python original produced
// (ints, floats, tuples, dicts in the original key order), and every error as the exception
// the original raised: struct.error, ValueError, RuntimeError, msp.MSPError / MSPTimeout
// (handed in by set_exceptions), OSError.
#include <pybind11/functional.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "fc_link_core.hpp"
#include "serial_link.hpp"

namespace py = pybind11;
using namespace aigp::fc_link;

namespace {

// the Python classes the errors become; leaked on purpose (never destroyed after finalize)
PyObject *g_msp_error = nullptr;
PyObject *g_msp_timeout = nullptr;
PyObject *g_struct_error = nullptr;

Bytes to_bytes(const py::bytes &b) {
    char *buf;
    Py_ssize_t n;
    if (PyBytes_AsStringAndSize(b.ptr(), &buf, &n) != 0)
        throw py::error_already_set();
    return Bytes(reinterpret_cast<uint8_t *>(buf), reinterpret_cast<uint8_t *>(buf) + n);
}

py::bytes from_bytes(const Bytes &b) { return py::bytes(reinterpret_cast<const char *>(b.data()), b.size()); }

// bytes-like in (bytes, bytearray, memoryview): the originals took any of them
Bytes as_bytes(const py::object &o) {
    if (py::isinstance<py::bytes>(o))
        return to_bytes(o.cast<py::bytes>());
    return to_bytes(py::bytes(o));
}

py::dict status_dict(const FcStatus &s, bool full) {
    // key order as the originals: seqlib.link._parse_status, or msp.MSPLink.status (full)
    py::dict d;
    if (full) {
        d["cycle_time_us"] = s.cycle_time_us;
        d["i2c_errors"] = s.i2c_errors;
    }
    d["sensor_flags"] = s.sensor_flags;
    d["flight_mode_flags"] = s.flight_mode_flags;
    d["pid_profile"] = s.pid_profile;
    if (full)
        d["system_load_pct"] = s.has_system_load ? py::object(py::int_(s.system_load_pct)) : py::object(py::none());
    if (s.has_arming_disable) {
        d["arming_disable_flags"] = s.arming_disable_flags;
        d["arming_disable_reasons"] = decode_arming_flags(s.arming_disable_flags);
    } else {
        d["arming_disable_flags"] = py::none();
        d["arming_disable_reasons"] = py::list();
    }
    d["armed"] = s.armed;
    return d;
}

std::vector<std::pair<long, double>> aux_items(const py::object &aux) {
    std::vector<std::pair<long, double>> out;
    if (aux.is_none() || !py::bool_(aux))
        return out;
    for (auto kv : aux.cast<py::dict>())
        out.emplace_back(py::int_(py::reinterpret_borrow<py::object>(kv.first)).cast<long>(),     // int(aux_index)
                         py::float_(py::reinterpret_borrow<py::object>(kv.second)).cast<double>());
    return out;
}

// The transmitter's core with the lock its stream thread shares.
struct Tx {
    std::shared_ptr<TxCore> core;
    std::shared_ptr<std::mutex> m = std::make_shared<std::mutex>();
};

// Stopping a thread waits for it: with the GIL released, then
// delete them (no thread of this module ever calls into Python).
template <class T>
struct StopThenDelete {
    void operator()(T *p) const {
        if (PyGILState_Check()) {
            py::gil_scoped_release r;
            p->stop();
        } else {
            p->stop();
        }
        delete p;
    }
};

}  // namespace

PYBIND11_MODULE(_fc_link_native, m) {
    m.doc() = "fc_link in C++ (native/fc_link): MSP codec and decode, the poll scheduler, the RC "
              "transmitter's frame with the stall guard, and the serial driver and its threads.";

    g_struct_error = py::module_::import("struct").attr("error").ptr();
    Py_INCREF(g_struct_error);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p)
                std::rethrow_exception(p);
        } catch (const StructError &e) {
            PyErr_SetString(g_struct_error, e.what());
        } catch (const ValueError &e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const ArmRefused &e) {
            PyErr_SetString(PyExc_RuntimeError, e.what());
        } catch (const MspTimeout &e) {
            PyErr_SetString(g_msp_timeout ? g_msp_timeout : PyExc_TimeoutError, e.what());
        } catch (const MspError &e) {
            PyErr_SetString(g_msp_error ? g_msp_error : PyExc_OSError, e.what());
        } catch (const LinkIOError &e) {
            PyErr_SetString(PyExc_OSError, e.what());
        }
    });
    m.def("set_exceptions", [](py::object msp_error, py::object msp_timeout) {
        Py_XDECREF(g_msp_error);
        Py_XDECREF(g_msp_timeout);
        g_msp_error = msp_error.inc_ref().ptr();
        g_msp_timeout = msp_timeout.inc_ref().ptr();
    }, "The Python classes MspError / MspTimeout become (msp.MSPError, msp.MSPTimeout).");

    // ---------------------------------------------------------------- codec
    m.def("crc8_dvb_s2", [](const py::object &data, int crc) {
        const Bytes b = as_bytes(data);
        return static_cast<int>(crc8_dvb_s2(b.data(), b.size(), static_cast<uint8_t>(crc)));
    }, py::arg("data"), py::arg("crc") = 0);
    m.def("encode_v1", [](int cmd, const py::object &payload) { return from_bytes(encode_v1(cmd, as_bytes(payload))); },
          py::arg("cmd"), py::arg("payload") = py::bytes(""));
    m.def("encode_v2", [](int cmd, const py::object &payload, int flag) {
        return from_bytes(encode_v2(cmd, as_bytes(payload), flag));
    }, py::arg("cmd"), py::arg("payload") = py::bytes(""), py::arg("flag") = 0);

    py::class_<Decoder>(m, "Decoder")
        .def(py::init<>())
        .def("feed", [](Decoder &d, const py::object &chunk) {
            const Bytes b = as_bytes(chunk);
            py::list out;
            for (const auto &f : d.feed(b.data(), b.size()))
                out.append(py::make_tuple(f.cmd, from_bytes(f.payload), f.ok));
            return out;
        })
        .def_readonly("crc_errors", &Decoder::crc_errors)
        .def_property_readonly("buffered", &Decoder::buffered);

    // ---------------------------------------------------------------- decode
    m.def("decode_imu", [](const py::object &p) {
        const ImuSample s = decode_imu(as_bytes(p));
        return py::make_tuple(py::make_tuple(s.acc[0], s.acc[1], s.acc[2]),
                              py::make_tuple(s.gyro[0], s.gyro[1], s.gyro[2]));
    }, "(acc, gyro) raw counts, as struct.unpack('<9h', p[:18]) sliced");
    m.def("decode_attitude", [](const py::object &p) {
        const FcAttitude a = decode_attitude(as_bytes(p));
        return py::make_tuple(a.roll_deg, a.pitch_deg, a.yaw_deg);
    });
    m.def("decode_altitude", [](const py::object &p) {
        const FcAltitude a = decode_altitude(as_bytes(p));
        return py::make_tuple(a.alt_m, a.vario_mps);
    });
    m.def("decode_status", [](const py::object &p, int arm_bit, bool full) {
        return status_dict(decode_status(as_bytes(p), arm_bit), full);
    }, py::arg("p"), py::arg("arm_bit"), py::arg("full") = false,
       "seqlib.link._parse_status's dict; full=True msp.MSPLink.status's");
    m.def("decode_battery", [](const py::object &p) {
        const FcBattery b = decode_battery(as_bytes(p));
        py::dict d;                                   // seqlib.link._parse_analog's order
        d["voltage_v"] = b.voltage_v;
        d["mah_drawn"] = b.mah;
        d["amps"] = b.amps;
        return d;
    });
    m.def("decode_rc", [](const py::object &p) {
        py::list l;
        for (uint16_t v : decode_rc(as_bytes(p)))
            l.append(v);
        return l;
    });
    m.def("decode_arming_flags", [](py::object flags) {
        if (flags.is_none() || !py::bool_(flags))
            return std::vector<std::string>{};
        return decode_arming_flags(flags.cast<uint32_t>());
    });

    // ---------------------------------------------------------------- the poller
    py::class_<PollSched, std::shared_ptr<PollSched>>(m, "PollSched")
        .def(py::init<std::vector<std::pair<std::string, int>>, std::vector<double>, bool>(),
             py::arg("streams"), py::arg("hz"), py::arg("imu_fill"))
        .def("pick", [](PollSched &s, double now) {
            const PollSched::Pick p = s.pick(now);
            if (p.index >= 0)
                return py::make_tuple(s.streams()[p.index].name, py::none());
            if (p.index == -1)
                return py::make_tuple("imu", py::none());
            return py::make_tuple(py::none(), p.next_due);
        }, "Poller._pick: (name, None), or (None, when the next one is due)")
        .def_property_readonly("next_due", [](const PollSched &s) {
            py::dict d;
            for (size_t k = 0; k < s.streams().size(); ++k)
                d[py::str(s.streams()[k].name)] = s.next_due()[k];
            return d;
        })
        .def_property_readonly("periods", [](const PollSched &s) {
            py::dict d;
            for (const auto &st : s.streams())
                d[py::str(st.name)] = py::make_tuple(st.cmd, st.period);
            return d;
        })
        .def_property_readonly("imu_fill", &PollSched::imu_fill);

    // ---------------------------------------------------------------- the transmitter
    py::class_<Tx>(m, "TxCore")
        .def(py::init([](double rate_hz, int channels, double max_throttle, double max_angle_cmd,
                         double command_timeout_s, int arm_channel) {
                 Tx t;
                 t.core = std::make_shared<TxCore>(rate_hz, channels, max_throttle, max_angle_cmd,
                                                   command_timeout_s, arm_channel);
                 return t;
             }),
             py::arg("rate_hz") = 100.0, py::arg("channels") = 8, py::arg("max_throttle") = 1.0,
             py::arg("max_angle_cmd") = 1.0, py::arg("command_timeout_s") = 0.25, py::arg("arm_channel") = IDX_AUX1)
        .def("set_control", [](Tx &t, double now, double roll, double pitch, double yaw, double throttle,
                               const py::object &aux) {
            const auto items = aux_items(aux);
            std::lock_guard<std::mutex> g(*t.m);
            t.core->set_control(now, roll, pitch, yaw, throttle, items);
        }, py::arg("now"), py::arg("roll"), py::arg("pitch"), py::arg("yaw"), py::arg("throttle"),
           py::arg("aux") = py::none())
        .def("set_control_sane", [](Tx &t, double now, double roll, double pitch, double yaw, double throttle,
                                    const py::object &aux) {
            const auto items = aux_items(aux);
            std::lock_guard<std::mutex> g(*t.m);
            return t.core->set_control_sane(now, roll, pitch, yaw, throttle, items);
        }, py::arg("now"), py::arg("roll"), py::arg("pitch"), py::arg("yaw"), py::arg("throttle"),
           py::arg("aux") = py::none(),
           "set_control with a non-finite stick replaced by its last valid value; how many were replaced")
        .def("arm", [](Tx &t, double now) { std::lock_guard<std::mutex> g(*t.m); t.core->arm(now); })
        .def("disarm", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); t.core->disarm(); })
        .def("snapshot", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->snapshot(); })
        .def("frame", [](Tx &t, double now) {
            TxCore::Out o;
            {
                std::lock_guard<std::mutex> g(*t.m);
                o = t.core->frame(now);
            }
            return py::make_tuple(o.stale, o.rc);
        }, "(stale, channels): one frame of RCTransmitter._loop at `now`")
        .def("note_sent", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); t.core->note_sent(); })
        .def("guard_start", [](Tx &t, double stall_s, double throttle) {
            std::lock_guard<std::mutex> g(*t.m);
            return t.core->guard_start(stall_s, throttle);
        })
        .def("guard_state", [](Tx &t, bool airborne, bool open) {
            std::lock_guard<std::mutex> g(*t.m);
            t.core->guard_state(airborne, open);
        })
        .def("beat", [](Tx &t, double tick_t) { std::lock_guard<std::mutex> g(*t.m); t.core->beat(tick_t); })
        .def("guard_tick", [](Tx &t, long gen, double now) {
            std::lock_guard<std::mutex> g(*t.m);
            return t.core->guard_tick(gen, now);
        }, "-1 ended, 0 nothing, 1 stalled: the level, descending setpoint applied at `now`")
        .def_property_readonly("guard_throttle", [](Tx &t) { return t.core->guard_throttle(); })
        .def_property_readonly("arm_requested", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->arm_requested(); })
        .def_property_readonly("frames_sent", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->frames_sent; })
        .def_property_readonly("timeouts", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->timeouts; })
        .def_property_readonly("guard_stalls", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->guard_stalls; })
        .def_property_readonly("nan_replaced", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->nan_replaced; })
        .def_property_readonly("air_holds", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->air_holds; })
        .def_property_readonly("engaged", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->engaged(); })
        .def_property_readonly("last_throttle", [](Tx &t) { std::lock_guard<std::mutex> g(*t.m); return t.core->last_throttle(); })
        .def_property_readonly("rate_hz", [](Tx &t) { return t.core->rate_hz; })
        .def_property_readonly("period", [](Tx &t) { return t.core->period; })
        .def_property_readonly("channels", [](Tx &t) { return t.core->channels; })
        .def_property_readonly("max_throttle", [](Tx &t) { return t.core->max_throttle; })
        .def_property_readonly("max_angle_cmd", [](Tx &t) { return t.core->max_angle_cmd; })
        .def_property_readonly("command_timeout_s", [](Tx &t) { return t.core->command_timeout_s; })
        .def_property_readonly("arm_channel", [](Tx &t) { return t.core->arm_channel; });

    // ---------------------------------------------------------------- the board's threads
    m.def("mono", &mono, "CLOCK_MONOTONIC in seconds: time.monotonic()'s clock");

    py::class_<SerialLink, std::shared_ptr<SerialLink>>(m, "SerialLink")
        .def(py::init<std::string, int, double, bool>(), py::arg("port"), py::arg("baudrate") = 460800,
             py::arg("timeout") = 0.5, py::arg("use_v2") = false)
        .def("open", &SerialLink::open, py::call_guard<py::gil_scoped_release>())
        .def("close", &SerialLink::close, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("is_open", &SerialLink::is_open)
        .def("send", [](SerialLink &l, int cmd, const py::object &payload) {
            const Bytes b = as_bytes(payload);
            py::gil_scoped_release r;
            l.send(cmd, b);
        }, py::arg("cmd"), py::arg("payload") = py::bytes(""))
        .def("request", [](SerialLink &l, int cmd, const py::object &payload, py::object timeout, int retries) {
            const Bytes b = as_bytes(payload);
            const double to = timeout.is_none() ? -1.0 : timeout.cast<double>();
            Bytes reply;
            {
                py::gil_scoped_release r;
                reply = l.request(cmd, b, to, retries);
            }
            return from_bytes(reply);
        }, py::arg("cmd"), py::arg("payload") = py::bytes(""), py::arg("timeout") = py::none(),
           py::arg("retries") = 2)
        .def("set_raw_rc", [](SerialLink &l, const std::vector<int> &ch) {
            py::gil_scoped_release r;
            l.set_raw_rc(ch);
        })
        .def("arm_bit", &SerialLink::arm_bit, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("rx_frames", [](const SerialLink &l) { return l.rx_frames.load(); })
        .def_property_readonly("tx_frames", [](const SerialLink &l) { return l.tx_frames.load(); })
        .def_property_readonly("dropped_replies", [](const SerialLink &l) { return l.dropped_replies.load(); })
        .def_property_readonly("crc_errors", &SerialLink::crc_errors)
        .def_property_readonly("reopens", [](const SerialLink &l) { return l.reopens.load(); })
        .def_property_readonly("generation", &SerialLink::generation)
        .def("reopen", &SerialLink::reopen, py::arg("seen"), py::call_guard<py::gil_scoped_release>(),
             "Reopen the port after a failed read or write; False: it would not open (never throws)")
        .def_readonly("port", &SerialLink::port)
        .def_readonly("baudrate", &SerialLink::baudrate)
        .def_readonly("timeout", &SerialLink::timeout)
        .def_readonly("use_v2", &SerialLink::use_v2);

    py::class_<PollThread, std::unique_ptr<PollThread, StopThenDelete<PollThread>>>(m, "PollThread")
        .def(py::init([](std::shared_ptr<SerialLink> link, std::shared_ptr<PollSched> sched, double reply_timeout) {
                 return std::unique_ptr<PollThread, StopThenDelete<PollThread>>(
                     new PollThread(std::move(link), std::move(sched), reply_timeout));
             }),
             py::arg("link"), py::arg("sched"), py::arg("reply_timeout"))
        .def("start", &PollThread::start)
        .def("stop", &PollThread::stop, py::arg("timeout_s") = 1.0, py::call_guard<py::gil_scoped_release>(),
             "False when the loop did not end within timeout_s (it is left to finish on its own)")
        .def("next_replies", [](PollThread &t, double timeout_s) {
            std::vector<PollThread::Reply> r;
            {
                py::gil_scoped_release rel;
                r = t.next_replies(timeout_s);
            }
            py::list out;
            for (const auto &x : r)
                out.append(py::make_tuple(x.index, from_bytes(x.payload), x.t, x.t_sent));
            return out;
        }, py::arg("timeout_s"),
           "[(index, payload, t, t_sent)] oldest first, waiting up to timeout_s for the first")
        .def_property_readonly("running", &PollThread::running)
        .def_property_readonly("dropped", &PollThread::dropped)
        .def_property_readonly("ticks", &PollThread::ticks)
        .def_property_readonly("timeouts", &PollThread::timeouts)
        .def_property_readonly("msp_errors", &PollThread::msp_errors)
        .def_property_readonly("io_errors", &PollThread::io_errors)
        .def_property_readonly("reopens", &PollThread::reopens)
        .def_property_readonly("arm_bit", &PollThread::arm_bit)
        .def_property_readonly("error", &PollThread::error);

    py::class_<TxThread, std::unique_ptr<TxThread, StopThenDelete<TxThread>>>(m, "TxThread")
        .def(py::init([](std::shared_ptr<SerialLink> link, Tx &tx) {
                 return std::unique_ptr<TxThread, StopThenDelete<TxThread>>(new TxThread(std::move(link), tx.core, tx.m));
             }),
             py::arg("link"), py::arg("tx"))
        .def("start", &TxThread::start)
        .def("stop", &TxThread::stop, py::arg("timeout_s") = 1.0, py::call_guard<py::gil_scoped_release>(),
             "False when the stream did not end within timeout_s")
        .def("wait_until_streaming", &TxThread::wait_until_streaming, py::call_guard<py::gil_scoped_release>())
        .def("guard_start", &TxThread::guard_start)
        .def_property_readonly("io_errors", &TxThread::io_errors)
        .def_property_readonly("reopens", &TxThread::reopens)
        .def_property_readonly("last_error", &TxThread::last_error);
}
