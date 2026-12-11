// log_native.cpp -- _log_native: the logging module (topic_log.hpp, topics.hpp) for Python.
// Stage 5 of the C++ port. The Python face is onboard/seqlib/native_log.py.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "pyfmt.hpp"
#include "topic_log.hpp"
#include "topics.hpp"

namespace py = pybind11;
using namespace aigplog;

namespace {

std::string utf8(py::handle s) {                  // str(...).encode("utf-8", "replace")
    py::object b = py::reinterpret_steal<py::object>(PyUnicode_AsEncodedString(s.ptr(), "utf-8", "replace"));
    if (!b) throw py::error_already_set();
    return std::string(PyBytes_AS_STRING(b.ptr()), static_cast<size_t>(PyBytes_GET_SIZE(b.ptr())));
}

// "Class: message" of the pending Python error, cleared
std::string take_error() {
    PyObject *t, *v, *tb;
    PyErr_Fetch(&t, &v, &tb);
    PyErr_NormalizeException(&t, &v, &tb);
    std::string out = t ? reinterpret_cast<PyTypeObject*>(t)->tp_name : "Exception";
    if (v) {
        PyObject* s = PyObject_Str(v);
        if (s) {
            out += std::string(": ") + PyUnicode_AsUTF8(s);
            Py_DECREF(s);
        }
        PyErr_Clear();
    }
    Py_XDECREF(t);
    Py_XDECREF(v);
    Py_XDECREF(tb);
    return out;
}

Value to_value(py::handle h) {
    PyObject* o = h.ptr();
    if (o == Py_None) return None{};
    if (PyBool_Check(o)) return o == Py_True;
    if (PyLong_Check(o)) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(o, &overflow);
        if (!overflow) return static_cast<int64_t>(v);
        Exotic x;
        x.type_name = "int";
        x.int_overflow = true;
        x.truth = true;
        x.f = PyLong_AsDouble(o);                 // float(int): OverflowError past the doubles
        if (x.f == -1.0 && PyErr_Occurred()) x.float_error = take_error();
        else x.has_float = true;
        x.text = utf8(py::str(h));
        return x;
    }
    if (PyFloat_Check(o)) return PyFloat_AS_DOUBLE(o);
    if (PyUnicode_Check(o)) return utf8(h);
    if (PyBytes_Check(o)) return std::string(PyBytes_AS_STRING(o), static_cast<size_t>(PyBytes_GET_SIZE(o)));
    // anything else: what the Python's own conversions give, taken now
    Exotic x;
    x.type_name = Py_TYPE(o)->tp_name;
    size_t dot = x.type_name.rfind('.');
    if (dot != std::string::npos) x.type_name = x.type_name.substr(dot + 1);      // type(v).__name__
    PyObject* li = PyNumber_Long(o);
    if (li != nullptr) {
        int overflow = 0;
        long long v = PyLong_AsLongLongAndOverflow(li, &overflow);
        Py_DECREF(li);
        if (overflow) x.int_overflow = true;
        else {
            x.has_int = true;
            x.i = v;
        }
    } else if (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_ValueError)) {
        PyErr_Clear();
    } else {
        x.int_error = take_error();
    }
    PyObject* f = PyNumber_Float(o);
    if (f != nullptr) {
        x.has_float = true;
        x.f = PyFloat_AS_DOUBLE(f);
        Py_DECREF(f);
    } else if (PyErr_ExceptionMatches(PyExc_TypeError) || PyErr_ExceptionMatches(PyExc_ValueError)) {
        PyErr_Clear();
    } else {
        x.float_error = take_error();
    }
    int t = PyObject_IsTrue(o);
    if (t < 0) PyErr_Clear();
    x.truth = t > 0;
    x.text = utf8(py::str(h));
    return x;
}

std::vector<Value> to_values(py::handle values) {
    std::vector<Value> out;
    for (py::handle v : py::iter(values)) out.push_back(to_value(v));
    return out;
}

std::vector<std::string> to_fields(py::handle fields) {
    std::vector<std::string> out;
    for (py::handle f : py::iter(fields)) out.push_back(utf8(py::str(f)));
    return out;
}

py::object text(const std::string& s) {           // bytes(...).decode("utf-8", "replace")
    return py::reinterpret_steal<py::object>(PyUnicode_DecodeUTF8(s.data(), static_cast<Py_ssize_t>(s.size()), "replace"));
}

py::object from_value(const Value& v) {
    switch (v.index()) {
        case 0: return py::none();
        case 1: return py::bool_(std::get<bool>(v));
        case 2: return py::int_(std::get<int64_t>(v));
        case 3: return py::float_(std::get<double>(v));
        case 4: return text(std::get<std::string>(v));
        default: return text(std::get<Exotic>(v).text);
    }
}

py::dict stats_dict(const Stats& s) {
    py::dict d;
    d["format"] = "aigplog";
    d["version"] = 1;
    d["path"] = text(s.path);
    d["created_monotonic_ns"] = s.created_ns;
    d["finished_monotonic_ns"] = s.finished_ns ? py::object(py::int_(*s.finished_ns)) : py::object(py::none());
    d["queue_capacity_records"] = s.queue_capacity;
    d["queue_high_water_records"] = s.queue_high_water;
    d["accepted_records"] = s.accepted;
    d["written_records"] = s.written;
    py::dict dropped;
    for (const auto& kv : s.dropped) dropped[text(kv.first)] = kv.second;
    d["dropped_records"] = dropped;
    d["write_errors"] = s.write_errors;
    d["writer_error"] = s.writer_error ? text(*s.writer_error) : py::object(py::none());
    py::dict topics;
    for (const auto& kv : s.topics) {
        py::dict t;
        t["id"] = kv.second.id;
        py::list fields, types;
        for (const auto& f : kv.second.fields) fields.append(text(f));
        for (uint8_t k : kv.second.kinds) types.append(kind_name(k));
        t["fields"] = fields;
        t["types"] = types;
        topics[text(kv.first)] = t;
    }
    d["topics"] = topics;
    return d;
}

std::optional<int64_t> opt_ns(py::object o) {
    if (o.is_none()) return std::nullopt;
    return o.cast<int64_t>();
}

Options options(size_t queue_records, double flush_every_s, double fsync_every_s) {
    Options o;
    o.queue_records = queue_records;
    o.flush_every_s = flush_every_s;
    o.fsync_every_s = fsync_every_s;
    return o;
}

py::tuple spec_tuple(const TopicSpec& s) {
    py::list fields, types;
    for (const auto& f : s.fields) fields.append(text(f));
    for (uint8_t k : s.kinds) types.append(kind_name(k));
    return py::make_tuple(py::tuple(fields), py::tuple(types));
}

}  // namespace

PYBIND11_MODULE(_log_native, m) {
    m.doc() = "The logging module in C++ (native/logging): the .aigplog sink, the pre-roll ring, the run "
              "directories and the session's records. Stage 5 of the C++ port.";
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const aigplog::ValueError& e) {
            PyErr_SetString(PyExc_ValueError, e.what());
        } catch (const aigplog::TypeError& e) {
            PyErr_SetString(PyExc_TypeError, e.what());
        }
    });

    py::class_<TopicLogger>(m, "TopicLogger")
        .def(py::init([](const std::string& path, size_t queue_records, double flush_every_s, double fsync_every_s,
                         py::object created_ns) {
                 return new TopicLogger(path, options(queue_records, flush_every_s, fsync_every_s), opt_ns(created_ns));
             }),
             py::arg("path"), py::kw_only(), py::arg("queue_records") = 16384, py::arg("flush_every_s") = 1.0,
             py::arg("fsync_every_s") = 5.0, py::arg("created_ns") = py::none())
        .def("publish",
             [](TopicLogger& l, py::str topic, py::handle fields, py::handle values, py::object timestamp_ns) {
                 return l.publish(utf8(topic), to_fields(fields), to_values(values), opt_ns(timestamp_ns));
             },
             py::arg("topic"), py::arg("fields"), py::arg("values"), py::kw_only(), py::arg("timestamp_ns") = py::none())
        .def("close",
             [](TopicLogger& l, py::object finished_ns) {
                 auto fin = opt_ns(finished_ns);
                 Stats s;
                 {
                     py::gil_scoped_release nogil;
                     s = l.close(fin);
                 }
                 return stats_dict(s);
             },
             py::arg("finished_ns") = py::none())
        .def("stats", [](TopicLogger& l) { return stats_dict(l.stats()); })
        .def_property_readonly("path", [](TopicLogger& l) { return text(l.path()); });

    py::class_<PrerollRing>(m, "PrerollRing")
        .def(py::init<double>())
        .def("publish",
             [](PrerollRing& r, py::str topic, py::handle fields, py::handle values, py::object timestamp_ns) {
                 return r.publish(utf8(topic), to_fields(fields), to_values(values), opt_ns(timestamp_ns));
             },
             py::arg("topic"), py::arg("fields"), py::arg("values"), py::arg("timestamp_ns") = py::none())
        .def("drain",
             [](PrerollRing& r, TopicLogger& log, int64_t t_from_ns) {
                 auto p = r.drain(log, t_from_ns);
                 return py::make_tuple(p.first, p.second);
             })
        .def("__len__", &PrerollRing::size);

    py::class_<FlightLog>(m, "FlightLogCore")
        .def(py::init([](const std::string& base_dir, double preroll_s, size_t queue_records) {
                 return new FlightLog(base_dir, preroll_s, false, options(queue_records, 1.0, 5.0));
             }),
             py::arg("base_dir"), py::arg("preroll_s"), py::arg("queue_records") = 16384)
        .def("publish",
             [](FlightLog& l, py::str topic, py::handle fields, py::handle values, py::object timestamp_ns) {
                 return l.publish(utf8(topic), to_fields(fields), to_values(values), opt_ns(timestamp_ns));
             },
             py::arg("topic"), py::arg("fields"), py::arg("values"), py::arg("timestamp_ns") = py::none())
        .def("console_wants", [](FlightLog& l, py::handle kind, py::handle detail) {
            return l.console_wants(utf8(py::str(kind)), utf8(py::str(detail)));
        })
        .def("event_line", [](FlightLog& l, double t, py::handle kind, py::handle detail) {
            return text(l.event_line(t, utf8(py::str(kind)), utf8(py::str(detail))));
        })
        .def("is_open", &FlightLog::is_open)
        .def("open",
             [](FlightLog& l, const std::string& name, double t_from, py::object created_ns) {
                 auto o = l.open(name, t_from, opt_ns(created_ns));
                 return py::make_tuple(text(o.run_dir), o.n, o.span);
             },
             py::arg("name"), py::arg("t_from"), py::arg("created_ns") = py::none())
        .def("close",
             [](FlightLog& l, py::object finished_ns) -> py::object {
                 auto fin = opt_ns(finished_ns);
                 std::optional<std::pair<std::string, Stats>> r;
                 {
                     py::gil_scoped_release nogil;
                     r = l.close(fin);
                 }
                 if (!r) return py::none();
                 return py::make_tuple(text(r->first), stats_dict(r->second));
             },
             py::arg("finished_ns") = py::none())
        .def("disk_free_gb", &FlightLog::disk_free_gb)
        .def_property_readonly("base_dir", [](FlightLog& l) { return text(l.base_dir); })
        .def_readonly("preroll_s", &FlightLog::preroll_s)
        .def_readwrite("console", &FlightLog::console)
        .def_property_readonly("last_pub_t", [](FlightLog& l) -> py::object {
            if (!l.last_pub_t) return py::none();
            return py::float_(*l.last_pub_t);
        })
        .def_readonly("schema_errors", &FlightLog::schema_errors)
        .def_property_readonly("run_dir", [](FlightLog& l) -> py::object {
            std::string d = l.run_dir();
            if (d.empty()) return py::none();
            return text(d);
        });

    m.def("read_records",
          [](const std::string& path, const std::string& on_truncated) {
              if (on_truncated != "raise" && on_truncated != "stop")
                  throw aigplog::ValueError("on_truncated must be 'raise' or 'stop'");
              LogReader rd(path, on_truncated == "stop");
              py::list out;
              Record r;
              while (rd.next(r)) {
                  py::dict d;
                  switch (r.type) {
                      case Record::HEADER:
                          d["type"] = "header";
                          d["version"] = r.version;
                          d["created_monotonic_ns"] = r.created_ns;
                          break;
                      case Record::SCHEMA: {
                          d["type"] = "schema";
                          d["topic"] = text(r.topic);
                          d["topic_id"] = r.topic_id;
                          py::list fields, types;
                          for (const auto& f : r.fields) fields.append(text(f));
                          for (uint8_t k : r.kinds) types.append(kind_name(k));
                          d["fields"] = fields;
                          d["field_types"] = types;
                          break;
                      }
                      case Record::DATA: {
                          d["type"] = "data";
                          d["topic"] = text(r.topic);
                          d["topic_id"] = r.topic_id;
                          d["timestamp_ns"] = r.timestamp_ns;
                          d["sequence"] = r.sequence;
                          py::list fields, values;
                          for (const auto& f : r.fields) fields.append(text(f));
                          for (const auto& v : r.values) values.append(from_value(v));
                          d["fields"] = fields;
                          d["values"] = values;
                          break;
                      }
                      case Record::STATS:
                          d["type"] = "stats";
                          d["stats"] = py::module_::import("json").attr("loads")(text(r.stats_json));
                          break;
                      case Record::TRUNCATED:
                          d["type"] = "truncated";
                          d["records"] = r.records;
                          d["error"] = text(r.error);
                          break;
                  }
                  out.append(d);
              }
              return out;
          },
          py::arg("path"), py::arg("on_truncated") = "raise");

    m.def("make_run_dir", [](const std::string& base, const std::string& name) { return text(make_run_dir(base, name)); },
          py::arg("base"), py::arg("name") = "");
    m.def("counter_path", [](const std::string& base) { return text(counter_path(base)); });
    m.def("declared_topics", []() {
        py::dict d;
        for (const TopicDecl& t : declared_topics()) d[t.name] = spec_tuple(declared(t.name));
        return d;
    });
    m.def("declared", [](const std::string& name, size_t n_fields) -> py::object {
        TopicSpec s = declared(name, n_fields);
        if (s.fields.empty()) return py::none();
        return spec_tuple(s);
    }, py::arg("name"), py::arg("n_fields") = 0);
    m.def("stats_json", [](TopicLogger& l) { return text(l.stats().json()); });

    // native/common/pyfmt.hpp, for its own test (the sequencer's event text is written with it)
    m.def("fmt_repr", [](double x) { return pyfmt::repr(x); });
    m.def("fmt_fixed", [](double x, int n) { return pyfmt::fixed(x, n); });
    m.def("fmt_g", [](double x, int n) { return pyfmt::g(x, n); }, py::arg("x"), py::arg("n") = 6);
    m.def("fmt_repr_str", [](py::str s) { return text(pyfmt::repr_str(utf8(s))); });
    m.def("fmt_json_str", [](py::str s) { return pyfmt::json_str(utf8(s)); });
}
