#ifndef BIND_MEMORY_HPP
#define BIND_MEMORY_HPP

#include <bit>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "Fusion/core/memory/alloc/DefaultAllocator.h"
#include "Fusion/core/memory/profile/MemoryRecorder.h"
#include "Fusion/core/memory/profile/MemoryTag.h"

namespace py = pybind11;

// Raw access to memory stats, recording and pool state. The user-facing API,
// including analysis and export, is the nova.memory Python package.

// TagScope is strictly scoped; this lets a Python `with` block drive one.
class PyTagScope {
 public:
   explicit PyTagScope(std::string name) : name_(std::move(name)) {}
   void enter() { scope_ = std::make_unique<fusion::memory::TagScope>(name_); }
   void exit() { scope_.reset(); }

 private:
   std::string name_;
   std::unique_ptr<fusion::memory::TagScope> scope_;
};

inline py::dict memory_stats_dict() {
   const MemoryStats &s = default_pool().stats();
   return py::dict(py::arg("requested_bytes") = s.requested_bytes,
                   py::arg("allocated_bytes") = s.allocated_bytes,
                   py::arg("reserved_bytes") = s.reserved_bytes,
                   py::arg("peak_requested_bytes") = s.peak_requested_bytes,
                   py::arg("peak_allocated_bytes") = s.peak_allocated_bytes,
                   py::arg("peak_reserved_bytes") = s.peak_reserved_bytes,
                   py::arg("alloc_count") = s.alloc_count,
                   py::arg("free_count") = s.free_count,
                   py::arg("region_count") = s.region_count);
}

inline py::list memory_regions_list() {
   py::list out;
   for (const Region &r : default_pool().regions()) {
      out.append(
          py::dict(py::arg("address") = std::bit_cast<std::uintptr_t>(r.ptr),
                   py::arg("size") = r.size));
   }
   return out;
}

inline py::list memory_chunks_list() {
   const FUAllocator &pool = default_pool();
   py::list out;
   for (const Chunk &c : pool.chunks()) {
      if (c.size == 0) {
         continue; // merged away
      }
      out.append(
          py::dict(py::arg("address") = std::bit_cast<std::uintptr_t>(c.ptr),
                   py::arg("size") = c.size,
                   py::arg("requested_size") = c.requested_size,
                   py::arg("in_use") = c.in_use,
                   py::arg("reusable") = !c.in_use && pool.is_reusable(c),
                   py::arg("tag") = c.tag));
   }
   return out;
}

inline void bind_memory(py::module_ &m, const char *name) {
   using fusion::memory::EventKind;
   using fusion::memory::MemoryEvent;
   using fusion::memory::MemoryRecorder;
   using fusion::memory::recorder;

   PYBIND11_NUMPY_DTYPE(MemoryEvent, time_ns, address, requested_size, size,
                        requested_bytes, allocated_bytes, reserved_bytes,
                        allocator_id, tag, kind);

   auto mem = m.def_submodule(name, "Allocator stats and memory recording");

   mem.attr("ALLOC") = static_cast<int>(EventKind::kAlloc);
   mem.attr("FREE") = static_cast<int>(EventKind::kFree);
   mem.attr("REGION_ACQUIRE") = static_cast<int>(EventKind::kRegionAcquire);
   mem.attr("TAG_BEGIN") = static_cast<int>(EventKind::kTagBegin);
   mem.attr("TAG_END") = static_cast<int>(EventKind::kTagEnd);
   mem.attr("DEFAULT_CAPACITY") = std::size_t{MemoryRecorder::kDefaultCapacity};

   mem.def(
       "start", [](std::size_t capacity) { recorder().start(capacity); },
       py::arg("capacity") = std::size_t{MemoryRecorder::kDefaultCapacity},
       "Start recording, discarding any previous recording.");
   mem.def("stop", [] { recorder().stop(); }, "Stop recording.");
   mem.def("is_recording", &fusion::memory::is_recording);
   mem.def(
       "events",
       [] {
          const auto events = recorder().events();
          return py::array_t<MemoryEvent>(
              static_cast<py::ssize_t>(events.size()), events.data());
       },
       "Recorded events, oldest first, as a structured NumPy array.");
   mem.def(
       "dropped", [] { return recorder().dropped(); },
       "Number of events overwritten because the buffer was full.");
   mem.def(
       "tags",
       [] {
          py::list out;
          for (const auto &node : fusion::memory::tag_nodes()) {
             out.append(py::make_tuple(node.parent, node.name));
          }
          return out;
       },
       "(parent id, name) for every tag, indexed by tag id. 0 is the root.");

   mem.def("stats", &memory_stats_dict, "Counters for the default allocator.");
   mem.def(
       "reset_peak_stats", [] { default_pool().reset_peak_stats(); },
       "Reset peak counters to current usage.");
   mem.def("regions", &memory_regions_list,
           "Regions held by the default allocator.");
   mem.def("chunks", &memory_chunks_list,
           "Live and free chunks in the default allocator.");

   py::class_<PyTagScope>(mem, "TagScope")
       .def(py::init<std::string>(), py::arg("name"))
       .def("__enter__", [](PyTagScope &self) { self.enter(); })
       .def("__exit__", [](PyTagScope &self, const py::args &) {
          self.exit();
          return false;
       });
}

#endif // BIND_MEMORY_HPP
