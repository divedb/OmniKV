// Copyright 2026 OmniKV Contributors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
// implied. See the License for the specific language governing
// permissions and limitations under the License.

/// \file omnikv_python.cc
/// \brief nanobind bindings for the OmniKV Python SDK (F11).
/// \details
/// The binding mirrors the C++ `omnikv::store::Store` surface with
/// Pythonic semantics:
/// - `put_batch(items)` accepts (key, value) pairs of str or any
///   bytes-like object (bytes, bytearray, memoryview, array, ...) and
///   returns the per-object status codes (ints; 0 = OK) — partial
///   success is explicit, never swallowed (F10).
/// - `get_batch(keys)` returns a list of `bytes | None` (None = miss,
///   matching Mooncake's Python semantics for easy porting).
/// - Engine-level failures raise `OmniKVError` carrying the domain
///   status code.
/// - Zero-copy inputs (near-term F11 item): keys and values are
///   passed to the C++ store as `absl::string_view`s pointing
///   directly into Python-owned buffers — no per-call `std::string`
///   copies. bytes-like objects are viewed in place through the
///   buffer protocol; `str` is viewed through its cached UTF-8 form
///   (stable because str is immutable). The owning Python objects
///   are referenced for the call duration, matching the C++ SDK's
///   caller-pins-buffers contract (memory-management.md §3).
/// - GIL handling: buffer setup runs with the GIL held (O(1) per
///   object); the GIL is released around the blocking C++ store
///   calls so inference threads overlap transfers. Buffer release
///   also runs with the GIL held (after the call). Mutating a
///   passed bytearray from another thread while a call is in flight
///   is a data race, as with any zero-copy API.
/// \see python/omnikv/__init__.py for the package surface (Status
/// enum, thin async wrappers).

#include <nanobind/nanobind.h>
// STL type casters are opt-in in nanobind (unlike pybind11):
#include <nanobind/stl/pair.h>    // tuple <-> std::pair
#include <nanobind/stl/string.h>  // str <-> std::string
#include <nanobind/stl/vector.h>  // list <-> std::vector

#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "absl/types/span.h"
#include "omnikv/core/status.h"
#include "omnikv/store/store.h"

namespace nb = nanobind;
using omnikv::ErrorCode;
using omnikv::store::Store;

namespace {

/// \brief Raised for engine-level failures (master unreachable, store
/// misuse). Carries the OmniKV domain status code.
class OmniKVError : public std::exception {
 public:
  OmniKVError(ErrorCode code, std::string message)
      : code_(code), message_(std::move(message)) {}
  const char* what() const noexcept override { return message_.c_str(); }
  ErrorCode code() const { return code_; }

 private:
  ErrorCode code_;
  std::string message_;
};

/// \brief Converts an absl::Status into an OmniKVError.
[[noreturn]] void Raise(const absl::Status& status) {
  throw OmniKVError(omnikv::GetErrorCode(status),
                    std::string(status.message()));
}

/// \brief Pins a Python key or value argument for the duration of a
///        store call and exposes its bytes as an absl::string_view.
/// \details
/// Zero-copy (requirements.md §3.2 near-term Python item): the view
/// points into Python-owned memory instead of a per-call
/// `std::string` copy.
/// - bytes-like objects (bytes, bytearray, memoryview, array.array,
///   numpy buffers, ...) are pinned via the buffer protocol and
///   viewed in place. Only contiguous buffers are accepted;
///   non-contiguous memoryviews fail with a clear TypeError.
/// - `str` is viewed through its cached UTF-8 form. CPython
///   materializes that cache on first request; it is stable for the
///   object's lifetime because str is immutable. This matches the
///   previous copy-based semantics exactly (UTF-8 encoding).
///
/// Contract (memory-management.md §3): the owner is referenced for
/// the call, so the buffer cannot be freed underneath the transfer
/// engine. Mutating a writable buffer (bytearray) from another
/// Python thread while the call is in flight is a data race, as with
/// the C++ SDK's caller-pins contract.
///
/// GIL: construction and destruction run with the GIL held (the
/// binding frame, before/after gil_scoped_release); the engine reads
/// the immutable view with the GIL released.
class PinnedArg {
 public:
  /// \brief Pins `object` (str or bytes-like) and exposes its view.
  /// \throw nb::type_error when the argument is neither str nor a
  ///        contiguous bytes-like object.
  explicit PinnedArg(const nb::handle& object) {
    if (nb::isinstance<nb::str>(object)) {
      Py_ssize_t size = 0;
      const char* data = PyUnicode_AsUTF8AndSize(object.ptr(), &size);
      if (data == nullptr) {
        nb::raise_python_error();
      }
      owner_ = nb::borrow<nb::object>(object);
      view_ = absl::string_view(data, static_cast<size_t>(size));
      return;
    }
    if (PyObject_GetBuffer(object.ptr(), &buffer_, PyBUF_SIMPLE) == 0) {
      owner_ = nb::borrow<nb::object>(object);
      view_ = absl::string_view(
          static_cast<const char*>(buffer_.buf),
          static_cast<size_t>(buffer_.len));
      return;
    }
    // Distinguish "exports buffers, but not simple/contiguous" from
    // "does not export buffers at all" so the error is actionable.
    const bool noncontiguous = PyErr_ExceptionMatches(PyExc_BufferError);
    PyErr_Clear();
    if (noncontiguous) {
      throw nb::type_error(
          "bytes-like arguments must expose a contiguous buffer "
          "(e.g. bytes, bytearray, or a C-contiguous memoryview)");
    }
    throw nb::type_error("keys and values must be str or bytes-like");
  }

  /// \brief Releases the buffer view with the GIL held.
  ~PinnedArg() {
    if (buffer_.obj != nullptr) {
      PyBuffer_Release(&buffer_);
    }
  }

  PinnedArg(const PinnedArg&) = delete;
  PinnedArg& operator=(const PinnedArg&) = delete;

  /// \brief Transferable: vector growth moves pins without releasing.
  PinnedArg(PinnedArg&& other) noexcept
      : owner_(std::move(other.owner_)),
        buffer_(other.buffer_),
        view_(other.view_) {
    other.buffer_.obj = nullptr;  // moved-from: destructor skips release
  }
  PinnedArg& operator=(PinnedArg&&) = delete;

  /// \brief The pinned bytes (valid while this object is alive).
  absl::string_view view() const { return view_; }

 private:
  nb::object owner_;      ///< pins the Python owner for the call
  Py_buffer buffer_{};    ///< set when the buffer protocol is used
  absl::string_view view_;
};

/// \brief True for engine-level failures that fail every object in a
/// batch (master unreachable / deadline / internal). The Python layer
/// raises these instead of returning codes: partial success is
/// per-object, total failure is an exception (F10 semantics).
bool IsEngineLevel(ErrorCode code) {
  return code == ErrorCode::kUnavailable ||
         code == ErrorCode::kDeadlineExceeded ||
         code == ErrorCode::kInternal;
}

/// \brief Raises OmniKVError when a whole batch failed at the engine
/// level (uniform status, engine-level code).
template <typename ResultRange>
void MaybeRaiseEngineError(const ResultRange& results) {
  if (results.empty()) return;
  const auto& first = results.front();
  const auto code = first.status;
  if (!IsEngineLevel(code)) return;
  for (const auto& result : results) {
    if (result.status != code) return;  // mixed: per-object semantics
  }
  std::string message = "engine-level failure: ";
  message += omnikv::ToString(code);
  throw OmniKVError(code, std::move(message));
}

/// \brief Python-facing holder (nanobind needs a constructible type).
/// \details Thin owner over `Store`; its methods are pure C++ so the
/// binding lambdas can release the GIL around exactly the blocking
/// call (buffer setup happens GIL-held in the lambdas).
class PyStore {
 public:
  /// \brief Opens a store connected to a master.
  /// \param[in] master master address "host:port"
  /// \param[in] transfer_deadline_ms data-plane deadline (0: default)
  /// \param[in] replica_failover_rounds get failover rounds (0: default)
  /// \throw OmniKVError when the master is unreachable.
  PyStore(const std::string& master, int transfer_deadline_ms,
          int replica_failover_rounds) {
    Store::Options options;
    options.master_addr = master;
    if (transfer_deadline_ms > 0) {
      options.transfer_deadline_ms =
          static_cast<uint32_t>(transfer_deadline_ms);
    }
    if (replica_failover_rounds > 0) {
      options.replica_failover_rounds = replica_failover_rounds;
    }
    auto opened = Store::Open(options);
    if (!opened.ok()) Raise(opened.status());
    store_ = std::move(opened).value();
  }

  /// \brief Pure-C++ batch put (GIL released by the caller's lambda).
  std::vector<Store::PutResult> Put(
      const std::vector<Store::PutEntry>& entries) {
    return store_->PutBatch(absl::MakeSpan(entries));
  }

  /// \brief Pure-C++ batch get (GIL released by the caller's lambda).
  std::vector<Store::GetResult> Get(
      const std::vector<Store::GetEntry>& entries) {
    return store_->GetBatch(absl::MakeSpan(entries));
  }

  /// \brief Pure-C++ batch remove (GIL released by the caller's lambda).
  std::vector<ErrorCode> Remove(const std::vector<absl::string_view>& keys) {
    return store_->RemoveBatch(absl::MakeSpan(keys));
  }

  /// \brief Pure-C++ batch exists (GIL released by the caller's lambda).
  std::vector<ErrorCode> Exists(const std::vector<absl::string_view>& keys) {
    return store_->ExistsBatch(absl::MakeSpan(keys));
  }

 private:
  std::unique_ptr<Store> store_;
};

}  // namespace

NB_MODULE(_omnikv, m) {
  m.doc() = "OmniKV Python SDK (nanobind bindings)";

  // Status codes mirror omnikv::ErrorCode (docs/protocol.md §6); the
  // Python layer re-exports them as a proper enum.
  m.attr("OK") = nb::int_(static_cast<int32_t>(ErrorCode::kOk));
  m.attr("ALREADY_EXISTS") =
      nb::int_(static_cast<int32_t>(ErrorCode::kAlreadyExists));
  m.attr("NOT_FOUND") = nb::int_(static_cast<int32_t>(ErrorCode::kNotFound));
  m.attr("LEASED") = nb::int_(static_cast<int32_t>(ErrorCode::kLeased));
  m.attr("NO_CAPACITY") =
      nb::int_(static_cast<int32_t>(ErrorCode::kNoCapacity));
  m.attr("DRAINING") = nb::int_(static_cast<int32_t>(ErrorCode::kDraining));
  m.attr("PEER_UNREACHABLE") =
      nb::int_(static_cast<int32_t>(ErrorCode::kPeerUnreachable));
  m.attr("TRANSFER_TIMEOUT") =
      nb::int_(static_cast<int32_t>(ErrorCode::kTransferTimeout));
  m.attr("UNAVAILABLE") = nb::int_(static_cast<int32_t>(ErrorCode::kUnavailable));

  // C++ OmniKVError -> Python omnikv.OmniKVError (with .code).
  nb::exception<OmniKVError>(m, "OmniKVError");

  nb::class_<PyStore>(m, "Store")
      .def(nb::init<const std::string&, int, int>(),
           nb::arg("master"), nb::arg("transfer_deadline_ms") = 0,
           nb::arg("replica_failover_rounds") = 0,
           "Opens a store connected to the given master address.")
      .def(
          "put_batch",
          [](PyStore& self, const nb::list& items) {
            // Pin every key and value up front: the views point into
            // Python-owned buffers (zero-copy) and the owners are
            // referenced until the call returns (memory-management.md
            // §3). Buffer setup is O(1) per object, GIL-held.
            std::vector<PinnedArg> pinned;
            pinned.reserve(items.size() * 2);
            for (const nb::handle item : items) {
              const nb::tuple pair = nb::cast<nb::tuple>(item);
              pinned.emplace_back(pair[0]);
              pinned.emplace_back(pair[1]);
            }
            std::vector<Store::PutEntry> entries;
            entries.reserve(items.size());
            for (size_t i = 0; i < items.size(); ++i) {
              entries.push_back(
                  {pinned[2 * i].view(), pinned[2 * i + 1].view()});
            }
            std::vector<Store::PutResult> results;
            {
              nb::gil_scoped_release release;
              results = self.Put(entries);
            }
            MaybeRaiseEngineError(results);
            std::vector<int32_t> codes;
            codes.reserve(results.size());
            for (const auto& result : results) {
              codes.push_back(static_cast<int32_t>(result.status));
            }
            return codes;
          },
          nb::arg("items"),
          "Stores a batch; returns per-object status codes (0 = OK). "
          "Values may be str or any contiguous bytes-like object and "
          "are passed without copying.")
      .def(
          "get_batch",
          [](PyStore& self, const nb::list& keys) {
            std::vector<PinnedArg> pinned;
            pinned.reserve(keys.size());
            for (const nb::handle key : keys) {
              pinned.emplace_back(key);
            }
            std::vector<Store::GetEntry> entries;
            entries.reserve(pinned.size());
            for (const auto& key : pinned) {
              entries.push_back({key.view()});
            }
            std::vector<Store::GetResult> results;
            {
              nb::gil_scoped_release release;
              results = self.Get(entries);
            }
            MaybeRaiseEngineError(results);
            nb::list out;
            for (auto& result : results) {
              if (result.status == ErrorCode::kOk) {
                out.append(
                    nb::bytes(result.value.data(), result.value.size()));
              } else {
                out.append(nb::none());
              }
            }
            return out;
          },
          nb::arg("keys"),
          "Fetches a batch; returns bytes or None per key.")
      .def(
          "remove_batch",
          [](PyStore& self, const nb::list& keys) {
            std::vector<PinnedArg> pinned;
            pinned.reserve(keys.size());
            for (const nb::handle key : keys) {
              pinned.emplace_back(key);
            }
            std::vector<absl::string_view> views;
            views.reserve(pinned.size());
            for (const auto& key : pinned) views.push_back(key.view());
            std::vector<ErrorCode> results;
            {
              nb::gil_scoped_release release;
              results = self.Remove(views);
            }
            std::vector<bool> out;
            out.reserve(results.size());
            for (ErrorCode code : results) {
              out.push_back(code == ErrorCode::kOk);
            }
            return out;
          },
          nb::arg("keys"),
          "Removes objects; returns per-key success.")
      .def(
          "exists_batch",
          [](PyStore& self, const nb::list& keys) {
            std::vector<PinnedArg> pinned;
            pinned.reserve(keys.size());
            for (const nb::handle key : keys) {
              pinned.emplace_back(key);
            }
            std::vector<absl::string_view> views;
            views.reserve(pinned.size());
            for (const auto& key : pinned) views.push_back(key.view());
            std::vector<ErrorCode> results;
            {
              nb::gil_scoped_release release;
              results = self.Exists(views);
            }
            std::vector<bool> out;
            out.reserve(results.size());
            for (ErrorCode code : results) {
              out.push_back(code == ErrorCode::kOk);
            }
            return out;
          },
          nb::arg("keys"),
          "Checks existence; returns per-key bool.");
}
