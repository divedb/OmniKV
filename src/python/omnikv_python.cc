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
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

/// \file omnikv_python.cc
/// \brief nanobind bindings for the OmniKV Python SDK (F11).
/// \details
/// The binding mirrors the C++ `omnikv::store::Store` surface with
/// Pythonic semantics:
/// - `put_batch(items)` accepts (key, value) pairs of str/bytes and
///   returns the per-object status codes (ints; 0 = OK) — partial
///   success is explicit, never swallowed (F10).
/// - `get_batch(keys)` returns a list of `bytes | None` (None = miss,
///   matching Mooncake's Python semantics for easy porting).
/// - Engine-level failures raise `OmniKVError` carrying the domain
///   status code.
/// - GIL handling: Python-object decoding runs with the GIL held; the
///   GIL is released only around the blocking C++ store calls so
///   inference threads overlap transfers.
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

/// \brief Decodes a Python bytes object into a std::string copy.
/// \details nanobind's std::string caster accepts only `str`; bytes
/// need an explicit copy via c_str()/size().
std::string BytesToString(const nb::handle& object) {
  const nb::bytes raw = nb::cast<nb::bytes>(object);
  return std::string(raw.c_str(), raw.size());
}

/// \brief Decodes a Python key (str via UTF-8 or bytes) into bytes.
std::string KeyBytes(const nb::handle& key) {
  if (nb::isinstance<nb::bytes>(key)) {
    return BytesToString(key);
  }
  if (nb::isinstance<nb::str>(key)) {
    return nb::cast<std::string>(key);
  }
  throw nb::type_error("keys must be str or bytes");
}

/// \brief Decodes a Python value (bytes or str) into bytes.
std::string ValueBytes(const nb::handle& value) {
  return KeyBytes(value);  // same decoding rules
}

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
/// call (decoding happens GIL-held in the lambdas).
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
  m.attr("UNAVAILABLE") =
      nb::int_(static_cast<int32_t>(ErrorCode::kUnavailable));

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
            // Decode with the GIL held; the owning strings stay alive
            // in this frame for the call (memory-management.md §3).
            std::vector<std::pair<std::string, std::string>> owned;
            owned.reserve(items.size());
            for (const nb::handle item : items) {
              const nb::tuple pair = nb::cast<nb::tuple>(item);
              owned.emplace_back(KeyBytes(pair[0]), ValueBytes(pair[1]));
            }
            std::vector<Store::PutEntry> entries;
            entries.reserve(owned.size());
            for (const auto& [key, value] : owned) {
              entries.push_back({key, value});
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
          "Stores a batch; returns per-object status codes (0 = OK).")
      .def(
          "get_batch",
          [](PyStore& self, const nb::list& keys) {
            std::vector<std::string> owned;
            owned.reserve(keys.size());
            for (const nb::handle key : keys) {
              owned.push_back(KeyBytes(key));
            }
            std::vector<Store::GetEntry> entries;
            entries.reserve(owned.size());
            for (const auto& key : owned) entries.push_back({key});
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
            std::vector<std::string> owned;
            owned.reserve(keys.size());
            for (const nb::handle key : keys) {
              owned.push_back(KeyBytes(key));
            }
            std::vector<absl::string_view> views;
            views.reserve(owned.size());
            for (const auto& key : owned) views.push_back(key);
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
            std::vector<std::string> owned;
            owned.reserve(keys.size());
            for (const nb::handle key : keys) {
              owned.push_back(KeyBytes(key));
            }
            std::vector<absl::string_view> views;
            views.reserve(owned.size());
            for (const auto& key : owned) views.push_back(key);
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
