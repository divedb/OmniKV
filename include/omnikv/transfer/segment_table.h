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

#ifndef OMNIKV_TRANSFER_SEGMENT_TABLE_H_
#define OMNIKV_TRANSFER_SEGMENT_TABLE_H_

#include <cstdint>

#include "absl/container/flat_hash_map.h"
#include "absl/synchronization/mutex.h"
#include "omnikv/transfer/wire.h"

namespace omnikv::transfer {

/// \brief Worker-local registry of owned segments for data-plane
///        capability validation.
/// \details
/// Implements the validation rules of docs/protocol.md §4.4: before any
/// memory access, the segment owner checks that (1) the segment is
/// registered, (2) the handle's incarnation matches (stale references
/// from pre-restart clients fail with kFenced — G8), and (3) offset +
/// length stay within the segment. The master is authoritative for
/// *which* handles are allocated; this table is the owner-side defense
/// in depth that makes raw-address trust impossible.
///
/// Thread-safety: registration takes a writer lock; validation takes a
/// reader lock. All methods are non-blocking (no I/O, bounded work).
/// Memory-safety note: the pointed-to segment memory is owned by the
/// worker process and must outlive all registered entries.
class SegmentTable {
 public:
  /// \brief Registers a locally-owned segment.
  /// \param[in] segment_id master-assigned id
  /// \param[in] incarnation owning worker's incarnation
  /// \param[in] base local virtual address of the segment
  /// \param[in] size segment size in bytes
  /// \note Re-registration of the same id replaces the entry (worker
  ///       re-mount semantics).
  void Register(uint32_t segment_id, uint64_t incarnation, void* base,
                uint64_t size);

  /// \brief Unregisters a segment (subsequent accesses fail kFenced).
  void Unregister(uint32_t segment_id);

  /// \brief Removes all entries (shutdown).
  void Clear();

  /// \brief Validation outcome (maps to wire::Status).
  enum class ValidationResult {
    kOk,
    kUnknownSegment,  ///< id not registered (kFenced on the wire)
    kFenced,          ///< incarnation mismatch (G8)
    kOutOfRange,      ///< offset+length beyond the segment
  };

  /// \brief Validates a handle without resolving it.
  ValidationResult Validate(const wire::Handle& handle) const;

  /// \brief Validates a handle and resolves it to local memory.
  /// \param[in] handle capability from the wire
  /// \param[out] out_base local address of `handle.offset`
  /// \param[out] out_length validated byte count
  /// \retval ValidationResult::kOk `*out_base`/`*out_length` are valid
  /// \warning No byte is touched unless this returns kOk.
  ValidationResult ValidateAndResolve(const wire::Handle& handle,
                                       void** out_base,
                                       uint64_t* out_length) const;

  /// \brief Number of registered segments.
  size_t Size() const;

  /// \brief Maps a validation result to its wire status.
  static wire::Status ToWireStatus(ValidationResult result);

 private:
  struct Segment {
    uint64_t incarnation;
    void* base;
    uint64_t size;
  };

  mutable absl::Mutex mu_;
  absl::flat_hash_map<uint32_t, Segment> segments_ ABSL_GUARDED_BY(mu_);
};

}  // namespace omnikv::transfer

#endif  // OMNIKV_TRANSFER_SEGMENT_TABLE_H_
