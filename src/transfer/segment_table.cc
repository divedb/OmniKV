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

#include "omnikv/transfer/segment_table.h"

#include "absl/status/status.h"

namespace omnikv::transfer {

void SegmentTable::Register(uint32_t segment_id, uint64_t incarnation,
                            void* base, uint64_t size) {
  absl::WriterMutexLock guard(mu_);
  segments_[segment_id] = Segment{incarnation, base, size};
}

void SegmentTable::Unregister(uint32_t segment_id) {
  absl::WriterMutexLock guard(mu_);
  segments_.erase(segment_id);
}

void SegmentTable::Clear() {
  absl::WriterMutexLock guard(mu_);
  segments_.clear();
}

SegmentTable::ValidationResult SegmentTable::Validate(
    const wire::Handle& handle) const {
  void* base = nullptr;
  uint64_t length = 0;
  return ValidateAndResolve(handle, &base, &length);
}

SegmentTable::ValidationResult SegmentTable::ValidateAndResolve(
    const wire::Handle& handle, void** out_base, uint64_t* out_length) const {
  absl::ReaderMutexLock guard(mu_);
  auto it = segments_.find(handle.segment_id);
  if (it == segments_.end()) return ValidationResult::kUnknownSegment;
  const Segment& segment = it->second;
  if (segment.incarnation != handle.incarnation) {
    return ValidationResult::kFenced;
  }
  // Careful with overflow: validate offset + length <= size in u128-space
  // via decomposition (avoids relying on __int128 for portability).
  if (handle.offset > segment.size ||
      handle.length > segment.size - handle.offset) {
    return ValidationResult::kOutOfRange;
  }
  *out_base = static_cast<char*>(segment.base) + handle.offset;
  *out_length = handle.length;
  return ValidationResult::kOk;
}

size_t SegmentTable::Size() const {
  absl::ReaderMutexLock guard(mu_);
  return segments_.size();
}

wire::Status SegmentTable::ToWireStatus(ValidationResult result) {
  switch (result) {
    case ValidationResult::kOk:
      return wire::Status::kCompleted;
    case ValidationResult::kUnknownSegment:
    case ValidationResult::kFenced:
      return wire::Status::kFenced;
    case ValidationResult::kOutOfRange:
      return wire::Status::kOutOfRange;
  }
  return wire::Status::kFenced;
}

}  // namespace omnikv::transfer
