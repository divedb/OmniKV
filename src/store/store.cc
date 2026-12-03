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

#include "omnikv/store/store.h"

#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/strings/str_cat.h"
#include "omnikv/client/master_client.h"
#include "omnikv/master/v1/master.pb.h"
#include "omnikv/transfer/transfer_engine.h"

namespace omnikv::store {
namespace pb = ::omnikv::master::v1;

namespace {
/// \brief Slice ceiling (segment slab size, protocol.md §2).
constexpr uint64_t kMaxSlice = 4ULL << 20;

/// \brief Maps a proto status to the domain code.
ErrorCode FromProto(pb::StatusProto status) {
  return static_cast<ErrorCode>(static_cast<int32_t>(status));
}

/// \brief Builds slice lengths for a value (4 MiB slices).
std::vector<uint64_t> SliceLengths(uint64_t value_length) {
  std::vector<uint64_t> lengths;
  uint64_t remaining = value_length;
  while (remaining > 0) {
    lengths.push_back(remaining > kMaxSlice ? kMaxSlice : remaining);
    remaining -= lengths.back();
  }
  return lengths;
}
}  // namespace

absl::StatusOr<std::unique_ptr<Store>> Store::Open(const Options& options) {
  auto store = std::unique_ptr<Store>(new Store(options));
  absl::Status connected = store->master_->Connect();
  if (!connected.ok()) return connected;
  return store;
}

Store::Store(const Options& options) : options_(options) {
  master_ = std::make_unique<client::MasterClient>(
      options_.master_addr, options_.master_timeout_ms);
  transfer::TransferEngine::Options engine_options;
  engine_options.reactor_count = options_.reactor_count;
  engine_options.connections_per_endpoint = options_.connections_per_endpoint;
  engine_options.default_deadline_ms = options_.transfer_deadline_ms;
  engine_ = std::make_unique<transfer::TransferEngine>(engine_options);
}

Store::~Store() = default;

std::vector<Store::PutResult> Store::PutBatch(
    absl::Span<const PutEntry> entries) {
  std::vector<PutResult> results(entries.size(), PutResult{});
  if (entries.empty()) return results;
  if (entries.size() > options_.max_batch_objects) {
    for (auto& result : results) result.status = ErrorCode::kBatchTooLarge;
    return results;
  }

  // Phase 1: allocate replica handles (one RPC for the whole batch).
  pb::BatchPutStartRequest start;
  for (const PutEntry& entry : entries) {
    pb::PutObjectSpec* spec = start.add_objects();
    spec->set_key(std::string(entry.key));
    spec->set_value_length(entry.value.size());
    for (uint64_t slice : SliceLengths(entry.value.size())) {
      spec->add_slice_lengths(slice);
    }
  }
  absl::StatusOr<pb::BatchPutStartResponse> start_response =
      master_->BatchPutStart(start);
  if (!start_response.ok()) {
    for (auto& result : results) {
      result.status = GetErrorCode(start_response.status());
    }
    return results;
  }
  if (static_cast<size_t>(start_response->results_size()) != entries.size()) {
    for (auto& result : results) result.status = ErrorCode::kInternal;
    return results;
  }

  // Phase 2: transfer every allocated slice in one eventfd-completed
  // batch (mixed endpoints; connection pools per endpoint).
  std::vector<transfer::TransferEngine::Request> requests;
  std::vector<size_t> request_object;  // request -> entry index
  for (size_t i = 0; i < entries.size(); ++i) {
    const pb::ObjectPutStartResult& result = start_response->results(
        static_cast<int>(i));
    if (result.status() != pb::STATUS_OK) {
      results[i].status = FromProto(result.status());
      continue;
    }
    for (const pb::ReplicaProto& replica : result.replicas()) {
      uint64_t offset = 0;
      for (const pb::HandleProto& handle : replica.slices()) {
        if (offset + handle.length() > entries[i].value.size()) break;
        transfer::TransferEngine::Request request;
        request.is_write = true;
        request.handle.segment_id = handle.segment_id();
        request.handle.incarnation = handle.incarnation();
        request.handle.offset = handle.offset();
        request.handle.length = handle.length();
        request.buffer = const_cast<char*>(entries[i].value.data()) + offset;
        request.length = handle.length();
        request.endpoint = replica.endpoint().address();
        request.auth_token = replica.endpoint().auth_token();
        requests.push_back(std::move(request));
        request_object.push_back(i);
        offset += handle.length();
      }
    }
  }

  std::vector<transfer::TransferEngine::Result> transfer_results(
      requests.size(), transfer::TransferEngine::Result{});
  if (!requests.empty()) {
    absl::Status executed = engine_->ExecuteBatch(
        absl::MakeSpan(requests), absl::MakeSpan(transfer_results),
        options_.transfer_deadline_ms);
    if (!executed.ok()) {
      for (auto& result : results) {
        if (result.status == ErrorCode::kOk) {
          result.status = GetErrorCode(executed);
        }
      }
      return results;
    }
  }

  // Phase 3: commit objects whose every write completed; abort the rest.
  pb::BatchPutCommitRequest commit;
  pb::BatchPutAbortRequest abort;
  std::vector<bool> object_ok(entries.size(), true);
  std::vector<ErrorCode> write_error(entries.size(), ErrorCode::kOk);
  for (size_t r = 0; r < requests.size(); ++r) {
    if (transfer_results[r].status != transfer::wire::Status::kCompleted) {
      const size_t object = request_object[r];
      object_ok[object] = false;
      if (write_error[object] == ErrorCode::kOk) {
        write_error[object] = GetErrorCode(
            transfer::TransferEngine::ToDomainStatus(
                transfer_results[r].status));
      }
    }
  }
  for (size_t i = 0; i < entries.size(); ++i) {
    if (results[i].status != ErrorCode::kOk) {
      object_ok[i] = false;  // already failed at PutStart
      continue;
    }
    if (object_ok[i]) {
      commit.add_keys(std::string(entries[i].key));
    } else {
      abort.add_keys(std::string(entries[i].key));
    }
  }
  if (commit.keys_size() > 0) {
    auto commit_response = master_->BatchPutCommit(commit);
    if (commit_response.ok()) {
      // Responses align with the commit request's key order.
      for (int k = 0; k < commit.keys_size(); ++k) {
        for (size_t i = 0; i < entries.size(); ++i) {
          if (!object_ok[i]) continue;
          if (entries[i].key == commit.keys(k)) {
            results[i].status =
                FromProto(commit_response->results(k).status());
            break;
          }
        }
      }
    }
  }
  if (abort.keys_size() > 0) {
    auto aborted = master_->BatchPutAbort(abort);  // best-effort (F9)
    (void)aborted;
  }
  for (size_t i = 0; i < entries.size(); ++i) {
    if (results[i].status == ErrorCode::kOk && !object_ok[i]) {
      results[i].status = write_error[i];
    }
  }
  return results;
}

std::vector<Store::GetResult> Store::GetBatch(
    absl::Span<const GetEntry> entries) {
  std::vector<GetResult> results(entries.size(), GetResult{});
  if (entries.empty()) return results;

  // Phase 1: lookup replica lists (one RPC, renewing read leases).
  pb::BatchLookupRequest lookup;
  lookup.set_renew_lease(true);
  for (const GetEntry& entry : entries) {
    lookup.add_keys(std::string(entry.key));
  }
  absl::StatusOr<pb::BatchLookupResponse> lookup_response =
      master_->BatchLookup(lookup);
  if (!lookup_response.ok()) {
    for (auto& result : results) {
      result.status = GetErrorCode(lookup_response.status());
    }
    return results;
  }

  // Phase 2: fetch from replicas in candidate order with bounded
  // failover rounds (docs/failure-model.md §3).
  std::vector<size_t> replica_index(entries.size(), 0);
  std::vector<bool> resolved(entries.size(), false);
  for (size_t i = 0; i < entries.size(); ++i) {
    const pb::ObjectLookupResult& result =
        lookup_response->results(static_cast<int>(i));
    results[i].status = FromProto(result.status());
    if (result.status() != pb::STATUS_OK) continue;
    results[i].value.resize(result.value_length());
    if (result.replicas_size() == 0) {
      results[i].status = ErrorCode::kInternal;  // OK without replicas
      resolved[i] = true;
    }
  }

  for (int round = 0; round < options_.replica_failover_rounds; ++round) {
    // One read per unresolved object slice (mixed endpoints).
    std::vector<transfer::TransferEngine::Request> requests;
    std::vector<size_t> request_object;
    for (size_t i = 0; i < entries.size(); ++i) {
      if (resolved[i] || results[i].status != ErrorCode::kOk) continue;
      const pb::ObjectLookupResult& result =
          lookup_response->results(static_cast<int>(i));
      if (replica_index[i] >= static_cast<size_t>(result.replicas_size())) {
        results[i].status = ErrorCode::kPeerUnreachable;
        resolved[i] = true;
        continue;
      }
      const pb::ReplicaProto& replica =
          result.replicas(static_cast<int>(replica_index[i]));
      uint64_t offset = 0;
      bool replica_valid = true;
      for (const pb::HandleProto& handle : replica.slices()) {
        if (offset + handle.length() > results[i].value.size()) {
          replica_valid = false;  // malformed replica set; fail over
          break;
        }
        transfer::TransferEngine::Request request;
        request.is_write = false;
        request.handle.segment_id = handle.segment_id();
        request.handle.incarnation = handle.incarnation();
        request.handle.offset = handle.offset();
        request.handle.length = handle.length();
        request.buffer = results[i].value.data() + offset;
        request.length = handle.length();
        request.endpoint = replica.endpoint().address();
        request.auth_token = replica.endpoint().auth_token();
        requests.push_back(std::move(request));
        request_object.push_back(i);
        offset += handle.length();
      }
      if (!replica_valid) {
        replica_index[i]++;
      }
    }
    if (requests.empty()) break;

    std::vector<transfer::TransferEngine::Result> transfer_results(
        requests.size(), transfer::TransferEngine::Result{});
    absl::Status executed = engine_->ExecuteBatch(
        absl::MakeSpan(requests), absl::MakeSpan(transfer_results),
        options_.transfer_deadline_ms);
    if (!executed.ok()) break;

    std::vector<bool> round_ok(entries.size(), true);
    for (size_t r = 0; r < requests.size(); ++r) {
      if (transfer_results[r].status != transfer::wire::Status::kCompleted) {
        round_ok[request_object[r]] = false;
      }
    }
    for (size_t i = 0; i < entries.size(); ++i) {
      if (resolved[i] || results[i].status != ErrorCode::kOk) continue;
      if (round_ok[i]) {
        resolved[i] = true;
      } else {
        replica_index[i]++;  // advance to the next candidate
      }
    }
  }

  for (size_t i = 0; i < entries.size(); ++i) {
    if (results[i].status == ErrorCode::kOk && !resolved[i]) {
      results[i].status = ErrorCode::kPeerUnreachable;
      results[i].value.clear();
    }
  }
  return results;
}

std::vector<ErrorCode> Store::RemoveBatch(
    absl::Span<const absl::string_view> keys) {
  std::vector<ErrorCode> results(keys.size(), ErrorCode::kOk);
  if (keys.empty()) return results;
  pb::BatchRemoveRequest request;
  for (absl::string_view key : keys) {
    request.add_keys(std::string(key));
  }
  absl::StatusOr<pb::BatchRemoveResponse> response =
      master_->BatchRemove(request);
  if (!response.ok()) {
    for (auto& result : results) result = GetErrorCode(response.status());
    return results;
  }
  for (size_t i = 0;
       i < keys.size() && i < static_cast<size_t>(response->results_size());
       ++i) {
    results[i] = FromProto(response->results(static_cast<int>(i)).status());
  }
  return results;
}

std::vector<ErrorCode> Store::ExistsBatch(
    absl::Span<const absl::string_view> keys) {
  std::vector<ErrorCode> results(keys.size(), ErrorCode::kOk);
  if (keys.empty()) return results;
  pb::BatchExistsRequest request;
  for (absl::string_view key : keys) {
    request.add_keys(std::string(key));
  }
  absl::StatusOr<pb::BatchExistsResponse> response =
      master_->BatchExists(request);
  if (!response.ok()) {
    for (auto& result : results) result = GetErrorCode(response.status());
    return results;
  }
  for (size_t i = 0;
       i < keys.size() && i < static_cast<size_t>(response->results_size());
       ++i) {
    results[i] = FromProto(response->results(static_cast<int>(i)).status());
  }
  return results;
}

}  // namespace omnikv::store
