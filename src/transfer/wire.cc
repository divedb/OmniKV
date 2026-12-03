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

#include "omnikv/transfer/wire.h"

#include <cstring>

#include "absl/strings/str_cat.h"

namespace omnikv::transfer::wire {
namespace {

/// \brief Appends a little-endian u16 (host-independent encoding).
void Put16(char* out, uint16_t v) {
  out[0] = static_cast<char>(v & 0xFF);
  out[1] = static_cast<char>((v >> 8) & 0xFF);
}

/// \brief Appends a little-endian u32.
void Put32(char* out, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    out[i] = static_cast<char>((v >> (8 * i)) & 0xFF);
  }
}

/// \brief Appends a little-endian u64.
void Put64(char* out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    out[i] = static_cast<char>((v >> (8 * i)) & 0xFF);
  }
}

/// \brief Reads a little-endian u16 at `in`.
uint16_t Get16(const char* in) {
  return static_cast<uint16_t>(
      static_cast<uint8_t>(in[0]) |
      (static_cast<uint16_t>(static_cast<uint8_t>(in[1])) << 8));
}

/// \brief Reads a little-endian u32 at `in`.
uint32_t Get32(const char* in) {
  uint32_t v = 0;
  for (int i = 0; i < 4; ++i) {
    v |= static_cast<uint32_t>(static_cast<uint8_t>(in[i])) << (8 * i);
  }
  return v;
}

/// \brief Reads a little-endian u64 at `in`.
uint64_t Get64(const char* in) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(static_cast<uint8_t>(in[i])) << (8 * i);
  }
  return v;
}

}  // namespace

void SerializeFrameHeader(const FrameHeader& header, char* out) {
  Put16(out + 0, header.magic);
  out[2] = static_cast<char>(header.version);
  out[3] = static_cast<char>(static_cast<uint8_t>(header.type));
  Put32(out + 4, header.stream_id);
  Put32(out + 8, header.flags);
  Put32(out + 12, header.deadline_ms);
  Put32(out + 16, header.length);
}

bool DeserializeFrameHeader(const char* in, FrameHeader* header) {
  const uint16_t magic = Get16(in);
  const uint8_t version = static_cast<uint8_t>(in[2]);
  if (magic != kFrameMagic || version != kProtocolVersion) return false;
  header->magic = magic;
  header->version = version;
  header->type = static_cast<FrameType>(static_cast<uint8_t>(in[3]));
  header->stream_id = Get32(in + 4);
  header->flags = Get32(in + 8);
  header->deadline_ms = Get32(in + 12);
  header->length = Get32(in + 16);
  return true;
}

void SerializeHandle(const Handle& handle, char* out) {
  Put32(out + 0, handle.segment_id);
  Put64(out + 4, handle.incarnation);
  Put64(out + 12, handle.offset);
  Put64(out + 20, handle.length);
}

bool DeserializeHandle(const char* in, size_t len, Handle* handle) {
  if (len < kHandleSize) return false;
  handle->segment_id = Get32(in + 0);
  handle->incarnation = Get64(in + 4);
  handle->offset = Get64(in + 12);
  handle->length = Get64(in + 20);
  return true;
}

void SerializeStatus(Status status, char* out) {
  Put32(out, static_cast<uint32_t>(status));
}

Status DeserializeStatus(const char* in, size_t len) {
  if (len < kStatusSize) return Status::kMalformed;
  return static_cast<Status>(Get32(in));
}

std::vector<char> EncodeHandshakeRequest(absl::string_view auth_token) {
  // Layout: magic[4] version u8 token[kAuthTokenSize] flags u32. The
  // token is zero padded; both sides compare the full padded blob, so
  // master-issued token strings never mismatch by truncation.
  std::vector<char> out(kHandshakeRequestSize, 0);
  std::memcpy(out.data(), kHandshakeMagic, 4);
  out[4] = static_cast<char>(kProtocolVersion);
  const size_t token_len =
      auth_token.size() < kAuthTokenSize ? auth_token.size() : kAuthTokenSize;
  std::memcpy(out.data() + 5, auth_token.data(), token_len);
  Put32(out.data() + 5 + kAuthTokenSize, 0);  // flags: reserved
  return out;
}

std::vector<char> EncodeHandshakeResponse(uint32_t status,
                                          uint32_t max_frame_size) {
  // Layout: magic[4] status u32 version u8 max_stream u32 max_frame u32.
  std::vector<char> out(kHandshakeResponseSize, 0);
  std::memcpy(out.data(), kHandshakeMagic, 4);
  Put32(out.data() + 4, status);
  out[8] = static_cast<char>(kProtocolVersion);
  Put32(out.data() + 9, 0);  // max_stream: reserved
  Put32(out.data() + 13, max_frame_size);
  return out;
}

bool DeserializeHandshakeRequest(absl::string_view data,
                                 std::string* auth_token) {
  if (data.size() < kHandshakeRequestSize) return false;
  if (std::memcmp(data.data(), kHandshakeMagic, 4) != 0) return false;
  if (static_cast<uint8_t>(data[4]) != kProtocolVersion) return false;
  // The full padded field: the server compares the padded blob too.
  auth_token->assign(data.data() + 5, kAuthTokenSize);
  return true;
}

bool DeserializeHandshakeResponse(absl::string_view data, uint32_t* status,
                                  uint32_t* max_frame_size) {
  if (data.size() < kHandshakeResponseSize) return false;
  if (std::memcmp(data.data(), kHandshakeMagic, 4) != 0) return false;
  *status = Get32(data.data() + 4);
  if (static_cast<uint8_t>(data[8]) != kProtocolVersion) return false;
  *max_frame_size = Get32(data.data() + 13);
  return true;
}

std::vector<char> EncodeWriteRequest(uint32_t stream_id, uint32_t deadline_ms,
                                     const Handle& handle,
                                     absl::string_view data, bool last) {
  std::vector<char> out(kFrameHeaderSize + kHandleSize);
  const FrameHeader header{kFrameMagic,     kProtocolVersion,
                           FrameType::kWriteRequest, stream_id,
                           last ? kFlagLastFrame : 0, deadline_ms,
                           static_cast<uint32_t>(kHandleSize + data.size())};
  SerializeFrameHeader(header, out.data());
  SerializeHandle(handle, out.data() + kFrameHeaderSize);
  return out;
}

std::vector<char> EncodeReadRequest(uint32_t stream_id, uint32_t deadline_ms,
                                    const Handle& handle) {
  std::vector<char> out(kFrameHeaderSize + kHandleSize);
  const FrameHeader header{kFrameMagic,     kProtocolVersion,
                           FrameType::kReadRequest,  stream_id,
                           0,                        deadline_ms,
                           static_cast<uint32_t>(kHandleSize)};
  SerializeFrameHeader(header, out.data());
  SerializeHandle(handle, out.data() + kFrameHeaderSize);
  return out;
}

std::vector<char> EncodeCancel(uint32_t stream_id) {
  std::vector<char> out(kFrameHeaderSize);
  const FrameHeader header{kFrameMagic, kProtocolVersion, FrameType::kCancel,
                           stream_id,   0,                0,
                           0};
  SerializeFrameHeader(header, out.data());
  return out;
}

std::vector<char> EncodeStatusFrame(FrameType type, uint32_t stream_id,
                                    Status status) {
  std::vector<char> out(kFrameHeaderSize + kStatusSize);
  const FrameHeader header{kFrameMagic, kProtocolVersion, type,
                           stream_id,   0,                0,
                           static_cast<uint32_t>(kStatusSize)};
  SerializeFrameHeader(header, out.data());
  SerializeStatus(status, out.data() + kFrameHeaderSize);
  return out;
}

std::vector<char> EncodeReadDataHeader(uint32_t stream_id,
                                       uint32_t chunk_length, bool last) {
  std::vector<char> out(kFrameHeaderSize);
  const FrameHeader header{
      kFrameMagic, kProtocolVersion, FrameType::kReadData, stream_id,
      last ? kFlagLastFrame : 0, 0, chunk_length};
  SerializeFrameHeader(header, out.data());
  return out;
}

}  // namespace omnikv::transfer::wire
