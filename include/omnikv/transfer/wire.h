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

#ifndef OMNIKV_TRANSFER_WIRE_H_
#define OMNIKV_TRANSFER_WIRE_H_

#include <cstdint>
#include <vector>

#include "absl/strings/string_view.h"
#include "absl/types/span.h"

namespace omnikv::transfer::wire {

/// \brief Frame magic ("OK" in little-endian byte order).
constexpr uint16_t kFrameMagic = 0x4F4B;

/// \brief Handshake magic bytes ("OKV1").
constexpr char kHandshakeMagic[4] = {'O', 'K', 'V', '1'};

/// \brief Data-plane protocol version (bump on breaking changes).
constexpr uint8_t kProtocolVersion = 1;

/// \brief Maximum payload bytes per data frame (protocol.md §4.1).
constexpr uint32_t kDefaultMaxFrameSize = 1 << 20;

/// \brief Frame flag: marks the final data chunk of a write stream.
/// \details v1 detail not in the original protocol.md sketch: write
/// chunking needs an end-of-stream marker so the server can emit a
/// single WRITE_ACK per stream (documented amendment).
constexpr uint32_t kFlagLastFrame = 0x1;

/// \brief Wire frame types (protocol.md §4.2).
enum class FrameType : uint8_t {
  kWriteRequest = 0x10,  ///< client->server: handle + data chunk
  kReadRequest = 0x11,   ///< client->server: handle
  kCancel = 0x12,        ///< client->server: abort a stream
  kWriteAck = 0x20,      ///< server->client: terminal write status
  kReadData = 0x21,      ///< server->client: data chunk
  kReadEof = 0x22,       ///< server->client: terminal read status
  kError = 0x23,         ///< either direction: connection-level error
};

/// \brief Transfer status codes on the wire (protocol.md §4.3).
enum class Status : uint32_t {
  kCompleted = 0,
  kFailed = 1,
  kTimeout = 2,
  kCanceled = 3,
  kFenced = 4,
  kOutOfRange = 5,
  kAuthFailed = 6,
  kMalformed = 7,
  kOverloaded = 8,
  kPeerUnreachable = 9,  ///< connect failed / peer hung up mid-transfer
};

/// \brief Capability handle as carried in request payloads.
struct Handle {
  uint32_t segment_id;
  uint64_t incarnation;
  uint64_t offset;
  uint64_t length;
};

/// \brief Parsed frame header (host order).
struct FrameHeader {
  uint16_t magic;
  uint8_t version;
  FrameType type;
  uint32_t stream_id;
  uint32_t flags;
  uint32_t deadline_ms;
  uint32_t length;  // payload bytes following the header
};

/// \brief Fixed-size auth token field (zero padded on the wire).
/// \details v1 amendment: the original sketch reserved a u128; a 32-byte
/// field avoids truncation mismatches — both sides compare the padded
/// blob, so master-issued token strings of any length up to 32 match.
constexpr size_t kAuthTokenSize = 32;

// Fixed wire sizes (all little-endian, packed; see protocol.md §4).
constexpr size_t kFrameHeaderSize = 20;
constexpr size_t kHandshakeRequestSize = 4 + 1 + kAuthTokenSize + 4;
constexpr size_t kHandshakeResponseSize = 17;
constexpr size_t kHandleSize = 28;
constexpr size_t kStatusSize = 4;

/// \brief Serializes a frame header into `out` (kFrameHeaderSize bytes).
/// \param[in] header host-order header
/// \param[out] out destination buffer (at least kFrameHeaderSize bytes)
void SerializeFrameHeader(const FrameHeader& header, char* out);

/// \brief Parses a frame header.
/// \param[in] in source buffer (kFrameHeaderSize bytes)
/// \param[out] header parsed host-order header
/// \retval true magic and version match (payload of `length` bytes follows)
/// \retval false malformed frame (caller closes the connection, MALFORMED)
bool DeserializeFrameHeader(const char* in, FrameHeader* header);

/// \brief Serializes a handle payload (kHandleSize bytes).
void SerializeHandle(const Handle& handle, char* out);

/// \brief Parses a handle payload.
/// \param[in] in source buffer
/// \param[in] len available bytes (must be >= kHandleSize)
/// \param[out] handle parsed handle
/// \retval true parsed successfully
bool DeserializeHandle(const char* in, size_t len, Handle* handle);

/// \brief Serializes a status payload (kStatusSize bytes).
void SerializeStatus(Status status, char* out);

/// \brief Parses a status payload.
Status DeserializeStatus(const char* in, size_t len);

/// \brief Builds the connection handshake request.
/// \param[in] auth_token cluster-internal worker token
/// \return kHandshakeRequestSize bytes.
std::vector<char> EncodeHandshakeRequest(absl::string_view auth_token);

/// \brief Builds the handshake response.
/// \param[in] status 0 = accepted; non-zero (AUTH_FAILED) rejects
/// \param[in] max_frame_size the server's max data frame payload
/// \return kHandshakeResponseSize bytes.
std::vector<char> EncodeHandshakeResponse(uint32_t status,
                                          uint32_t max_frame_size);

/// \brief Parses a handshake request.
/// \param[in] data kHandshakeRequestSize bytes
/// \param[out] auth_token the presented token
/// \retval true well-formed
bool DeserializeHandshakeRequest(absl::string_view data,
                                 std::string* auth_token);

/// \brief Parses a handshake response.
/// \param[in] data kHandshakeResponseSize bytes
/// \param[out] status acceptance status (0 = accepted)
/// \param[out] max_frame_size server's max frame payload
/// \retval true well-formed
bool DeserializeHandshakeResponse(absl::string_view data, uint32_t* status,
                                  uint32_t* max_frame_size);

/// \brief Encodes a WRITE request frame (header + handle + data chunk).
/// \param[in] stream_id stream identifier
/// \param[in] deadline_ms remaining deadline (informational in v1)
/// \param[in] handle capability being written
/// \param[in] data chunk payload (referenced, not copied)
/// \param[in] last true on the final chunk of the stream
/// \return header+handle bytes; the caller appends `data` as a
///         zero-copy send segment (see Connection::Enqueue).
std::vector<char> EncodeWriteRequest(uint32_t stream_id, uint32_t deadline_ms,
                                     const Handle& handle,
                                     absl::string_view data, bool last);

/// \brief Encodes a READ request frame (header + handle).
std::vector<char> EncodeReadRequest(uint32_t stream_id, uint32_t deadline_ms,
                                    const Handle& handle);

/// \brief Encodes a CANCEL frame for a stream.
std::vector<char> EncodeCancel(uint32_t stream_id);

/// \brief Encodes a status-only frame (WRITE_ACK / READ_EOF / ERROR).
std::vector<char> EncodeStatusFrame(FrameType type, uint32_t stream_id,
                                    Status status);

/// \brief Encodes a READ_DATA frame header (payload sent separately).
/// \return header bytes; the caller appends the chunk as a send segment.
std::vector<char> EncodeReadDataHeader(uint32_t stream_id,
                                       uint32_t chunk_length, bool last);

}  // namespace omnikv::transfer::wire

#endif  // OMNIKV_TRANSFER_WIRE_H_
