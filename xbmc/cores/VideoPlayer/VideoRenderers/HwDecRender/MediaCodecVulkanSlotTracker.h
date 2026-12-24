/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <vector>

class CMediaCodecVulkanSlotTracker
{
public:
  struct Token
  {
    uint32_t slot;
    uint64_t epoch;
    uint64_t generation;
  };

  enum class FenceStatus
  {
    Pending,
    Signaled,
    Failed,
  };

  explicit CMediaCodecVulkanSlotTracker(uint32_t slotCount);
  uint32_t GetSlotCount() const { return static_cast<uint32_t>(m_slots.size()); }

  bool AdvanceGeneration(uint64_t generation);
  std::optional<Token> TryReserve();
  bool CompleteWrite(const Token& token, FenceStatus status);
  bool MarkCheckedOut(const Token& token);
  bool Discard(const Token& token);
  // Reads must be submitted on one GL command stream; a signaled latest serial
  // then also covers every earlier read of this slot.
  std::optional<uint64_t> RecordRead(const Token& token);
  bool CompleteRead(const Token& token, uint64_t serial, FenceStatus status);
  bool Return(const Token& token);
  bool IsReusable(const Token& token) const;
  bool HasFreeSlot() const;

private:
  struct Slot
  {
    uint64_t epoch{0};
    uint64_t generation{0};
    uint64_t submittedRead{0};
    uint64_t completedRead{0};
    bool reserved{false};
    bool writeComplete{true};
    bool checkedOut{false};
    bool published{false};
    bool quarantined{false};
  };

  bool IsCurrentToken(const Slot& slot, const Token& token) const;
  bool IsReusable(const Slot& slot) const;

  mutable std::mutex m_mutex;
  std::vector<Slot> m_slots;
  uint64_t m_generation{0};
  uint32_t m_nextSlot{0};
};
