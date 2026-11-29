/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "MediaCodecVulkanSlotTracker.h"

#include <algorithm>
#include <stdexcept>

CMediaCodecVulkanSlotTracker::CMediaCodecVulkanSlotTracker(uint32_t slotCount)
  : m_slots(slotCount)
{
  if (slotCount == 0)
    throw std::invalid_argument("slot tracker must have at least one slot");
}

bool CMediaCodecVulkanSlotTracker::AdvanceGeneration(uint64_t generation)
{
  std::lock_guard lock(m_mutex);
  if (generation <= m_generation)
    return false;
  m_generation = generation;
  for (auto& slot : m_slots)
  {
    // A checked-out buffer may still be shown while the new generation is
    // produced. Only an unleased stale result can be invalidated here.
    if (!slot.checkedOut && slot.generation != m_generation)
      slot.published = false;
  }
  return true;
}

std::optional<CMediaCodecVulkanSlotTracker::Token> CMediaCodecVulkanSlotTracker::TryReserve()
{
  std::lock_guard lock(m_mutex);
  for (uint32_t offset = 0; offset < m_slots.size(); ++offset)
  {
    const uint32_t i = (m_nextSlot + offset) % static_cast<uint32_t>(m_slots.size());
    auto& slot = m_slots[i];
    if (!IsReusable(slot))
      continue;

    ++slot.epoch;
    if (slot.epoch == 0)
      ++slot.epoch;
    slot.generation = m_generation;
    slot.submittedRead = 0;
    slot.completedRead = 0;
    slot.reserved = true;
    slot.writeComplete = false;
    slot.checkedOut = false;
    slot.published = false;
    slot.quarantined = false;
    m_nextSlot = (i + 1) % static_cast<uint32_t>(m_slots.size());
    return Token{i, slot.epoch, slot.generation};
  }
  return std::nullopt;
}

bool CMediaCodecVulkanSlotTracker::CompleteWrite(const Token& token, FenceStatus status)
{
  std::lock_guard lock(m_mutex);
  if (token.slot >= m_slots.size())
    return false;
  auto& slot = m_slots[token.slot];
  if (!IsCurrentToken(slot, token) || !slot.reserved || status == FenceStatus::Pending)
  {
    if (status != FenceStatus::Pending && IsCurrentToken(slot, token) && slot.reserved)
    {
      slot.reserved = false;
      slot.quarantined = true;
    }
    return false;
  }

  slot.reserved = false;
  if (status == FenceStatus::Failed)
  {
    slot.quarantined = true;
    return false;
  }

  slot.writeComplete = true;
  slot.published = token.generation == m_generation;
  return slot.published;
}

bool CMediaCodecVulkanSlotTracker::MarkCheckedOut(const Token& token)
{
  std::lock_guard lock(m_mutex);
  if (token.slot >= m_slots.size())
    return false;
  auto& slot = m_slots[token.slot];
  if (!IsCurrentToken(slot, token) || !slot.writeComplete || !slot.published ||
      slot.checkedOut || slot.quarantined)
    return false;
  slot.checkedOut = true;
  return true;
}

bool CMediaCodecVulkanSlotTracker::Discard(const Token& token)
{
  std::lock_guard lock(m_mutex);
  if (token.slot >= m_slots.size())
    return false;
  auto& slot = m_slots[token.slot];
  if (!IsCurrentToken(slot, token) || !slot.writeComplete || !slot.published ||
      slot.checkedOut || slot.submittedRead != slot.completedRead)
    return false;
  slot.published = false;
  return true;
}

std::optional<uint64_t> CMediaCodecVulkanSlotTracker::RecordRead(const Token& token)
{
  std::lock_guard lock(m_mutex);
  if (token.slot >= m_slots.size())
    return std::nullopt;
  auto& slot = m_slots[token.slot];
  if (!IsCurrentToken(slot, token) || !slot.checkedOut || !slot.published || slot.quarantined)
    return std::nullopt;
  return ++slot.submittedRead;
}

bool CMediaCodecVulkanSlotTracker::CompleteRead(const Token& token,
                                               uint64_t serial,
                                               FenceStatus status)
{
  std::lock_guard lock(m_mutex);
  if (token.slot >= m_slots.size())
    return false;
  auto& slot = m_slots[token.slot];
  if (!IsCurrentToken(slot, token) || serial == 0 || serial > slot.submittedRead ||
      serial <= slot.completedRead ||
      status == FenceStatus::Pending)
  {
    if (status == FenceStatus::Failed && IsCurrentToken(slot, token))
      slot.quarantined = true;
    return false;
  }
  if (status == FenceStatus::Failed)
  {
    slot.quarantined = true;
    return false;
  }

  slot.completedRead = std::max(slot.completedRead, serial);
  return true;
}

bool CMediaCodecVulkanSlotTracker::Return(const Token& token)
{
  std::lock_guard lock(m_mutex);
  if (token.slot >= m_slots.size())
    return false;
  auto& slot = m_slots[token.slot];
  if (!IsCurrentToken(slot, token) || !slot.checkedOut)
    return false;
  slot.checkedOut = false;
  // The final CVideoBuffer release means no more display reads can be queued.
  slot.published = false;
  return true;
}

bool CMediaCodecVulkanSlotTracker::IsReusable(const Token& token) const
{
  std::lock_guard lock(m_mutex);
  return token.slot < m_slots.size() && IsCurrentToken(m_slots[token.slot], token) &&
         IsReusable(m_slots[token.slot]);
}

bool CMediaCodecVulkanSlotTracker::HasFreeSlot() const
{
  std::lock_guard lock(m_mutex);
  for (const auto& slot : m_slots)
  {
    if (IsReusable(slot))
      return true;
  }
  return false;
}

bool CMediaCodecVulkanSlotTracker::IsCurrentToken(const Slot& slot, const Token& token) const
{
  return token.epoch == slot.epoch && token.generation == slot.generation;
}

bool CMediaCodecVulkanSlotTracker::IsReusable(const Slot& slot) const
{
  return !slot.reserved && slot.writeComplete && !slot.checkedOut && !slot.published &&
         !slot.quarantined &&
         slot.completedRead == slot.submittedRead;
}
