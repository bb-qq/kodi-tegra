/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "cores/VideoPlayer/VideoRenderers/HwDecRender/MediaCodecVulkanSlotTracker.h"

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

TEST(TestMediaCodecVulkanSlotTracker, CheckoutIsHeldUntilLastReturn)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto token = tracker.TryReserve();
  ASSERT_TRUE(token);
  ASSERT_TRUE(tracker.CompleteWrite(*token, CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.MarkCheckedOut(*token));
  const auto read = tracker.RecordRead(*token);
  ASSERT_TRUE(read);
  ASSERT_TRUE(tracker.CompleteRead(*token, *read,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));

  EXPECT_FALSE(tracker.IsReusable(*token));
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.Return(*token));
  EXPECT_TRUE(tracker.IsReusable(*token));
  EXPECT_TRUE(tracker.TryReserve());
}

TEST(TestMediaCodecVulkanSlotTracker, ReturnWaitsForReadFence)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto token = tracker.TryReserve();
  ASSERT_TRUE(token);
  ASSERT_TRUE(tracker.CompleteWrite(*token, CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.MarkCheckedOut(*token));
  const auto read = tracker.RecordRead(*token);
  ASSERT_TRUE(read);
  ASSERT_TRUE(tracker.Return(*token));

  EXPECT_FALSE(tracker.CompleteRead(*token, *read,
                                    CMediaCodecVulkanSlotTracker::FenceStatus::Pending));
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.CompleteRead(*token, *read,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_TRUE(tracker.TryReserve());
}

TEST(TestMediaCodecVulkanSlotTracker, PauseRedrawRequiresLatestReadSerial)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto token = tracker.TryReserve();
  ASSERT_TRUE(token);
  ASSERT_TRUE(tracker.CompleteWrite(*token, CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.MarkCheckedOut(*token));
  const auto firstRead = tracker.RecordRead(*token);
  ASSERT_TRUE(firstRead);
  ASSERT_TRUE(tracker.CompleteRead(*token, *firstRead,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));

  const auto pausedRedraw = tracker.RecordRead(*token);
  ASSERT_TRUE(pausedRedraw);
  ASSERT_TRUE(tracker.Return(*token));
  EXPECT_FALSE(tracker.CompleteRead(*token, *firstRead,
                                    CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.CompleteRead(*token, *pausedRedraw,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_TRUE(tracker.TryReserve());
}

TEST(TestMediaCodecVulkanSlotTracker, SeekDropsOldWriteWithoutPublishingOrReusingInFlightSlot)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto old = tracker.TryReserve();
  ASSERT_TRUE(old);
  ASSERT_TRUE(tracker.AdvanceGeneration(1));
  EXPECT_FALSE(tracker.TryReserve());
  EXPECT_FALSE(tracker.CompleteWrite(*old,
                                     CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_FALSE(tracker.MarkCheckedOut(*old));

  const auto current = tracker.TryReserve();
  ASSERT_TRUE(current);
  EXPECT_EQ(current->generation, 1);
}

TEST(TestMediaCodecVulkanSlotTracker, SeekKeepsExistingDisplayLeaseUntilReturn)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto visible = tracker.TryReserve();
  ASSERT_TRUE(visible);
  ASSERT_TRUE(tracker.CompleteWrite(*visible,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.MarkCheckedOut(*visible));
  ASSERT_TRUE(tracker.AdvanceGeneration(1));
  const auto redraw = tracker.RecordRead(*visible);
  ASSERT_TRUE(redraw);
  ASSERT_TRUE(tracker.CompleteRead(*visible, *redraw,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.Return(*visible));
  EXPECT_TRUE(tracker.TryReserve());
}

TEST(TestMediaCodecVulkanSlotTracker, OldTokenCannotMutateReusedSlot)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto old = tracker.TryReserve();
  ASSERT_TRUE(old);
  ASSERT_TRUE(tracker.CompleteWrite(*old, CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.Discard(*old));
  const auto current = tracker.TryReserve();
  ASSERT_TRUE(current);
  EXPECT_NE(old->epoch, current->epoch);

  EXPECT_FALSE(tracker.Return(*old));
  EXPECT_FALSE(tracker.CompleteRead(*old, 1,
                                    CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_TRUE(tracker.CompleteWrite(*current,
                                    CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.MarkCheckedOut(*current));
  ASSERT_TRUE(tracker.Return(*current));
  EXPECT_TRUE(tracker.IsReusable(*current));
}

TEST(TestMediaCodecVulkanSlotTracker, PublishedFrameNeedsCheckoutOrExplicitDiscard)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto dropped = tracker.TryReserve();
  ASSERT_TRUE(dropped);
  ASSERT_TRUE(tracker.CompleteWrite(*dropped,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.Discard(*dropped));
  const auto replacement = tracker.TryReserve();
  ASSERT_TRUE(replacement);
  EXPECT_NE(dropped->epoch, replacement->epoch);
}

TEST(TestMediaCodecVulkanSlotTracker, CheckoutAndFinalReturnReleasePublication)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto token = tracker.TryReserve();
  ASSERT_TRUE(token);
  ASSERT_TRUE(tracker.CompleteWrite(*token,
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(tracker.MarkCheckedOut(*token));
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.Return(*token));
  EXPECT_TRUE(tracker.TryReserve());
}

TEST(TestMediaCodecVulkanSlotTracker, ReservesRingSlotsBeforeReusingReturnedSlot)
{
  CMediaCodecVulkanSlotTracker tracker{3};
  std::array<CMediaCodecVulkanSlotTracker::Token, 3> tokens{};
  for (uint32_t i = 0; i < tokens.size(); ++i)
  {
    const auto token = tracker.TryReserve();
    ASSERT_TRUE(token);
    EXPECT_EQ(token->slot, i);
    tokens[i] = *token;
    ASSERT_TRUE(tracker.CompleteWrite(*token,
                                     CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
    ASSERT_TRUE(tracker.MarkCheckedOut(*token));
  }
  EXPECT_FALSE(tracker.TryReserve());
  ASSERT_TRUE(tracker.Return(tokens[0]));
  const auto reused = tracker.TryReserve();
  ASSERT_TRUE(reused);
  EXPECT_EQ(reused->slot, tokens[0].slot);
  EXPECT_NE(reused->epoch, tokens[0].epoch);
}

TEST(TestMediaCodecVulkanSlotTracker, PendingOrFailedFenceNeverMakesSlotReusable)
{
  CMediaCodecVulkanSlotTracker tracker{1};
  const auto write = tracker.TryReserve();
  ASSERT_TRUE(write);
  EXPECT_FALSE(tracker.CompleteWrite(*write, CMediaCodecVulkanSlotTracker::FenceStatus::Pending));
  EXPECT_FALSE(tracker.TryReserve());
  EXPECT_FALSE(tracker.CompleteWrite(*write, CMediaCodecVulkanSlotTracker::FenceStatus::Failed));
  EXPECT_FALSE(tracker.TryReserve());

  CMediaCodecVulkanSlotTracker readTracker{1};
  const auto token = readTracker.TryReserve();
  ASSERT_TRUE(token);
  ASSERT_TRUE(readTracker.CompleteWrite(*token,
                                       CMediaCodecVulkanSlotTracker::FenceStatus::Signaled));
  ASSERT_TRUE(readTracker.MarkCheckedOut(*token));
  const auto read = readTracker.RecordRead(*token);
  ASSERT_TRUE(read);
  EXPECT_FALSE(readTracker.CompleteRead(*token, *read,
                                        CMediaCodecVulkanSlotTracker::FenceStatus::Failed));
  ASSERT_TRUE(readTracker.Return(*token));
  EXPECT_FALSE(readTracker.TryReserve());
}
