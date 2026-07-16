#include "franka_xr_teleop/loop_core.hpp"

#include <cassert>
#include <chrono>

using franka_xr_teleop::LoopCore;
using franka_xr_teleop::PoseMatrix;
using franka_xr_teleop::TargetMailbox;
using franka_xr_teleop::fromRowMajor;
using franka_xr_teleop::identityPose;

int main() {
  TargetMailbox mailbox;
  PoseMatrix identity = identityPose();
  auto sequence = mailbox.publish(identity, 1'000'000);
  auto snapshot = mailbox.tryRead();
  assert(snapshot.has_value());
  assert(snapshot->sequence == sequence);

  LoopCore core(std::chrono::milliseconds(100));
  core.accept(*snapshot);
  assert(!core.watchdogExpired(100'999'999));
  assert(core.watchdogExpired(101'000'001));

  core.hold();
  assert(!core.watchdogExpired(1'000'000'000));
  mailbox.publish(identity, 1'000'000'001);
  core.accept(*mailbox.tryRead());
  assert(core.active());

  PoseMatrix active_target = identityPose();
  active_target[12] = 0.1;
  TargetMailbox target_mailbox;
  target_mailbox.publish(active_target, 2'000'000'000);
  LoopCore selection_core(std::chrono::milliseconds(100));
  selection_core.accept(*target_mailbox.tryRead());
  assert(selection_core.desiredPose(identity) == active_target);

  PoseMatrix last_applied = identityPose();
  last_applied[12] = 0.02;
  selection_core.hold();
  assert(selection_core.desiredPose(last_applied) == last_applied);

  const PoseMatrix row_major{0, 1, 2, 3, 4, 5, 6, 7,
                             8, 9, 10, 11, 12, 13, 14, 15};
  const auto column_major = fromRowMajor(row_major);
  assert(column_major[1 * 4 + 2] == row_major[2 * 4 + 1]);
  return 0;
}
