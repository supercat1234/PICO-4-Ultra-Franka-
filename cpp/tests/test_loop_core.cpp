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
  core.accept(*snapshot, identity);
  assert(!core.watchdogExpired(100'999'999));
  assert(core.watchdogExpired(101'000'001));

  PoseMatrix first_hold = identity;
  first_hold[12] = 0.01;
  core.hold(first_hold);
  assert(!core.watchdogExpired(1'000'000'000));
  mailbox.publish(identity, 1'000'000'001);
  core.accept(*mailbox.tryRead(), first_hold);
  assert(core.active());

  PoseMatrix active_target = identityPose();
  active_target[12] = 0.1;
  TargetMailbox target_mailbox;
  target_mailbox.publish(active_target, 2'000'000'000);
  LoopCore selection_core(std::chrono::milliseconds(100));
  selection_core.accept(*target_mailbox.tryRead(), identity);
  assert(selection_core.desiredPose() == active_target);

  PoseMatrix latched_hold = identityPose();
  latched_hold[12] = 0.02;
  selection_core.hold(latched_hold);
  assert(selection_core.desiredPose() == latched_hold);

  PoseMatrix later_commanded_pose = identityPose();
  later_commanded_pose[12] = 0.03;
  TargetMailbox hold_mailbox;
  hold_mailbox.publishHold();
  selection_core.accept(*hold_mailbox.tryRead(), later_commanded_pose);
  assert(selection_core.desiredPose() == latched_hold);

  const PoseMatrix row_major{0, 1, 2, 3, 4, 5, 6, 7,
                             8, 9, 10, 11, 12, 13, 14, 15};
  const auto column_major = fromRowMajor(row_major);
  assert(column_major[1 * 4 + 2] == row_major[2 * 4 + 1]);
  return 0;
}
