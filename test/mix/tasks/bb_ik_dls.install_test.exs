# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule Mix.Tasks.BbIkDls.InstallTest do
  use ExUnit.Case
  import Igniter.Test

  @moduletag :igniter

  defp notice do
    [notice] =
      test_project()
      |> Igniter.compose_task("bb_ik_dls.install")
      |> Map.fetch!(:notices)

    notice
  end

  test "shows a BB.Motion.move_to call with the source link and solver it requires" do
    assert notice() =~ """
               BB.Motion.move_to(MyRobot, :gripper, BB.Math.Vec3.new(0.3, 0.2, 0.1),
                 source_link: :base_link,
                 solver: BB.IK.DLS
               )
           """
  end

  test "shows a MoveTo command declaring every argument it requires" do
    assert notice() =~ """
               command :move_to do
                 handler BB.Command.MoveTo
                 argument :target, BB.Math.Vec3, required: true
                 argument :target_link, :atom, default: :gripper
                 argument :source_link, :atom, default: :base_link
                 argument :solver, :atom, default: BB.IK.DLS
               end
           """
  end
end
