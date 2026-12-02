# SPDX-FileCopyrightText: 2026 James Harton
#
# SPDX-License-Identifier: Apache-2.0

if Code.ensure_loaded?(Igniter) do
  defmodule Mix.Tasks.BbIkDls.Install do
    @shortdoc "Installs BB.IK.DLS into a project"
    @moduledoc """
    #{@shortdoc}

    The DLS solver is passed per-call via the `:solver` option to
    `BB.Motion` functions or `BB.Command.MoveTo` entries, so this
    installer prints a usage snippet rather than editing the topology.

    ## Example

    ```bash
    mix igniter.install bb_ik_dls
    ```
    """

    use Igniter.Mix.Task

    @impl Igniter.Mix.Task
    def info(_argv, _parent) do
      %Igniter.Mix.Task.Info{}
    end

    @impl Igniter.Mix.Task
    def igniter(igniter) do
      Igniter.add_notice(igniter, notice())
    end

    defp notice do
      """
      bb_ik_dls: pass `solver: BB.IK.DLS` to BB.Motion calls or MoveTo commands,
      along with the `source_link` the chain starts at. A target is a
      BB.Math.Vec3, a BB.Math.Transform, or {Vec3, orientation}.

      Ad-hoc:

          BB.Motion.move_to(MyRobot, :gripper, BB.Math.Vec3.new(0.3, 0.2, 0.1),
            source_link: :base_link,
            solver: BB.IK.DLS
          )

      As a command, in your robot's `commands` section:

          command :move_to do
            handler BB.Command.MoveTo
            argument :target, BB.Math.Vec3, required: true
            argument :target_link, :atom, default: :gripper
            argument :source_link, :atom, default: :base_link
            argument :solver, :atom, default: BB.IK.DLS
          end

      then:

          {:ok, cmd} = MyRobot.move_to(target: BB.Math.Vec3.new(0.3, 0.2, 0.1))
          {:ok, meta} = BB.Command.await(cmd)

      For continuous target tracking, see BB.IK.DLS.Tracker — start_link/1
      into your supervision tree with a target link, source link and update rate.
      """
    end
  end
else
  defmodule Mix.Tasks.BbIkDls.Install do
    @shortdoc "Installs BB.IK.DLS into a project"
    @moduledoc false
    use Mix.Task

    def run(_argv) do
      Mix.shell().error("""
      The bb_ik_dls.install task requires igniter. Please install igniter and try again.

          mix igniter.install bb_ik_dls
      """)

      exit({:shutdown, 1})
    end
  end
end
