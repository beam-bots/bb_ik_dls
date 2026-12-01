# SPDX-FileCopyrightText: 2025 James Harton
#
# SPDX-License-Identifier: Apache-2.0

defmodule BB.IK.DLS.Motion do
  @moduledoc """
  Convenience functions for DLS-based motion.

  This module wraps `BB.Motion` with the DLS solver pre-configured,
  providing a simpler API for common inverse kinematics motion tasks.

  ## Single Target

      target = BB.Math.Vec3.new(0.3, 0.2, 0.1)

      # Move end-effector to target position
      case BB.IK.DLS.Motion.move_to(MyRobot, :gripper, target, source_link: :base_link) do
        {:ok, meta} -> IO.puts("Reached in \#{meta.iterations} iterations")
        {:error, error} -> IO.puts("Failed: \#{Exception.message(error)}")
      end

      # Just solve without moving (for validation)
      case BB.IK.DLS.Motion.solve(MyRobot, :gripper, target, source_link: :base_link) do
        {:ok, positions, meta} -> IO.inspect(positions)
        {:error, error} -> IO.puts("Unreachable: \#{Exception.message(error)}")
      end

  ## Multiple Targets (for gait, coordinated motion)

      targets = %{
        left_foot: BB.Math.Vec3.new(0.1, 0.0, 0.0),
        right_foot: BB.Math.Vec3.new(-0.1, 0.0, 0.0)
      }

      case BB.IK.DLS.Motion.move_to_multi(MyRobot, targets, source_link: :base_link) do
        {:ok, results} -> IO.puts("All targets reached")
        {:error, error} -> IO.puts("Failed: \#{Exception.message(error)}")
      end

  ## In Custom Commands

      use BB.Command

      @impl BB.Command
      def handle_command(%{target: target}, context, state) do
        case BB.IK.DLS.Motion.move_to(context, :gripper, target, source_link: :base_link) do
          {:ok, meta} ->
            {:stop, :normal, %{state | result: %{residual: meta.residual}}}

          {:error, error} ->
            {:stop, :normal, %{state | result: {:error, error}}}
        end
      end

      @impl BB.Command
      def result(%{result: {:error, _} = error}), do: error
      def result(%{result: result}), do: {:ok, result}
  """

  alias BB.Command.Context
  alias BB.IK.DLS
  alias BB.Motion

  @type target :: BB.IK.Solver.target()
  @type positions :: BB.IK.Solver.positions()
  @type meta :: BB.IK.Solver.meta()
  @type robot_or_context :: module() | Context.t()
  @type targets :: %{atom() => target()}

  @type motion_result :: Motion.motion_result()
  @type solve_result :: Motion.solve_result()
  @type multi_motion_result :: Motion.multi_motion_result()
  @type multi_solve_result :: Motion.multi_solve_result()

  @default_opts [
    max_iterations: 100,
    tolerance: 1.0e-4,
    lambda: 0.5,
    respect_limits: true
  ]

  @doc """
  Move an end-effector to a target position using DLS.

  This is a convenience wrapper around `BB.Motion.move_to/4` with the
  DLS solver pre-configured.

  ## Options

  DLS-specific:
  - `:max_iterations` - Maximum DLS iterations (default: 100)
  - `:tolerance` - Convergence tolerance in metres (default: 1.0e-4)
  - `:orientation_tolerance` - Orientation tolerance in radians (default: 0.01)
  - `:lambda` - Damping factor (default: 0.5)
  - `:adaptive_damping` - Adapt lambda based on error (default: true)
  - `:step_size` - Max joint update per iteration (default: 0.1)
  - `:respect_limits` - Whether to clamp to joint limits (default: true)

  Motion:
  - `:source_link` - Link the chain starts at (**required**, no default). Pass
    `BB.Robot.root_link(robot)` if you mean the whole tree
  - `:delivery` - How to send actuator commands. `:pubsub` (default) publishes
    each command and waits for the actuator to accept it, reporting the first
    refusal; `:direct` casts to each actuator and waits for nothing, so a
    refusal is never reported
  - `:timeout` - How long to wait for each actuator to accept its command, in
    milliseconds (default 5000). Unused under `:direct`. A timeout exits the
    caller, as `GenServer.call/3` does

  ## Returns

  - `{:ok, meta}` - Successfully moved; meta contains solver info
  - `{:error, error}` - Either the target couldn't be solved, in which case the
    error is a `BB.Error.Kinematics` struct, or an actuator refused the command
    it was sent, in which case it is the actuator's own error

  ## Examples

      BB.IK.DLS.Motion.move_to(MyRobot, :gripper, BB.Math.Vec3.new(0.3, 0.2, 0.1),
        source_link: :base_link
      )

      BB.IK.DLS.Motion.move_to(context, :gripper, target,
        source_link: :base_link,
        delivery: :direct,
        max_iterations: 200,
        tolerance: 0.001
      )
  """
  @spec move_to(robot_or_context(), atom(), target(), keyword()) :: motion_result()
  def move_to(robot_or_context, target_link, target, opts \\ []) do
    motion_opts = build_motion_opts(opts)
    Motion.move_to(robot_or_context, target_link, target, motion_opts)
  end

  @doc """
  Solve DLS without moving the robot.

  Useful for validating targets are reachable before committing to motion,
  or for planning multi-step movements.

  ## Options

  - `:max_iterations` - Maximum DLS iterations (default: 100)
  - `:tolerance` - Convergence tolerance in metres (default: 1.0e-4)
  - `:orientation_tolerance` - Orientation tolerance in radians (default: 0.01)
  - `:lambda` - Damping factor (default: 0.5)
  - `:adaptive_damping` - Adapt lambda based on error (default: true)
  - `:step_size` - Max joint update per iteration (default: 0.1)
  - `:respect_limits` - Whether to clamp to joint limits (default: true)
  - `:source_link` - Link the chain starts at (**required**, no default)

  ## Returns

  - `{:ok, positions, meta}` - Successfully solved
  - `{:error, error}` - Failed to solve; a struct from `BB.Error.Kinematics`

  ## Examples

      case BB.IK.DLS.Motion.solve(MyRobot, :gripper, target, source_link: :base_link) do
        {:ok, positions, %{reached: true}} ->
          IO.puts("Target reachable")
          IO.inspect(positions)

        {:ok, _positions, %{reached: false, residual: residual}} ->
          IO.puts("Close but not exact, residual: \#{residual}m")

        {:error, %BB.Error.Kinematics.NoSolution{}} ->
          IO.puts("Failed to converge")
      end
  """
  @spec solve(robot_or_context(), atom(), target(), keyword()) :: solve_result()
  def solve(robot_or_context, target_link, target, opts \\ []) do
    motion_opts = build_motion_opts(opts)
    Motion.solve_only(robot_or_context, target_link, target, motion_opts)
  end

  @doc """
  Move multiple end-effectors to target positions simultaneously using DLS.

  Useful for coordinated motion like walking gaits. Each target is solved
  independently using DLS and all actuator commands are sent together.

  ## Options

  Same as `move_to/4`.

  ## Returns

  - `{:ok, results}` - All targets solved; results is a map of link → `{:ok, positions, meta}`
  - `{:error, %BB.Error.Kinematics.MultiFailed{}}` - A target failed to solve.
    The error names the link that failed, carries the underlying kinematics
    error, and keeps the results of the targets solved before it
  - `{:error, error}` - Every target solved, but an actuator refused the command
    it was sent, so the failure arrives as the actuator's own error rather than
    wrapped in `MultiFailed`

  ## Examples

      alias BB.Error.Kinematics.MultiFailed

      targets = %{
        left_foot: BB.Math.Vec3.new(0.1, 0.0, 0.0),
        right_foot: BB.Math.Vec3.new(-0.1, 0.0, 0.0)
      }

      case BB.IK.DLS.Motion.move_to_multi(MyRobot, targets, source_link: :base_link) do
        {:ok, results} ->
          IO.puts("All limbs positioned")

        {:error, %MultiFailed{failed_link: link} = error} ->
          IO.puts("Failed to reach \#{link}: \#{Exception.message(error)}")

        {:error, error} ->
          IO.puts("An actuator refused: \#{Exception.message(error)}")
      end
  """
  @spec move_to_multi(robot_or_context(), targets(), keyword()) :: multi_motion_result()
  def move_to_multi(robot_or_context, targets, opts \\ []) do
    motion_opts = build_motion_opts(opts)
    Motion.move_to_multi(robot_or_context, targets, motion_opts)
  end

  @doc """
  Solve DLS for multiple targets without moving the robot.

  Useful for validating that all targets in a coordinated motion are reachable.

  ## Options

  Same as `solve/4`.

  ## Returns

  - `{:ok, results}` - All targets solved
  - `{:error, %BB.Error.Kinematics.MultiFailed{}}` - A target failed. The error
    names the link that failed, carries the underlying kinematics error, and
    keeps the results of the targets solved before it

  ## Examples

      alias BB.Error.Kinematics.MultiFailed

      targets = %{
        left_foot: BB.Math.Vec3.new(0.1, 0.0, 0.0),
        right_foot: BB.Math.Vec3.new(-0.1, 0.0, 0.0)
      }

      case BB.IK.DLS.Motion.solve_multi(MyRobot, targets, source_link: :base_link) do
        {:ok, results} ->
          Enum.each(results, fn {link, {:ok, _pos, meta}} ->
            IO.puts("\#{link}: \#{meta.residual}m residual")
          end)

        {:error, %MultiFailed{failed_link: link} = error} ->
          IO.puts("\#{link} is unreachable: \#{Exception.message(error)}")
      end
  """
  @spec solve_multi(robot_or_context(), targets(), keyword()) :: multi_solve_result()
  def solve_multi(robot_or_context, targets, opts \\ []) do
    motion_opts = build_motion_opts(opts)
    Motion.solve_only_multi(robot_or_context, targets, motion_opts)
  end

  defp build_motion_opts(opts) do
    # Required, with no default: the root is right for a fixed-base arm and
    # silently wrong for a robot whose base floats.
    source_link = Keyword.fetch!(opts, :source_link)

    dls_opts =
      @default_opts
      |> Keyword.merge(
        Keyword.take(opts, [
          :max_iterations,
          :tolerance,
          :orientation_tolerance,
          :lambda,
          :adaptive_damping,
          :step_size,
          :respect_limits,
          :exclude_joints
        ])
      )

    opts
    |> Keyword.take([:delivery, :timeout])
    |> Keyword.merge(dls_opts)
    |> Keyword.put(:solver, DLS)
    |> Keyword.put(:source_link, source_link)
  end
end
